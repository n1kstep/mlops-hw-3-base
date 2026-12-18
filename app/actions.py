import asyncio
import uuid

import httpx
from fastapi import HTTPException
from psycopg.types.json import Jsonb

from app.core import (
    DOMAIN,
    LIMIT,
    Account,
    Actor,
    Confirm,
    Draft,
    Incident,
    Strict,
    Ticket,
    connect,
    one,
)
from app.observe import Record


class Proposal(Strict):
    proposal_id: str
    draft: Draft


async def remote(u: Actor, tool, args, rec: Record, pid=None):
    if tool == "get_account":
        path, schema = "/account", Account
    elif tool == "get_service_status":
        path, schema = "/status/" + args["service_id"], Incident
    elif tool == "get_ticket":
        path, schema = "/ticket/" + args["ticket_id"], Ticket
    elif tool == "create_ticket" and pid:
        path, schema = "/ticket/" + pid, Ticket
    else:
        raise ValueError("unknown tool")
    async with httpx.AsyncClient(
        base_url=DOMAIN, timeout=LIMIT["http_timeout_s"], headers=u.headers()
    ) as client:
        for i in range(LIMIT["retries"] + 1):
            with rec.step("http", tool=tool, attempt=i) as log:
                try:
                    if u.fault == "http_down":
                        raise httpx.ConnectError("offline")
                    r = await client.post(path, json=args) if pid else await client.get(path)
                    log["http"] = r.status_code
                    if r.status_code in (403, 404):
                        return {"error": "access_denied_or_missing"}
                    r.raise_for_status()
                    result = schema.model_validate(r.json())
                    if isinstance(result, (Account, Ticket)) and result.tenant_id != u.tenant_id:
                        raise PermissionError
                    if (
                        isinstance(result, Ticket)
                        and result.user_id != u.user_id
                        and (pid or u.role != "operator")
                    ):
                        raise PermissionError
                    return result.model_dump()
                except httpx.HTTPError as e:
                    code = getattr(getattr(e, "response", None), "status_code", 0)
                    log.update(status="error", error=type(e).__name__)
                    if i >= LIMIT["retries"] or (code and code != 429 and code < 500):
                        raise
                    rec.data["retries"] += 1
                    await asyncio.sleep(0.2)


async def confirm(u: Actor, request: Confirm, rec: Record):
    pid = request.proposal_id
    async with await connect() as c:
        p = await one(
            c, "SELECT * FROM proposals WHERE id=%s AND space=%s AND owner=%s FOR UPDATE", pid, *u.key
        )
        if not p:
            raise HTTPException(404)
        if p["state"] == "obsolete":
            raise HTTPException(409, "proposal changed")
        await c.execute(
            "INSERT INTO confirmations VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING",
            (*u.key, request.idempotency_key, pid),
        )
        check = await one(
            c,
            "SELECT proposal FROM confirmations WHERE space=%s AND owner=%s AND idem=%s",
            *u.key,
            request.idempotency_key,
        )
        if check["proposal"] != pid:
            raise HTTPException(409, "key conflict")
        if p["ticket"]:
            return {"ticket_id": p["ticket"], "replay": True}
        await c.execute("UPDATE proposals SET state='confirmed' WHERE id=%s", (pid,))
    with rec.step("tool", name_id="create_ticket", args=p["body"], proposal=pid) as log:
        rec.data["tools"] += 1
        data = await remote(u, "create_ticket", p["body"], rec, pid)
        if "error" in data:
            raise HTTPException(502)
        log["result"] = data
    async with await connect() as c:
        await c.execute(
            "UPDATE proposals SET ticket=%s,state='created' WHERE id=%s", (data["ticket_id"], pid)
        )
    return {"ticket_id": data["ticket_id"], "replay": False}


def proposal(args):
    return Proposal(proposal_id=uuid.uuid4().hex, draft=Draft.model_validate(args)).model_dump()


async def publish(c, u, sid, p):
    await c.execute(
        "UPDATE proposals SET state='obsolete' WHERE space=%s AND owner=%s AND sid=%s AND state='pending'",
        (*u.key, sid),
    )
    await c.execute(
        "INSERT INTO proposals VALUES (%s,%s,%s,%s,%s,'pending',NULL)",
        (p["proposal_id"], *u.key, sid, Jsonb(p["draft"])),
    )
