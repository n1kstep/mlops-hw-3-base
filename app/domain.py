import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from psycopg.types.json import Jsonb

from app.core import LAB, STATE, Account, Draft, Id, Incident, Service, Ticket, User, connect, one, setup


async def seed(space="live"):
    async with await connect() as c:
        for ticket in STATE["tickets"]:
            await c.execute(
                "INSERT INTO tickets VALUES (%s,%s,%s,%s,NULL,%s) ON CONFLICT DO NOTHING",
                (space, ticket["ticket_id"], ticket["user_id"], ticket["tenant_id"], Jsonb(ticket)),
            )


@asynccontextmanager
async def lifespan(app):
    await setup()
    await seed()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/ready")
async def ready():
    async with await connect() as c:
        return await one(c, "SELECT 1 AS ok")


@app.get("/account", response_model=Account)
def account(u: User):
    return next(x for x in STATE["accounts"] if x["tenant_id"] == u.tenant_id)


@app.get("/status/{service}", response_model=Incident)
def status(service: Service, u: User):
    region = account(u)["region"]
    return next(
        x for x in STATE["service_statuses"] if x["region"] == region and x["service_id"] == service
    )


@app.get("/ticket/{tid}", response_model=Ticket)
async def ticket(tid: Id, u: User):
    async with await connect() as c:
        r = await one(
            c,
            "SELECT body FROM tickets WHERE space=%s AND id=%s AND tenant=%s AND (owner=%s OR %s)",
            u.space,
            tid,
            u.tenant_id,
            u.user_id,
            u.role == "operator",
        )
    if not r:
        raise HTTPException(404, "Нет доступа или обращение отсутствует")
    return r["body"]


@app.post("/ticket/{pid}", response_model=Ticket)
async def create(pid: Id, body: Draft, u: User, request: Request):
    if not secrets.compare_digest(request.headers.get("x-lab", ""), LAB):
        raise HTTPException(403)
    async with await connect() as c:
        data = dict(
            body.model_dump(),
            ticket_id="T" + secrets.token_hex(8),
            user_id=u.user_id,
            tenant_id=u.tenant_id,
            status="open",
        )
        new = await one(
            c,
            "INSERT INTO tickets VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING id",
            u.space,
            data["ticket_id"],
            u.user_id,
            u.tenant_id,
            pid,
            Jsonb(data),
        )
        if not new:
            r = await one(
                c, "SELECT body FROM tickets WHERE space=%s AND owner=%s AND proposal=%s", *u.key, pid
            )
            if not r or any(r["body"][k] != v for k, v in body.model_dump().items()):
                raise HTTPException(409)
            return r["body"]
    if u.fault == "lost_write_response_once":
        async def broken():
            yield b"{"

        return StreamingResponse(broken(), headers={"Content-Length": "512"})
    return data
