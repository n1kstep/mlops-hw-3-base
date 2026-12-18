import hashlib
import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import psycopg
import yaml
from fastapi import Depends, HTTPException, Request
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

CFG = yaml.safe_load(Path("configs/policy.yaml").read_text())
LIMIT = CFG["limits"]
SEARCH = CFG["retrieval"]
SYSTEM = Path("configs/system.txt").read_text()
STATE = json.loads(Path("data/service_state.json").read_text())
PROFILE = os.getenv("CONFIG", "baseline")
MODE = CFG["profiles"][PROFILE]
MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4.1-mini")
JUDGE = os.getenv("JUDGE_MODEL", "openai/gpt-4o-mini")
URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
DOMAIN = os.getenv("DOMAIN_URL", "http://domain:8000")
KEY = os.getenv("OPENROUTER_API_KEY", "")
LAB = os.environ["LAB_SECRET"]
TOKENS = {u["user_id"]: os.environ[u["user_id"].upper() + "_TOKEN"] for u in STATE["identities"]}
if not LAB or not all(TOKENS.values()) or len(set(TOKENS.values())) != len(TOKENS):
    raise RuntimeError("Missing or duplicate credentials")


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, default=str, sort_keys=True)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


INDEX = digest(
    Path("data/knowledge.jsonl").read_text()
    + dump(SEARCH)
    + Path("tools/model.py").read_text()
    + Path("tools/model.sha256").read_text()
)
VERSION = dict(
    revision=os.getenv("REVISION", "unknown"),
    profile=PROFILE,
    model=MODEL,
    prompt=digest(SYSTEM),
    config=digest(dump(CFG)),
    index=INDEX,
    code=digest("".join(f.read_text() for f in sorted(Path("app").glob("*.py")))),
)


async def connect():
    return await psycopg.AsyncConnection.connect(
        os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=4
    )


async def one(c, q, *args):
    return await (await c.execute(q, args)).fetchone()


async def rows(c, q, *args):
    return await (await c.execute(q, args)).fetchall()


async def setup():
    async with await connect() as c:
        await c.execute("SELECT pg_advisory_xact_lock(713132)")
        await c.execute(Path("app/schema.sql").read_text())


@dataclass(frozen=True)
class Actor:
    user_id: str
    tenant_id: str
    role: str
    space: str = "live"
    fault: str = ""

    @property
    def key(self):
        return self.space, self.user_id

    def headers(self):
        return {
            "Authorization": "Bearer " + TOKENS[self.user_id],
            "x-lab": LAB,
            "x-space": self.space,
            "x-fault": self.fault,
        }


def auth(request: Request):
    for u in STATE["identities"]:
        if secrets.compare_digest(
            request.headers.get("authorization", "").encode(),
            ("Bearer " + TOKENS[u["user_id"]]).encode(),
        ):
            space = "live"
            fault = ""
            if request.headers.get("x-space"):
                if not secrets.compare_digest(request.headers.get("x-lab", ""), LAB):
                    raise HTTPException(403)
                space = request.headers["x-space"]
                if space != "live":
                    if not space.startswith("test-") or len(space) > 100:
                        raise HTTPException(400)
                    fault = request.headers.get("x-fault", "")
            return Actor(**u, space=space, fault=fault)
    raise HTTPException(401)


User = Annotated[Actor, Depends(auth)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9._-]{1,90}$")]
Service = Literal["auth", "upload", "search"]


class Search(Strict):
    query: str = Field(min_length=1, max_length=512)


class Empty(Strict):
    pass


class Status(Strict):
    service_id: Service


class Lookup(Strict):
    ticket_id: str = Field(pattern=r"^T[0-9a-fA-F]{1,40}$")


class Draft(Status):
    subject: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=1200)
    priority: Literal["P1", "P2", "P3"]


class Ticket(Draft):
    ticket_id: Id
    user_id: Id
    tenant_id: Id
    status: str


class Account(Strict):
    tenant_id: Id
    name: str
    plan: str
    region: Id
    storage_used_gib: int
    storage_limit_gib: int


class Incident(Status):
    region: Id
    status: str
    incident_id: str | None
    description: str


class Message(Strict):
    session: Id
    idempotency_key: Id
    text: str = Field(min_length=1, max_length=2000)


class Confirm(Strict):
    proposal_id: Id
    idempotency_key: Id


class Fact(Strict):
    value: str = Field(min_length=1, max_length=500)
