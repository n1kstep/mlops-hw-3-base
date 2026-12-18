import asyncio
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from app.actions import confirm, publish
from app.agent import Agent
from app.core import (
    DOMAIN,
    INDEX,
    KEY,
    LIMIT,
    PROFILE,
    URL,
    VERSION,
    Confirm,
    Fact,
    Id,
    Message,
    User,
    connect,
    dump,
    one,
    rows,
    setup,
)
from app.llm import Limit, Router
from app.observe import Record, safe, tracer
from app.retrieval import model, mutate

slots = asyncio.Semaphore(LIMIT["concurrency"])


@asynccontextmanager
async def lifespan(app):
    await setup()
    await asyncio.to_thread(model)
    yield


app = FastAPI(lifespan=lifespan)
app.state.router = Router


@app.get("/", response_class=HTMLResponse)
def home():
    return Path("app/index.html").read_text()


@app.get("/ready")
async def ready():
    async with await connect() as c:
        return await one(c, "SELECT count(*) AS chunks FROM chunks WHERE active AND corpus=%s", INDEX)


@app.get("/health")
async def health():
    result = dict(**await ready(), version=VERSION, llm="no_key", domain=False, traces=False)
    async with httpx.AsyncClient(timeout=5) as h:
        for name, path in [
            ("domain", DOMAIN + "/ready"),
            ("traces", "http://traces:16686/api/services"),
        ]:
            try:
                result[name] = (await h.get(path)).is_success
            except httpx.HTTPError:
                pass
        if KEY:
            try:
                r = await h.get(URL + "/key", headers={"Authorization": "Bearer " + KEY})
                result["llm"] = "available" if r.is_success else f"http_{r.status_code}"
            except httpx.HTTPError:
                result["llm"] = "offline"
    return result


@app.post("/memory/{name}")
async def remember(name: Id, f: Fact, u: User):
    return await mutate(u, name, f.value, "remember")


@app.put("/memory/{name}")
async def update(name: Id, f: Fact, u: User):
    return await mutate(u, name, f.value, "update_memory")


@app.delete("/memory/{name}")
async def forget(name: Id, u: User):
    return await mutate(u, name, None, "delete_memory")


@app.get("/memory")
async def memory(u: User):
    async with await connect() as c:
        return await rows(
            c,
            "SELECT name,version,value FROM memories WHERE space=%s AND owner=%s AND NOT deleted",
            *u.key,
        )


@app.get("/history/{sid}")
async def history(sid: Id, u: User):
    async with await connect() as c:
        return await rows(
            c,
            "SELECT id,question,answer,profile FROM requests WHERE space=%s AND owner=%s AND sid=%s AND status='completed' ORDER BY started",
            *u.key,
            sid,
        )


@app.get("/requests/{rid}")
async def status(rid: Id, u: User):
    async with await connect() as c:
        r = await one(
            c,
            "SELECT id,status,profile,answer FROM requests WHERE id=%s AND space=%s AND owner=%s",
            rid,
            *u.key,
        )
        if not r:
            raise HTTPException(404)
        return r


@app.post("/confirm")
async def confirmation(body: Confirm, u: User):
    rec = Record(uuid.uuid4().hex)
    try:
        async with asyncio.timeout(LIMIT["deadline_s"]), slots:
            with rec.step("confirm", proposal=body.proposal_id):
                result = await confirm(u, body, rec)
                return dict(**result, request_id=rec.data["request_id"])
    except (httpx.HTTPError, TimeoutError):
        raise HTTPException(503, "Повторите подтверждение с прежним ключом")
    finally:
        rec.data["duration_ms"] = rec.ms()
        async with await connect() as c:
            await c.execute(
                "INSERT INTO action_log VALUES(%s,%s,%s,%s)",
                (rec.data["request_id"], *u.key, Jsonb(safe(rec.data))),
            )


async def begin(u, msg, rid):
    try:
        async with await connect() as c:
            await c.execute(
                "INSERT INTO sessions(space,owner,sid) VALUES(%s,%s,%s) ON CONFLICT DO NOTHING",
                (*u.key, msg.session),
            )
            await c.execute(
                """UPDATE requests SET status='failed' WHERE space=%s AND owner=%s AND sid=%s
                AND status='running' AND started<now()-(%s * interval '1 second')""",
                (*u.key, msg.session, LIMIT["deadline_s"] + 10),
            )
            await c.execute(
                """INSERT INTO requests(id,space,owner,sid,idem,question,profile,status,epoch)
                SELECT %s,space,owner,sid,%s,%s,%s,'running',epoch FROM sessions WHERE space=%s AND owner=%s AND sid=%s""",
                (rid, msg.idempotency_key, msg.text, PROFILE, *u.key, msg.session),
            )
    except UniqueViolation:
        async with await connect() as c:
            r = await one(
                c,
                "SELECT * FROM requests WHERE space=%s AND owner=%s AND idem=%s",
                *u.key,
                msg.idempotency_key,
            )
            if (
                not r
                or r["sid"] != msg.session
                or r["question"] != msg.text
                or r["status"] != "completed"
            ):
                raise HTTPException(
                    409,
                    "Диалог занят, ключ конфликтует или попытка не завершена. Для новой генерации нужен новый ключ.",
                )
            return r


def event(name, data):
    return f"event: {name}\ndata: {dump(data)}\n\n"


async def finish(agent, rec, state):
    u = agent.u
    async with await connect() as c:
        with rec.step("persist"):
            if state == "completed" and agent.proposal:
                await publish(c, u, agent.msg.session, agent.proposal)
                rec.data["proposal"] = agent.proposal
            await c.execute(
                "UPDATE requests SET status=%s,answer=%s WHERE id=%s",
                (state, agent.answer if state == "completed" else None, rec.data["request_id"]),
            )
        rec.data.update(status=state, duration_ms=rec.ms())
        await c.execute(
            "UPDATE requests SET trace=%s WHERE id=%s", (Jsonb(safe(rec.data)), rec.data["request_id"])
        )


async def generate(agent, rec, queue):
    with tracer.start_as_current_span(
        "chat", record_exception=False, set_status_on_exception=False
    ) as root:
        root.set_attribute("request_id", rec.data["request_id"])
        await run_agent(agent, rec, queue)


async def run_agent(agent, rec, queue):
    state = "failed"
    try:
        with rec.step("agent"):
            async with (
                asyncio.timeout_at(
                    asyncio.get_running_loop().time() + max(0, LIMIT["deadline_s"] - rec.ms() / 1000)
                ),
                slots,
            ):
                await agent.run()
                state = "completed"
    except asyncio.CancelledError:
        state = "cancelled"
        raise
    except Limit as e:
        state = "limited"
        rec.data["reason"] = str(e)
    except Exception as e:
        rec.data["reason"] = type(e).__name__
    finally:
        try:
            await asyncio.shield(finish(agent, rec, state))
        except Exception:
            state = "failed"
            rec.data["reason"] = "persistence_failed"
        if state == "completed" and agent.proposal:
            queue.put_nowait(("proposal", agent.proposal))
        queue.put_nowait(("done", dict(status=state, reason=rec.data.get("reason"))))


@app.post("/chat")
async def chat(msg: Message, u: User, request: Request):
    rid = uuid.uuid4().hex
    rec = Record(rid)
    replay = await begin(u, msg, rid)

    async def stream():
        if replay:
            yield event("start", dict(request_id=replay["id"], replay=True))
            yield event("text", replay["answer"])
            if replay["trace"].get("proposal"):
                yield event("proposal", replay["trace"]["proposal"])
            yield event("done", {"status": "completed"})
            return
        queue = asyncio.Queue()

        async def send(kind, value):
            if kind == "text" and "stream_started" not in rec.data:
                with rec.step("stream"):
                    rec.data["stream_started"] = True
            queue.put_nowait((kind, value))

        agent = Agent(u, msg, rec, send, router=getattr(request.app.state, "router", Router))
        task = asyncio.create_task(generate(agent, rec, queue))
        try:
            yield event("start", dict(request_id=rid, profile=PROFILE))
            while True:
                try:
                    kind, data = await asyncio.wait_for(queue.get(), timeout=0.5)
                except TimeoutError:
                    if await request.is_disconnected():
                        break
                    if task.done():
                        break
                    continue
                yield event(kind, data)
                if kind == "done":
                    break
        finally:
            if not task.done():
                task.cancel()
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                pass

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
