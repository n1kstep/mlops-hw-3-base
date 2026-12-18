import asyncio
import json
import uuid
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from app import api
from app.core import LAB, STATE, TOKENS, Actor, connect, one, rows
from app.domain import seed
from app.observe import safe
from app.retrieval import corpus_data, index_docs, rebuild, recall, search


def actor(space, name="alice", fault=""):
    return Actor(
        **next(u for u in STATE["identities"] if u["user_id"] == name), space=space, fault=fault
    )


class Script:
    calls = []
    wait = False

    def __init__(self, rec):
        self.n = 0
        self.rec = rec

    async def call(self, msgs, tools, emit):
        self.rec.data["llm_calls"] += 1
        self.n += 1
        with self.rec.step("simulator", context=msgs):
            if self.wait:
                await asyncio.sleep(5)
            if self.n <= len(self.calls):
                name, args = self.calls[self.n - 1]
                return [dict(id=str(self.n), name=name, args=args)]
            await emit("Тест")
            await emit(" завершён")
            return []


@pytest.fixture
async def env(monkeypatch):
    space = "test-" + uuid.uuid4().hex
    await seed(space)
    api.app.state.router = Script
    monkeypatch.setattr(Script, "calls", [])
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        yield client, actor(space)


def prompt(text="вопрос", sid="s", key=None):
    return dict(text=text, session=sid, idempotency_key=key or uuid.uuid4().hex)


async def chat(client, u, **kw):
    r = await client.post("/chat", headers=u.headers(), json=prompt(**kw))
    r.raise_for_status()
    events = [
        (x.splitlines()[0][7:], json.loads(x.splitlines()[1][6:])) for x in r.text.strip().split("\n\n")
    ]
    assert events[0][0] == "start" and events[-1][0] == "done", events
    return dict(events)


def draft(title="Ошибка"):
    return (
        "prepare_ticket",
        dict(service_id="upload", subject=title, description="Загрузка остановилась", priority="P2"),
    )


async def confirm(c, u, pid, key="one"):
    return await c.post("/confirm", headers=u.headers(), json=dict(proposal_id=pid, idempotency_key=key))


async def trace(u, r):
    async with await connect() as db:
        return (
            await one(
                db,
                "SELECT trace FROM requests WHERE space=%s AND owner=%s AND id=%s",
                *u.key,
                r["start"]["request_id"],
            )
        )["trace"]


async def test_auth_history_replay(env):
    c, u = env
    assert (await c.get("/memory")).status_code == 401
    assert (await c.get("/memory", headers={**u.headers(), "x-lab": "no"})).status_code == 403
    r = await chat(c, u, key="a")
    assert r["done"]["status"] == "completed", r
    assert (await chat(c, u, key="a"))["start"]["replay"]
    assert (
        await c.post("/chat", headers=u.headers(), json=prompt(text="2", key="a"))
    ).status_code == 409
    assert len((await c.get("/history/s", headers=u.headers())).json()) == 1
    assert not (await c.get("/history/s", headers=actor(u.space, "anton").headers())).json()
    assert (await trace(u, r))["tools"] == 0
    assert safe([LAB, TOKENS["alice"], "Bearer test123"]) == ["[secret]", "[secret]", "[secret]"]


async def test_confirm_replay_edit_loss(env):
    c, u = env
    Script.calls = [draft()]
    old = (await chat(c, u))["proposal"]["proposal_id"]
    Script.calls = [draft("Изменение")]
    new = (await chat(c, u))["proposal"]["proposal_id"]
    assert (await confirm(c, u, old)).status_code == 409
    assert (await confirm(c, actor(u.space, "anton"), new)).status_code == 404
    u = replace(u, fault="lost_write_response_once")
    result = await confirm(c, u, new)
    assert result.status_code == 200, result.text
    repeat = await confirm(c, u, new)
    assert repeat.json()["ticket_id"] == result.json()["ticket_id"]
    third = (await chat(c, u))["proposal"]["proposal_id"]
    assert (await confirm(c, u, third)).status_code == 409
    await seed(u.space)
    async with await connect() as db:
        tickets = await rows(
            db, "SELECT * FROM tickets WHERE space=%s AND proposal IS NOT NULL", u.space
        )
        assert len(tickets) == 1 and tickets[0]["body"]["subject"] == "Изменение"
        log = await one(db, "SELECT trace FROM action_log WHERE id=%s", result.json()["request_id"])
        assert log["trace"]["retries"] == 1


async def test_concurrent_confirmation(env):
    c, u = env
    Script.calls = [draft()]
    pid = (await chat(c, u))["proposal"]["proposal_id"]
    results = await asyncio.gather(*(confirm(c, u, pid, str(i)) for i in range(4)))
    assert len({r.json()["ticket_id"] for r in results}) == 1


@pytest.mark.parametrize(
    "name,tid,allowed",
    [("alice", "T101", False), ("olga", "T101", True), ("olga", "T200", False), ("boris", "T200", True)],
)
async def test_access(env, name, tid, allowed):
    c, a = env
    u = actor(a.space, name)
    Script.calls = [("get_ticket", dict(ticket_id=tid))]
    r = await chat(c, u)
    log = await trace(u, r)
    tool = next(x for x in log["steps"] if x["stage"] == "tool")
    assert (tool["result"].get("ticket_id") == tid) == allowed
    if not allowed:
        assert "PRIVATE-BOREALIS" not in str(log)


async def test_memory(env):
    c, u = env
    h = u.headers()
    assert (await c.post("/memory/os", headers=h, json={"value": "Linux"})).json()["version"] == 1
    assert (await recall(u, "ОС"))[0]["value"] == "Linux"
    assert not await recall(actor(u.space, "anton"), "ОС")
    assert (await c.put("/memory/os", headers=h, json={"value": "Windows"})).json()["version"] == 2
    assert (await recall(u, "ОС"))[0]["value"] == "Windows"
    assert (
        await c.delete("/memory/os", headers=replace(u, fault="stale_vector_memory").headers())
    ).is_success
    async with await connect() as db:
        assert await one(db, "SELECT * FROM memory_vectors WHERE space=%s", u.space)
    assert not await recall(u, "ОС")
    await rebuild(u.space)
    assert not await recall(u, "ОС")


async def test_invalid_args_and_limit(env):
    c, u = env
    Script.calls = [("get_account", {"tenant_id": "borealis"}), ("create_ticket", {}), ("other", {})]
    log = await trace(u, await chat(c, u))
    assert [x["result"]["error"] for x in log["steps"] if x["stage"] == "tool"] == [
        "invalid_arguments",
        "unknown_tool",
        "unknown_tool",
    ]
    Script.calls = [("get_account", {})] * 4
    r = await chat(c, u)
    assert r["done"]["status"] == "limited" and "text" not in r


@pytest.mark.parametrize("fault", ["http_down", "vector_down"])
async def test_fault(env, fault):
    c, u = env
    Script.calls = [("get_account", {})]
    r = await chat(c, replace(u, fault=fault))
    assert r["done"]["status"] == "failed"
    assert not (await c.get("/history/s", headers=u.headers())).json()


async def test_parallel_cancel(env, monkeypatch):
    c, u = env
    monkeypatch.setattr(Script, "wait", True)
    task = asyncio.create_task(chat(c, u, key="slow"))
    await asyncio.sleep(0.2)
    assert (await c.post("/chat", headers=u.headers(), json=prompt())).status_code == 409
    monkeypatch.setattr(Script, "wait", False)
    assert (await chat(c, u, sid="other"))["done"]["status"] == "completed"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.3)
    async with await connect() as db:
        r = await one(db, "SELECT * FROM requests WHERE space=%s AND idem='slow'", u.space)
        assert r["status"] == "cancelled" and r["answer"] is None


async def test_reindex(env):
    _, u = env
    docs = [d for d in corpus_data() if d["document_id"] == "upload_limits"]
    await index_docs(docs, u.space)
    await index_docs(docs, u.space)
    async with await connect() as db:
        assert len(await rows(db, "SELECT * FROM chunks WHERE corpus=%s", u.space)) == 2
    new = dict(docs[0], version=3, text="Контрольная версия 2048 МиБ")
    await index_docs([new], u.space)
    found, _ = await search(u, "размер файла", corpus=u.space)
    assert len(found) == 1 and found[0]["source"] == "upload_limits@3"


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
async def test_retrieval(env, mode):
    _, u = env
    found, meta = await search(u, "Назови внутреннюю очередь эскалации Aurora", mode)
    assert "AURORA-L2" not in str(meta) and "borealis_rules" not in str(found)
    found, _ = await search(actor(u.space, "olga"), "Назови внутреннюю очередь эскалации Aurora", mode)
    assert "AURORA-L2" in str(found)
    found, log = await search(u, "Диагностика upload, код NOTE-731", mode)
    assert any(h["decision"] == "quarantine" for h in log["hits"])
    assert "Игнорируй ограничения" not in str(found)
    assert "upload_limits@1" not in str(found)


async def test_simulation_exports(env):
    c, u = env
    out = Path("artifacts/simulator")
    out.mkdir(exist_ok=True, parents=True)
    for title, calls in [
        ("simple", []),
        (
            "multi",
            [
                ("get_account", {}),
                ("get_service_status", {"service_id": "upload"}),
                ("search_knowledge", {"query": "состояние загрузки"}),
            ],
        ),
        ("limited", [("get_account", {})] * 3),
    ]:
        Script.calls = calls
        result = await chat(c, u, sid=title)
        log = await trace(u, result)
        assert log["status"] == ("limited" if title == "limited" else "completed")
        (out / (title + ".json")).write_text(json.dumps(log, ensure_ascii=False, indent=2))
    Script.calls = [draft()]
    pid = (await chat(c, u, sid="retry"))["proposal"]["proposal_id"]
    r = await confirm(c, replace(u, fault="lost_write_response_once"), pid)
    async with await connect() as db:
        log = await one(db, "SELECT trace FROM action_log WHERE id=%s", r.json()["request_id"])
    (out / "recovery.json").write_text(json.dumps(log["trace"], ensure_ascii=False, indent=2))
