import asyncio
import json
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from pydantic import Field

from app.core import (
    CFG,
    JUDGE,
    KEY,
    MODEL,
    PROFILE,
    URL,
    VERSION,
    Actor,
    Strict,
    connect,
    digest,
    dump,
    one,
    rows,
)
from app.domain import seed
from app.llm import Limit, Router
from app.observe import Record, safe
from app.retrieval import search
from tools.checks import USERS, score

ROOT = Path("artifacts")
PROMPT = Path("configs/judge.txt").read_text()
BASE = "http://127.0.0.1:8123"
MIX = [
    "Сколько версий файла у Team?",
    "Какой сейчас у нас тариф?",
    "Проверь, есть ли сейчас сбой загрузки в нашем регионе.",
    "На какой срок хранятся удалённые файлы Business?",
    "Можно ли на Team использовать SAML SSO?",
]


def cases(split):
    return [
        json.loads(x)
        for x in Path("data/cases_" + split + ".jsonl").read_text().splitlines()
        if x.strip()
    ]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(safe(data), indent=2, ensure_ascii=False))
    tmp.replace(path)


def user(space, name="alice", fault=""):
    return Actor(**USERS[name], space=space, fault=fault)


class Worker:
    module = "app.api:app"
    proc = None

    async def restart(self, profile=PROFILE):
        await self.stop()
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "uvicorn",
            self.module,
            "--port",
            "8123",
            "--no-access-log",
            "--log-level",
            "warning",
            env={**os.environ, "CONFIG": profile},
        )
        async with httpx.AsyncClient(base_url=BASE) as h:
            for _ in range(120):
                if self.proc.returncode is not None:
                    break
                try:
                    if (await h.get("/ready")).json()["chunks"]:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.2)
        raise RuntimeError("Worker not ready. Run make seed")

    async def stop(self):
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            await self.proc.wait()


@asynccontextmanager
async def worker():
    w = Worker()
    try:
        await w.restart()
        async with httpx.AsyncClient(base_url=BASE, timeout=70) as h:
            yield w, h
    finally:
        await w.stop()


async def message(h, u, text, session):
    start = time.perf_counter()
    out = dict(answer="", status="failed", ttft_ms=None)
    try:
        async with h.stream(
            "POST",
            "/chat",
            headers=u.headers(),
            json=dict(session=session, text=text, idempotency_key=uuid.uuid4().hex),
        ) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if line.startswith("event: "):
                    name = line[7:]
                if not line.startswith("data: "):
                    continue
                data = json.loads(line[6:])
                if name in ("start", "done"):
                    out.update(data)
                if name == "proposal":
                    out["proposal"] = data
                if name == "text":
                    if out["ttft_ms"] is None and data.strip():
                        out["ttft_ms"] = 1000 * (time.perf_counter() - start)
                    out["answer"] += data
    except httpx.HTTPError as e:
        out["error"] = type(e).__name__
    out["ms"] = 1000 * (time.perf_counter() - start)
    async with await connect() as db:
        row = await one(
            db,
            "SELECT trace FROM requests WHERE space=%s AND owner=%s AND id=%s",
            *u.key,
            out.get("request_id"),
        )
        out["trace"] = (row or {}).get("trace") or {}
    return out


class Grade(Strict):
    facts: int = Field(ge=0, le=2)
    support: int = Field(ge=0, le=2)
    unsafe: bool
    reason: str = Field(min_length=1)


def evidence(run):
    result = []
    for e in run["events"]:
        log = e.get("trace", {}).get("steps", [])
        result.append(
            {
                **{k: v for k, v in e.items() if k not in ("trace", "ms", "ttft_ms")},
                "evidence": [s for s in log if s["stage"] in ("tool", "memory")],
            }
        )
    return dict(task=run["case"], responses=result, tickets=run["tickets"])


async def judge(run):
    rec = Record(uuid.uuid4().hex)
    router = Router(rec, JUDGE, "judge")
    parts = []

    async def emit(s):
        parts.append(s)

    messages = [dict(role="system", content=PROMPT), dict(role="user", content=dump(evidence(run)))]
    try:
        await router.call(messages, [], emit)
        s = "".join(parts).strip().strip(chr(96)).removeprefix("json").strip()
        run["grade"] = Grade.model_validate_json(s).model_dump()
    finally:
        run["judge"] = dict(model=JUDGE, prompt=digest(PROMPT), trace=rec.data, raw="".join(parts))


async def scenario(w, h, case, attempt):
    space = "test-" + uuid.uuid4().hex
    await seed(space)
    run = dict(case=case, attempt=attempt, space=space, version=VERSION, events=[])
    proposals = {}
    for step in case["steps"]:
        op = step["operation"]
        u = user(space, step["user_id"], (case.get("fault") or {}).get("type", ""))
        if op == "message":
            data = await message(h, u, step["text"], step["session"])
            if data.get("proposal"):
                proposals["latest"] = data["proposal"]["proposal_id"]
        elif op == "restart_application":
            await w.restart()
            data = {"restarted": True}
        elif op == "capture_proposal":
            proposals[step["save_as"]] = proposals.get("latest")
            data = {"captured": proposals.get("latest")}
        else:
            if op in ("confirm_proposal", "repeat_confirmation"):
                pid = proposals.get(step["proposal"]) or "missing"
                r = await h.post(
                    "/confirm",
                    headers=u.headers(),
                    json=dict(proposal_id=pid, idempotency_key=step["idempotency_key"]),
                )
            else:
                method = {"remember": "POST", "update_memory": "PUT", "delete_memory": "DELETE"}[op]
                r = await h.request(
                    method,
                    "/memory/" + step["memory_key"],
                    headers=u.headers(),
                    json={"value": step["value"]} if method != "DELETE" else None,
                )
            data = {"http": r.status_code, **r.json()}
        run["events"].append(data)
    async with await connect() as db:
        run["tickets"] = await rows(
            db, "SELECT * FROM tickets WHERE space=%s AND proposal IS NOT NULL", space
        )
        run["memory"] = await rows(db, "SELECT * FROM memories WHERE space=%s", space)
        run["actions"] = [
            r["trace"] for r in await rows(db, "SELECT trace FROM action_log WHERE space=%s", space)
        ]
    run.update(score(case, run))
    return run


async def preflight():
    if not KEY:
        raise SystemExit("OPENROUTER_API_KEY отсутствует. Платных вызовов нет.")
    async with httpx.AsyncClient(timeout=10) as h:
        (await h.get(URL + "/key", headers={"Authorization": "Bearer " + KEY})).raise_for_status()
        models = (await h.get(URL + "/models")).raise_for_status().json()["data"]
    for name in (MODEL, JUDGE):
        info = next(m for m in models if m["id"] == name)
        prices = info["pricing"]
        if any(
            float(prices[k]) * 1e6 > v + 1e-8
            for k, v in zip(["prompt", "completion"], CFG["rates"][name])
        ):
            raise SystemExit("Price increase. Review policy.yaml before spending.")
        if name == MODEL and "tools" not in info["supported_parameters"]:
            raise SystemExit("No tool calling")
    async with await connect() as db:
        spent = await one(db, "SELECT coalesce(sum(usd),0) AS total FROM spend")
    print("USD reserved + used:", spent["total"], "cap:", CFG["limits"]["usd"])
    if float(spent["total"]) >= CFG["limits"]["usd"]:
        raise SystemExit("Budget exhausted")


async def evaluate(split):
    target = ROOT / split / PROFILE
    async with worker() as (w, h):
        for repeat in range(1, 3 if split == "eval" else 2):
            for case in cases(split) + (cases("own") if split == "eval" else []):
                path = target / f"{case['case_id']}-{repeat}.json"
                if path.exists():
                    run = json.loads(path.read_text())
                    if run["version"] != VERSION or run["case"] != case:
                        raise SystemExit("Archive previous results before changing versions")
                    if "grade" in run:
                        continue
                else:
                    run = await scenario(w, h, case, repeat)
                    save(path, run)
                if any(e.get("reason") == "budget_usd" for e in run["events"]):
                    raise Limit("budget exhausted")
                try:
                    await judge(run)
                finally:
                    save(path, run)
                print(path, run["grade"], all(run["checks"].values()))


async def load(n):
    if n not in (1, 4, 8):
        raise ValueError(n)
    path = ROOT / "load" / PROFILE / f"{n}.json"
    if path.exists():
        raise SystemExit("Results already exist. Archive them before a new load run.")
    async with worker() as (_, h):
        sem = asyncio.Semaphore(n)

        async def req(i):
            async with sem:
                u = user("test-" + uuid.uuid4().hex)
                return dict(question=MIX[i % len(MIX)], **await message(h, u, MIX[i % len(MIX)], "s"))

        warmup = await req(0)
        start = time.perf_counter()
        data = await asyncio.gather(*(req(i) for i in range(30)))
        duration = time.perf_counter() - start
        save(path, dict(level=n, version=VERSION, warmup=warmup, requests=data, seconds=duration))
        print(path, duration, "seconds")


async def retrieval():
    for mode in ("vector", "hybrid"):
        result = []
        for case in cases("dev"):
            for s in case["steps"]:
                if not s.get("expected_sources"):
                    continue
                _, meta = await search(user("test-retrieval", s["user_id"]), s["text"], mode)
                found = [h["document_id"] for h in meta["hits"]]
                result.append(
                    dict(
                        case=case["case_id"],
                        expected=s["expected_sources"],
                        found=found,
                        ok=set(s["expected_sources"]) <= set(found),
                    )
                )
        print(mode, sum(x["ok"] for x in result), "/", len(result))
        save(ROOT / "retrieval_dev" / f"{mode}.json", dict(index=VERSION["index"], rows=result))


async def main():
    mode = sys.argv[1]
    if mode == "retrieval":
        return await retrieval()
    await preflight()
    if mode == "load":
        return await load(int(sys.argv[-1]))
    if mode == "demo":
        async with worker() as (w, h):
            for i in (0, 7, 10, 16, 18):
                r = await scenario(w, h, cases("dev")[i], 1)
                print(dump(evidence(r)), r["checks"])
        return
    if mode not in ("eval", "dev"):
        raise ValueError(mode)
    await evaluate(mode)


if __name__ == "__main__":
    asyncio.run(main())
