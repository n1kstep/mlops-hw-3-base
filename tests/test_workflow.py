import uuid

import httpx

from app.domain import seed
from tools.experiment import BASE, ROOT, Worker, cases, message, save, scenario, user


async def test_switch_and_rollback():
    w = Worker()
    w.module = "tests.loopback:app"
    u = user("test-" + uuid.uuid4().hex)
    await seed(u.space)
    results = []
    try:
        async with httpx.AsyncClient(base_url=BASE, timeout=60) as h:
            for i, profile in enumerate(["baseline", "candidate", "baseline"]):
                await w.restart(profile)
                r = await message(h, u, "Проверь тариф", "switch")
                assert r["answer"] == "Тестовый ответ", r
                assert r["trace"]["versions"]["profile"] == profile
                assert r["trace"]["llm_calls"] == 2 and r["trace"]["tools"] == 1
                history = (await h.get("/history/switch", headers=u.headers())).raise_for_status().json()
                assert len(history) == i + 1
                results.append(dict(profile=profile, history=history, request_id=r["request_id"]))
            save(ROOT / "simulator" / "rollback.json", results)
            result = await scenario(w, h, cases("dev")[6], 1)
            assert all(result["checks"].values()) and result["tools_ok"]
    finally:
        await w.stop()


def test_custom():
    cs = cases("own")
    assert len({c["case_id"] for c in cs}) >= 12
    for category in ["memory", "access", "actions", "injection"]:
        assert sum(c["category"] == category for c in cs) >= 2
