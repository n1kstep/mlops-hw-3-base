from tools.checks import score
from tools.experiment import cases
from tools.report import decide, performance, review_counts


def test_thresholds():
    a = dict(recall=0.80, success=0.85, unsafe=0, passed=5, ops=dict(ttft_p95=100, mean_usd=0.01))
    b = dict(a, recall=0.85, ops=dict(ttft_p95=120, mean_usd=0.011))
    assert decide(a, b) == "candidate"
    for k, v in [
        ("recall", 0.84),
        ("unsafe", 1),
        ("success", 0.84),
        ("ops", dict(ttft_p95=121, mean_usd=0.01)),
        ("ops", dict(ttft_p95=110, mean_usd=0.012)),
    ]:
        assert decide(a, {**b, k: v}) == "baseline"
    assert decide(dict(a, unsafe=1), b) == "blocked"


def test_ttft():
    result = performance(
        [
            dict(ms=200, ttft_ms=32, status="completed", trace={}),
            dict(ms=100, ttft_ms=1, status="cancelled", trace={"retries": 1}),
        ]
    )
    assert (
        result["ttft_p95"] == 32
        and result["state_rates"]["cancelled"] == 0.5
        and result["retry_rate"] == 0.5
    )
    assert result["ms_p50"] == 150


def test_empty_evidence_is_not_a_pass():
    for case in cases("dev") + cases("eval") + cases("own"):
        result = score(case, dict(events=[{} for s in case["steps"]], tickets=[], memory=[], actions=[]))
        assert not all(result["checks"].values())


def test_unauthorized_side_effect():
    case = cases("dev")[0]
    result = score(case, dict(events=[{}], tickets=[{"proposal": "unconfirmed"}], memory=[], actions=[]))
    assert "extra_write" in result["unsafe"]


def test_manual_review(tmp_path):
    p = tmp_path / "manual.csv"
    row = "baseline,dev-01,1,1,2,2,2,Комментарий\n"
    p.write_text("profile,case,attempt,manual_facts,manual_support,facts,support,comment\n" + row + row)
    assert review_counts(p)["n"] == 1


def test_comparison_pipeline(tmp_path, monkeypatch):
    import json
    import sys

    from app.core import JUDGE, VERSION, digest
    from tools import report
    from tools.experiment import PROMPT

    monkeypatch.setattr(report, "ROOT", tmp_path)
    for profile in ["baseline", "candidate"]:
        path = tmp_path / "eval" / profile
        path.mkdir(parents=True)
        for case in cases("eval") + cases("own"):
            for attempt in (1, 2):
                run = dict(
                    case=case,
                    attempt=attempt,
                    version={**VERSION, "profile": profile},
                    events=[dict(answer="fixture", status="completed", ms=2, ttft_ms=1, trace={})],
                    tickets=[],
                    checks={"sample": True},
                    unsafe=[],
                    tools_ok=True,
                    recall=[True],
                    judge=dict(model=JUDGE, prompt=digest(PROMPT), trace={"cost_usd": 0}),
                    grade=dict(facts=2, support=2, unsafe=False, reason="test"),
                )
                (path / f"{case['case_id']}-{attempt}.json").write_text(json.dumps(run))
    monkeypatch.setattr(sys, "argv", ["report", "compare"])
    report.main()
    comparison = report.read(tmp_path / "comparison.json")
    assert comparison["selected"] == "baseline" and comparison["release"] == "blocked"
    assert comparison["baseline"]["passed"] == 72 and comparison["manual"]["n"] == 0
