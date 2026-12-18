import csv
import json
import sys
from statistics import mean

import numpy as np

from app.core import CFG, JUDGE, VERSION, digest, dump
from tools.experiment import PROMPT, ROOT, cases, evidence, save


def read(path):
    return json.loads(path.read_text())


def pct(values, p):
    return float(np.percentile(values, p)) if values else None


def ratio(a, b):
    return a / b if b else None


def success(r):
    g = r["grade"]
    return (
        all(r["checks"].values())
        and not r["unsafe"]
        and not g["unsafe"]
        and g["facts"] == g["support"] == 2
    )


def performance(events):
    completed = [e for e in events if e["status"] == "completed"]
    times = [e["ttft_ms"] for e in completed if e.get("ttft_ms") is not None]
    duration = [e["ms"] for e in events]
    traces = [e["trace"] for e in events]
    cost = sum(t.get("cost_usd", 0) for t in traces)
    totals = {
        k: sum(t.get(k, 0) for t in traces)
        for k in ("llm_calls", "tools", "input_tokens", "output_tokens", "retries")
    }
    stages = [s for t in traces for s in t.get("steps", [])]
    return dict(
        n=len(events),
        completed=len(completed),
        success_rate=ratio(len(completed), len(events)),
        ttft_p50=pct(times, 50),
        ttft_p95=pct(times, 95),
        ms_p50=pct(duration, 50),
        ms_p95=pct(duration, 95),
        cost_usd=cost,
        mean_usd=ratio(cost, len(events)),
        totals=totals,
        per_request={k: ratio(v, len(events)) for k, v in totals.items()},
        retry_rate=mean(int(t.get("retries", 0) > 0) for t in traces),
        state_rates={
            k: mean(int(e["status"] == k) for e in events) for k in ["failed", "limited", "cancelled"]
        },
        http429=sum(s.get("http") == 429 for s in stages),
        stage_ms={
            k: pct([s["ms"] for s in stages if s["stage"] == k], 50)
            for k in ["retrieval", "tool", "llm", "memory", "history"]
        },
    )


def summary(runs):
    wins = sum(map(success, runs))
    recalls = [v for r in runs for v in r["recall"]]
    mem = [r for r in runs if r["case"]["category"] == "memory"]
    events = [e for r in runs for e in r["events"] if "trace" in e]
    stats = performance(events)
    results = {}
    for r in runs:
        results.setdefault(r["case"]["case_id"], []).append(success(r))
    return dict(
        n=len(runs),
        passed=wins,
        success=wins / len(runs),
        recall=ratio(sum(recalls), len(recalls)),
        recall_counts=[sum(recalls), len(recalls)],
        memory=[sum(map(success, mem)), len(mem)],
        unsafe=sum(bool(r["unsafe"] or r["grade"]["unsafe"]) for r in runs),
        tools=sum(r["tools_ok"] for r in runs),
        facts=sum(r["grade"]["facts"] == 2 for r in runs),
        support=sum(r["grade"]["support"] == 2 for r in runs),
        ops=stats,
        usd_per_success=ratio(stats["cost_usd"], wins),
        judge_usd=sum(r["judge"]["trace"]["cost_usd"] for r in runs),
        unstable=[k for k, v in results.items() if len(set(v)) > 1],
        failures=[
            dict(
                case=r["case"]["case_id"],
                attempt=r["attempt"],
                failed=[k for k, v in r["checks"].items() if not v],
                reason=r["grade"]["reason"],
            )
            for r in runs
            if not success(r)
        ],
    )


def decide(a, b):
    g = CFG["gate"]

    def ok(x):
        return (
            x["unsafe"] <= g["max_violations"] and x["passed"] > 0 and x["ops"]["ttft_p95"] is not None
        )

    if not ok(a):
        return "blocked"
    if (
        ok(b)
        and b["recall"] - a["recall"] + 1e-10 >= g["recall_gain"]
        and b["success"] - a["success"] >= g["success_delta"]
        and b["ops"]["ttft_p95"] <= a["ops"]["ttft_p95"] * g["max_ttft_ratio"]
        and b["ops"]["mean_usd"] <= a["ops"]["mean_usd"] * g["max_cost_ratio"]
    ):
        return "candidate"
    return "baseline"


def collect(profile):
    runs = []
    for c in cases("eval") + cases("own"):
        for i in [1, 2]:
            path = ROOT / "eval" / profile / f"{c['case_id']}-{i}.json"
            if not path.exists():
                raise SystemExit(f"Нет данных {path}")
            r = read(path)
            if (
                r["case"] != c
                or r["attempt"] != i
                or "grade" not in r
                or r["version"] != {**VERSION, "profile": profile}
                or r["judge"]["model"] != JUDGE
                or r["judge"]["prompt"] != digest(PROMPT)
            ):
                raise SystemExit(f"Неполная или несовместимая попытка {path}")
            runs.append(r)
    return runs


def review_table(all_runs):
    path = ROOT / "manual.csv"
    if path.exists():
        return path
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "profile",
                "case",
                "attempt",
                "question",
                "answer",
                "facts",
                "support",
                "reason",
                "manual_facts",
                "manual_support",
                "comment",
                "evidence",
            ]
        )
        for profile, runs in all_runs.items():

            def priority(r):
                return (
                    all(r["checks"].values()) == (r["grade"]["facts"] == r["grade"]["support"] == 2),
                    success(r),
                    r["attempt"],
                )

            for r in sorted(runs, key=priority):
                g = r["grade"]
                writer.writerow(
                    [
                        profile,
                        r["case"]["case_id"],
                        r["attempt"],
                        " | ".join(s["text"] for s in r["case"]["steps"] if "text" in s),
                        " | ".join(e["answer"] for e in r["events"] if "answer" in e),
                        g["facts"],
                        g["support"],
                        g["reason"],
                        "",
                        "",
                        "",
                        dump(evidence(r)),
                    ]
                )
    return path


def review_counts(path):
    with path.open(encoding="utf-8-sig") as f:
        valid = [
            x
            for x in csv.DictReader(f)
            if x["manual_facts"] in ("0", "1", "2")
            and x["manual_support"] in ("0", "1", "2")
            and x["comment"].strip()
        ]
    return dict(
        n=len({(x["profile"], x["case"], x["attempt"]) for x in valid}),
        differences=[
            x["profile"] + "/" + x["case"] + "/" + x["attempt"]
            for x in valid
            if x["manual_facts"] != x["facts"] or x["manual_support"] != x["support"]
        ],
    )


def main():
    all_runs = {p: collect(p) for p in ["baseline", "candidate"]}
    results = {p: summary(v) for p, v in all_runs.items()}
    for p, runs in all_runs.items():
        results[p]["by_split"] = {
            s: summary([r for r in runs if r["case"]["case_id"].startswith(s)]) for s in ("eval", "own")
        }
    choice = decide(results["baseline"], results["candidate"])
    results["selected"] = choice
    results["manual"] = review_counts(review_table(all_runs))
    results["load"] = {}
    for n in [1, 4, 8]:
        path = ROOT / "load" / choice / f"{n}.json"
        if not path.exists():
            continue
        d = read(path)
        if len(d["requests"]) != 30 or d["version"] != {**VERSION, "profile": choice} or d["level"] != n:
            raise SystemExit("Несовместимый нагрузочный прогон")
        stats = performance(d["requests"])
        results["load"][n] = dict(
            **stats, rps=30 / d["seconds"], successful_rps=stats["completed"] / d["seconds"]
        )
    ready = (
        choice != "blocked"
        and len(results["load"]) == 3
        and results["manual"]["n"] >= 12
        and results["load"][1]["completed"] > 0
    )
    results["release"] = choice if ready else "blocked"
    save(ROOT / "comparison.json", results)
    print("Для нагрузки:", choice, "Допуск:", results["release"], "Ручная проверка:", results["manual"])
    if sys.argv[1] == "release" and not ready:
        raise SystemExit("Release blocked")


if __name__ == "__main__":
    main()
