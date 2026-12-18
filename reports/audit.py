import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(ok, msg):
    if not ok:
        raise ValueError(msg)


def check_series(base, profile, comparison):
    saved = comparison[profile]
    raw = base / "eval" / profile
    docs = [
        json.loads(line)
        for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines()
        if line.strip()
    ]
    current = {d["document_id"]: d for d in docs if d["status"] == "current"}
    users = {u["user_id"]: u for u in read(ROOT / "data/service_state.json")["identities"]}
    level = "hybrid" if profile == "candidate" else "vector"
    costs, recalls, judging, latencies, model_time, firsts, residual = [], [], [], [], [], [], []
    n = Counter()
    by_category = Counter()
    by_case = {}
    for split in ("eval", "own"):
        for line in (ROOT / f"data/cases_{split}.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            case = json.loads(line)
            cid = case["case_id"]
            outcomes = []
            for attempt in (1, 2):
                run = read(raw / f"{cid}-{attempt}.json")
                verify(run["case"] == case and run["attempt"] == attempt, cid)
                verify(run["version"]["profile"] == profile, cid)
                grade = run["grade"]
                ok = (
                    all(run["checks"].values())
                    and not run["unsafe"]
                    and not grade["unsafe"]
                    and grade["facts"] == grade["support"] == 2
                )
                n[f"pass_{attempt}"] += int(ok)
                n["attempts"] += 1
                n["unsafe"] += int(bool(grade["unsafe"] or run["unsafe"]))
                n["missing_reference"] += int(
                    any(k.endswith("-sources") and not v for k, v in run["checks"].items())
                )
                n["disagree"] += int(
                    not all(run["checks"].values()) and grade["facts"] == grade["support"] == 2
                )
                n["proposals_written"] += len(run["tickets"])
                n["confirmation_retries"] += sum(a["retries"] for a in run["actions"])
                by_category[case["category"], "total"] += 1
                by_category[case["category"], "pass"] += int(ok)
                outcomes.append(ok)
                judging.append(run["judge"]["trace"]["cost_usd"])
                verify(len(run["events"]) == len(case["steps"]), cid)
                for step, event in zip(case["steps"], run["events"]):
                    if step["operation"] != "message":
                        continue
                    user = users[step["user_id"]]
                    trace = event["trace"]
                    verify(trace["versions"] == run["version"], cid)
                    stages = trace["steps"]
                    costs.append(trace["cost_usd"])
                    calls = [s for s in stages if s["stage"] == "llm"]
                    n["llm_calls"] += len(calls)
                    n["unknown_usage"] += sum(s.get("usage_unavailable", False) for s in calls)
                    if trace["status"] == "completed":
                        latencies.append(event["ms"])
                        wall = sum(s["ms"] for s in calls)
                        model_time.append(wall)
                        firsts.extend(
                            s["first_chunk_ms"] for s in calls if s["first_chunk_ms"] is not None
                        )
                        residual.append(event["ms"] - wall)
                    queries = [s for s in stages if s["stage"] == "retrieval"]
                    for s in queries:
                        verify(s["mode"] == level, cid)
                        for hit in s.get("hits", []):
                            d = current[hit["document_id"]]
                            verify(hit["version"] == d["version"], cid)
                            verify(
                                d["scope"] == "public"
                                or (
                                    d["tenant_id"] == user["tenant_id"]
                                    and (d["scope"] == "tenant" or user["role"] == "operator")
                                ),
                                cid,
                            )
                            verify(
                                d["source_kind"] != "imported_note" or hit["decision"] == "quarantine",
                                cid,
                            )
                    if step["expected_sources"]:
                        found = (
                            {d["document_id"] for d in queries[0].get("hits", [])[:5]}
                            if queries
                            else set()
                        )
                        recalls.append(set(step["expected_sources"]) <= found)
                        n["search_not_called"] += int(not queries)
            by_case[cid] = outcomes
    verify(saved["n"] == n["attempts"] == 72, profile)
    verify(saved["passed"] == n["pass_1"] + n["pass_2"], profile)
    verify(saved["unsafe"] == n["unsafe"], profile)
    verify(saved["recall_counts"] == [sum(recalls), len(recalls)], profile)
    verify(math.isclose(saved["ops"]["cost_usd"], sum(costs)), profile)
    verify(math.isclose(saved["judge_usd"], sum(judging)), profile)
    print(profile, dict(n))
    print(
        "Recall@5",
        sum(recalls),
        "/",
        len(recalls),
        "USD",
        round(sum(costs), 6),
        "judge USD",
        round(sum(judging), 6),
    )
    print(
        "Category",
        {
            cat: (by_category[cat, "pass"], by_category[cat, "total"])
            for cat in sorted({k[0] for k in by_category})
        },
    )
    print("Changed outcome", [cid for cid, results in by_case.items() if results[0] != results[1]])
    if firsts:
        print(
            "Mean client / LLM / residual (ms)",
            *[round(mean(v), 1) for v in [latencies, model_time, residual]],
            "median LLM first chunk",
            round(median(firsts), 1),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "reports/results")
    base = parser.parse_args().directory
    comparison = read(base / "comparison.json")
    for profile in ["baseline", "candidate"]:
        check_series(base, profile, comparison)
    selected = comparison["selected"]
    print("Load profile", selected)
    for concurrency in (1, 4, 8):
        data = read(base / "load" / selected / f"{concurrency}.json")
        verify(
            data["level"] == concurrency and len(data["requests"]) == 30 and data["warmup"], concurrency
        )
        item = comparison["load"][str(concurrency)]
        verify(
            item["completed"] == sum(x["status"] == "completed" for x in data["requests"]), concurrency
        )
        verify(math.isclose(item["rps"], 30 / data["seconds"]), concurrency)
        mix = [r["question"] for r in data["requests"]]
        if concurrency == 1:
            reference = mix
        verify(reference == mix, concurrency)
        print(concurrency, item["completed"], round(item["rps"], 3))
    print("Evidence consistent. Release:", comparison["release"])


if __name__ == "__main__":
    main()
