import json
from pathlib import Path

import tiktoken

root = Path(__file__).parent / "results"
enc = tiktoken.get_encoding("o200k_base")


def estimate(path):
    judge = json.loads(path.read_text(encoding="utf-8"))["judge"]
    trace = judge["trace"]
    call = next(s for s in trace["steps"] if s["stage"] == "llm" and s["status"] == "ok")
    prompt = 3 + sum(
        3 + len(enc.encode(m["role"])) + len(enc.encode_ordinary(m["content"])) for m in call["context"]
    )
    completion = len(enc.encode_ordinary(judge["raw"]))
    return {
        "input": prompt,
        "output": completion,
        "estimated_usd": round((prompt * 0.15 + completion * 0.6) / 1_000_000, 9),
        "reserved_usd": trace["cost_usd"],
        "unpriced_attempts": trace["retries"],
    }


def main():
    report = {}
    for path in sorted(root.glob("*/*/*.json")):
        if path.parent.parent.name not in ["eval", "dev"]:
            continue
        group = str(path.parent.relative_to(root))
        report.setdefault(group, {})[path.stem] = estimate(path)
    for name, runs in report.items():
        total = {k: round(sum(r[k] for r in runs.values()), 9) for k in next(iter(runs.values()))}
        print(name, total)
        runs["total"] = total
    (root / "judge_cost.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
