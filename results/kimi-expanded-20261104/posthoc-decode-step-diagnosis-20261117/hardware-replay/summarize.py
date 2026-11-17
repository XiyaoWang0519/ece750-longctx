"""Summarize paired replay observations in milliseconds without fitting a model."""
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (root / "replay.jsonl").read_text().splitlines()]
original = "968e29ef8a16138ac601177e0895fef632ff5cf22f23112a5fa352d82e4e7af0"
assert (root / "job.status").read_text().strip() == "EXIT 0"
traj = [r for r in rows if r["event"] == "trajectory"]
assert sorted(r["rep"] for r in traj) == list(range(6))
assert all(r["logits_sha256"] == original for r in traj)
table = {mode: [] for mode in ("clean", "instrumented")}
for rep in range(6):
    pair = [r for r in rows if r["event"] == "target" and r["rep"] == rep]
    assert [r["step"] for r in pair] == [23, 30]
    early, late = pair
    measured = "segments" in early
    assert measured == ("segments" in late)
    delta = late["ms"] - early["ms"]
    item = dict(rep=rep, step23_ms=early["ms"], step30_ms=late["ms"], delta_ms=delta)
    if measured:
        assert early["segments"].keys() == late["segments"].keys()
        item["stage_delta_ms"] = {k: late["segments"][k] - v for k, v in early["segments"].items()}
        assert abs(sum(item["stage_delta_ms"].values()) - delta) < 1e-6
    table["instrumented" if measured else "clean"].append(item)
stats = {}
for mode, items in table.items():
    assert len(items) == 3
    stats[mode] = {k: statistics.mean(i[k] for i in items) for k in ("step23_ms", "step30_ms", "delta_ms")}
    if mode == "instrumented":
        stats[mode]["stage_delta_ms"] = {k: statistics.mean(i["stage_delta_ms"][k] for i in items)
                                         for k in items[0]["stage_delta_ms"]}
report = {"scope": "Post-hoc diagnosis on one frozen configuration. No fitting.",
          "units": "ms", "aggregation": "mean within-run paired differences",
          "original_logits_sha256": original, "summary": stats, "individual_pairs": table}
(root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(stats, indent=2))
