#!/usr/bin/env python3
"""Summarize physical CUDA activity without treating annotation ranges as work."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def summarize(run, baseline):
    rows = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    controls = [e for e in rows if e["event"] == "profile_uninstrumented_controls"]
    baseline_1m = next(e for e in baseline["results"] if e["total_tokens"] == 1048576)
    summaries = []
    for profile in (e for e in rows if e["event"] == "activity_profile"):
        tokens = profile["tokens"]
        gpu_ms = profile["gpu_activity_sum_ms"]
        groups = defaultdict(float)
        for item in profile["categories"]:
            category = item["category"]
            group = ("KV_H2D" if category == "kv_h2d" else
                     "MLA_expansion" if category == "mla_expand" else
                     "attention_and_casts" if category.startswith("attention_") else "other")
            groups[group] += item["device_activity_ms"]
        groups["other"] += profile["unattributed_device_activity_ms"]
        physical = defaultdict(lambda: {"ms": 0.0, "calls": 0})
        trace = run / Path(profile["trace"]).name
        with gzip.open(trace, "rt") as handle:
            events = json.load(handle)["traceEvents"]
        h2d_trace_bytes = 0
        for event in events:
            if event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
                continue
            entry = physical[event["name"]]
            entry["ms"] += event["dur"] / 1000
            entry["calls"] += 1
            if event.get("cat") == "gpu_memcpy" and "HtoD" in event["name"]:
                h2d_trace_bytes += event.get("args", {}).get("bytes", 0)
        control = next((e for e in controls if e["total_tokens"] == profile["context_tokens"]), None)
        control_seconds = control["mean_seconds_per_token"] if control else None
        copy_ms = groups.get("KV_H2D", 0)
        summaries.append({
            "label": profile["label"], "context_tokens": profile["context_tokens"],
            "cache_replay": profile["cache_replay"], "captured_tokens": tokens,
            "cuda_activity_ms_per_token": gpu_ms / tokens,
            "instrumented_wall_ms_per_token": profile["wall_seconds_instrumented"] * 1000 / tokens,
            "uninstrumented_control_ms_per_token": control_seconds * 1000 if control_seconds else None,
            "prior_real_1M_ms_per_token": baseline_1m["latency_ms"]["mean"],
            "groups": [{"category": name, "cuda_ms_per_token": value / tokens,
                        "share_of_device_activity": value / gpu_ms if gpu_ms else None}
                       for name, value in sorted(groups.items(), key=lambda pair: -pair[1])],
            "kv_h2d_bytes_per_token": profile["h2d_bytes"] / tokens,
            "all_trace_h2d_bytes": h2d_trace_bytes,
            "kv_h2d_copy_activity_GB_per_second": profile["h2d_bytes"] / 1e9 / (copy_ms / 1000) if copy_ms else None,
            "instrumented_wall_without_gpu_activity_ms_per_token": profile["wall_without_gpu_activity_ms"] / tokens,
            "top_physical_cuda_activities": [{"name": name, "ms_per_token": entry["ms"] / tokens,
                                               "calls_per_token": entry["calls"] / tokens}
                                              for name, entry in sorted(physical.items(), key=lambda pair: -pair[1]["ms"])[:20]],
            "trace": str(trace), "limitations": profile["caveats"],
        })
    return {"run": str(run), "status": (run / "status").read_text().strip(),
            "profiles": summaries,
            "note": "GPU activity shares are not end-to-end wall-time shares. Replay is a shape diagnostic, not real long-context inference. No speedup is established."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run, json.loads(args.baseline.read_text()))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for profile in result["profiles"]:
        print(json.dumps({k:v for k,v in profile.items() if k != "top_physical_cuda_activities"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
