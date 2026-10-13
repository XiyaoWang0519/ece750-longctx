"""Print results/results.jsonl as one table per benchmark (for the Friday numbers post)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "results.jsonl"
rows = defaultdict(list)
for line in path.read_text().splitlines():
    r = json.loads(line)
    rows[r.get("bench")].append(r)

SKIP = {"git", "python", "torch", "transformers", "cpu_threads", "user"}
for bench, rs in rows.items():
    cols = list(dict.fromkeys(k for r in rs for k in r if k not in SKIP and k != "bench"))
    print(f"\n## {bench}\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rs:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
