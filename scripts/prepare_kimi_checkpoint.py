#!/usr/bin/env python3
"""Download one pinned BF16 snapshot without duplicating the HF weight cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

MODEL = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
REVISION = "e1df551a447157d4658b573f9a695d57658590e9"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--available-quota-bytes", type=int, required=True,
                        help="Actual remaining group quota, checked before this download")
    parser.add_argument("--reserve-bytes", type=int, default=2 * 2**30)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    allowed = []
    sizes = {}
    for sibling in info.siblings:
        name = sibling.rfilename
        if name.endswith((".safetensors", ".json", ".model", ".jinja")) or name == "tokenization_kimi.py":
            if sibling.size is None:
                raise RuntimeError(f"Missing official file size: {name}")
            allowed.append(name)
            sizes[name] = sibling.size
    existing_bytes = 0
    for name, size in sizes.items():
        candidate = args.destination / name
        if candidate.is_file() and candidate.stat().st_size == size:
            existing_bytes += size
    remaining = sum(sizes.values()) - existing_bytes
    args.destination.mkdir(parents=True, exist_ok=True)
    filesystem_free = shutil.disk_usage(args.destination).free
    plan = {"repo_id": MODEL, "revision": REVISION, "expected_file_bytes": sizes,
            "download_remaining_bytes": remaining, "reserve_bytes": args.reserve_bytes,
            "available_quota_bytes": args.available_quota_bytes, "filesystem_free_bytes": filesystem_free}
    print(json.dumps(plan, indent=2), flush=True)
    if min(args.available_quota_bytes, filesystem_free) < remaining + args.reserve_bytes:
        raise SystemExit("Insufficient group quota or disk space; no model weight download started")
    snapshot_download(repo_id=MODEL, revision=REVISION, local_dir=args.destination,
                      allow_patterns=allowed, max_workers=3)
    for name, size in sizes.items():
        if (args.destination / name).stat().st_size != size:
            raise RuntimeError(f"Incomplete snapshot file: {name}")
    # Download validation is handled by HF's pinned revision/etag checks; hash
    # small metadata and reviewed tokenizer code for provenance at probe time.
    plan["metadata_sha256"] = {
        name: hashlib.sha256((args.destination / name).read_bytes()).hexdigest()
        for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json", "tokenization_kimi.py")
    }
    path = args.destination / "capacity_snapshot.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(plan, indent=2) + "\n")
    temporary.replace(path)
    print(f"Pinned BF16 snapshot ready: {path}", flush=True)


if __name__ == "__main__":
    main()
