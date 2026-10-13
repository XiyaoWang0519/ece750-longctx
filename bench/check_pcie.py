"""Verify the PCIe numbers in the proposal.

Open question from the proposal: is the measured 7.33 "GiB/s" really GiB/s (2^30) or GB/s (1e9)?
7.33 GiB/s = 7.87 GB/s, close to the ~7.9 GB/s ceiling of PCIe Gen3 x8, so the slot may have
negotiated x8 instead of x16. This script prints both units and the negotiated link while it is busy
(the link drops to Gen1 when idle, so querying an idle GPU gives a misleading answer).

    python bench/check_pcie.py            # on eceubuntu2 / ecetesla*
"""
import subprocess
import threading
import time

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.common import write_result  # noqa: E402


def link_status(out):
    q = "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
    try:
        out["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader", "-i", "0"]).decode().strip()
    except Exception as e:
        out["nvidia_smi"] = f"unavailable: {e}"


def bandwidth(src, dst, iters=20):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        dst.copy_(src, non_blocking=True)
    end.record()
    torch.cuda.synchronize()
    sec = start.elapsed_time(end) / 1e3
    nbytes = src.numel() * src.element_size() * iters
    return nbytes / sec


def main():
    assert torch.cuda.is_available(), "run this on a GPU server"
    n = 512 * 2**20  # 512 MiB
    gpu = torch.empty(n, dtype=torch.uint8, device="cuda")
    pinned = torch.empty(n, dtype=torch.uint8).pin_memory()
    pageable = torch.empty(n, dtype=torch.uint8)

    status = {}
    th = threading.Timer(0.3, link_status, args=(status,))  # query while copies are running
    th.start()
    t_end = time.time() + 1.0
    while time.time() < t_end:
        gpu.copy_(pinned)
    th.join()
    torch.cuda.synchronize()

    res = {}
    for name, src, dst in [("h2d_pinned", pinned, gpu), ("d2h_pinned", gpu, pinned),
                           ("h2d_pageable", pageable, gpu)]:
        bw = sum(bandwidth(src, dst) for _ in range(3)) / 3
        res[f"{name}_GBps"] = round(bw / 1e9, 2)
        res[f"{name}_GiBps"] = round(bw / 2**30, 2)

    # small copies: per-call latency matters for B3 / CPU split (q, k, v, out are a few KiB per layer)
    small = torch.empty(16 * 1024, dtype=torch.uint8).pin_memory()
    small_gpu = torch.empty_like(small, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(1000):
        small_gpu.copy_(small, non_blocking=True)
        torch.cuda.synchronize()
    res["h2d_16KiB_roundtrip_us"] = round((time.perf_counter() - t0) * 1e3, 2)  # 1000 iters -> us each

    write_result({"bench": "pcie", "link_under_load": status.get("nvidia_smi"), **res})
    print("\nGen3 x16 ~ 15.8 GB/s theoretical (~12-13 achievable); Gen3 x8 ~ 7.9 GB/s.")


if __name__ == "__main__":
    main()
