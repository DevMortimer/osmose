"""Benchmark Osmose v2 on Qwen2.5-7B 4-bit NF4 QLoRA: flat GPU VRAM from 65,536 to 524,288 tokens on an 8 GB card.

Each cell runs in its own subprocess so one cell's host memory and NVMe ring never leak into the next:

    python benchmarks/bench_v2_7b_rtx3060ti.py --out benchmarks/rtx3060ti_v2_7b_qlora_flat_vram.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

CELLS = [
    # (seq_len, layers to run; None = all 28 with an optimizer step)
    (65536, None),
    (131072, 2),
    (262144, 2),
    (524288, 1),
]


def host_rss_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def watchdog(limit_gib: float, stop: threading.Event) -> None:
    while not stop.wait(0.5):
        if host_rss_gib() > limit_gib:
            print(json.dumps({"status": "HOST_OOM_GUARD", "limit_gib": limit_gib}), flush=True)
            os._exit(3)


def worker(args: argparse.Namespace) -> None:
    import torch

    from bench_v2_rtx3060ti import load_7b_qlora, run_cell

    stop = threading.Event()
    threading.Thread(target=watchdog, args=(args.host_rss_limit_gib, stop), daemon=True).start()
    base, model = load_7b_qlora()
    row = run_cell(
        model, model_id="Qwen/Qwen2.5-7B", mode="4bit_nf4_qlora_r16",
        seq_len=args.seq_len, tile_tokens=args.tile_tokens, tile_size=4096, head_tile_size=1024,
        checkpoint_stride=1, offload_io_weights=True, nvme_dir=args.nvme_dir,
        max_layers=args.layers, min_disk_free_gib=args.min_disk_free_gib, max_nvme_gib=args.max_nvme_gib,
        do_opt_step=args.layers is None,
    )
    row["peak_host_rss_gib"] = round(host_rss_gib(), 3)
    stop.set()
    args.row_out.write_text(json.dumps(row))
    del base, model, torch


def driver(args: argparse.Namespace) -> None:
    import torch
    import transformers
    import bitsandbytes as bnb
    import peft

    props = torch.cuda.get_device_properties(0)
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    args.nvme_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    if args.resume and args.out.exists():
        kept = [r for r in json.loads(args.out.read_text())["qwen25_7b_4bit_qlora"] if r.get("status") == "OK"]
    receipt = {
        "schema": "osmose_v2_rtx3060ti_7b_qlora_flat_vram_v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "peft": peft.__version__, "bitsandbytes": bnb.__version__, "device_name": props.name,
            "total_vram_gib": round(props.total_memory / 2**30, 3), "nvidia_smi": smi,
        },
        "qwen25_7b_4bit_qlora": [],
    }
    done = {r["seq_len"]: r for r in kept}
    for seq_len, layers in CELLS:
        if seq_len in done:
            receipt["qwen25_7b_4bit_qlora"].append(done[seq_len])
            continue
        with tempfile.TemporaryDirectory(dir=args.nvme_dir) as td:
            row_out = Path(td) / "row.json"
            cmd = [
                sys.executable, __file__, "--worker", "--seq-len", str(seq_len), "--row-out", str(row_out),
                "--nvme-dir", str(args.nvme_dir), "--tile-tokens", str(args.tile_tokens),
                "--min-disk-free-gib", str(args.min_disk_free_gib), "--max-nvme-gib", str(args.max_nvme_gib),
                "--host-rss-limit-gib", str(args.host_rss_limit_gib),
            ] + (["--layers", str(layers)] if layers else [])
            rc = subprocess.run(cmd, timeout=args.cell_timeout_s).returncode
            if row_out.exists():
                row = json.loads(row_out.read_text())
            else:
                row = {"model_id": "Qwen/Qwen2.5-7B", "seq_len": seq_len, "status": "WORKER_FAILED", "returncode": rc}
        receipt["qwen25_7b_4bit_qlora"].append(row)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n")
        if row.get("status") != "OK":
            break
    print("ALL DONE:", args.out, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("benchmarks/rtx3060ti_v2_7b_qlora_flat_vram.json"))
    ap.add_argument("--nvme-dir", type=Path, default=Path("build/nvme_ring_7b"))
    ap.add_argument("--tile-tokens", type=int, default=16384)
    ap.add_argument("--min-disk-free-gib", type=float, default=16.0)
    ap.add_argument("--max-nvme-gib", type=float, default=18.5)
    ap.add_argument("--host-rss-limit-gib", type=float, default=14.0)
    ap.add_argument("--cell-timeout-s", type=int, default=7200)
    ap.add_argument("--resume", action="store_true", help="keep OK cells of an existing receipt, rerun the rest")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--row-out", type=Path)
    args = ap.parse_args()
    worker(args) if args.worker else driver(args)


if __name__ == "__main__":
    main()
