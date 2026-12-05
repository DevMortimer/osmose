"""Complete 28-layer + AdamW steps with revolve_slots=6 at long context on one GPU.

Qwen2.5-1.5B bf16 LoRA at 1,048,576 tokens, Qwen2.5-7B 4-bit NF4 QLoRA at 262,144 and 524,288 tokens. Each cell runs in
its own subprocess so one cell's host memory and NVMe ring never leak into the next. Needs a CUDA host (L4, A100 or an
8 GB RTX 3060 Ti) with enough free NVMe for the ring file listed under `budget`:

    python benchmarks/run_revolve_full_step.py --out benchmarks/revolve_proof_receipt.json

Without a GPU, `--dry-run` records only the exact budgets and the schedule for each cell:

    python benchmarks/run_revolve_full_step.py --dry-run --out benchmarks/revolve_proof_receipt.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

CELLS = [
    ("Qwen/Qwen2.5-1.5B", "bf16_lora_r16", 1_048_576),
    ("Qwen/Qwen2.5-7B", "4bit_nf4_qlora_r16", 262_144),
    ("Qwen/Qwen2.5-7B", "4bit_nf4_qlora_r16", 524_288),
]
SHAPES = {
    "Qwen/Qwen2.5-1.5B": dict(hidden_size=1536, intermediate_size=8960, num_attention_heads=12, num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=True),
    "Qwen/Qwen2.5-7B": dict(hidden_size=3584, intermediate_size=18944, num_attention_heads=28, num_key_value_heads=4, vocab_size=152064, tie_word_embeddings=False),
}
GIB = 1 << 30


def budgets(model_id: str, seq_len: int, args: argparse.Namespace) -> dict:
    """Exact NVMe ring bytes for the revolve schedule next to store-everything, from the model shape alone (meta device)."""
    import torch
    import transformers

    import osmose

    with torch.device("meta"):
        model = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(num_hidden_layers=28, **SHAPES[model_id])).to(torch.bfloat16)
    kw = dict(seq_len=seq_len, tile_tokens=args.tile_tokens, nvme_dir=args.nvme_dir, head_tile_size=1024,
              spill_working_to_nvme=False, check_available=False)
    revolve = osmose.preflight_budget(model, revolve_slots=args.revolve_slots, **kw)
    everything = osmose.preflight_budget(model, checkpoint_stride=1, **kw)
    return {
        "revolve_slots": args.revolve_slots,
        "forward_evals": revolve.revolve_forward_evals,
        "max_forwards_per_layer": revolve.revolve_max_forwards_per_layer,
        "boundary_slot_gib": round(revolve.boundary_slot_bytes / GIB, 3),
        "revolve_ring_slots": revolve.boundary_slots,
        "revolve_ring_gib": round(revolve.disk_required_bytes / GIB, 3),
        "store_everything_ring_slots": everything.boundary_slots,
        "store_everything_ring_gib": round(everything.disk_required_bytes / GIB, 3),
    }


def worker(args: argparse.Namespace) -> None:
    from bench_v2_rtx3060ti import load_1_5b_lora, load_7b_qlora, run_cell

    model_id, mode, default_seq_len = CELLS[args.cell]
    seq_len = args.seq_len or default_seq_len
    base, model = (load_1_5b_lora if "1.5B" in model_id else load_7b_qlora)(model_id)
    row = run_cell(
        model, model_id=model_id, mode=mode, seq_len=seq_len, tile_tokens=args.tile_tokens, tile_size=4096,
        head_tile_size=1024, checkpoint_stride=1, offload_io_weights=True, nvme_dir=args.nvme_dir,
        max_layers=None, min_disk_free_gib=args.min_free_disk_gib, max_nvme_gib=args.max_nvme_gib,
        do_opt_step=True, revolve_slots=args.revolve_slots,
    )
    args.row_out.write_text(json.dumps(row))
    del base, model


def driver(args: argparse.Namespace) -> None:
    receipt = {
        "schema": "osmose_revolve_full_step_v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run": args.dry_run,
        "cells": [],
    }
    if not args.dry_run:
        import torch

        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        receipt["hardware"] = {"torch": torch.__version__, "cuda": torch.version.cuda, "nvidia_smi": smi}
        args.nvme_dir.mkdir(parents=True, exist_ok=True)
    for i, (model_id, mode, default_seq_len) in enumerate(CELLS):
        if args.only is not None and i != args.only:
            continue
        seq_len = args.seq_len or default_seq_len
        cell = {"model_id": model_id, "mode": mode, "seq_len": seq_len, "budget": budgets(model_id, seq_len, args)}
        if args.dry_run:
            cell["run"] = {"status": "NOT_RUN"}
        else:
            with tempfile.TemporaryDirectory(dir=args.nvme_dir) as td:
                row_out = Path(td) / "row.json"
                cmd = [
                    sys.executable, __file__, "--worker", "--cell", str(i), "--row-out", str(row_out),
                    "--seq-len", str(seq_len), "--nvme-dir", str(args.nvme_dir), "--tile-tokens", str(args.tile_tokens),
                    "--revolve-slots", str(args.revolve_slots), "--min-free-disk-gib", str(args.min_free_disk_gib),
                    "--max-nvme-gib", str(args.max_nvme_gib),
                ]
                rc = subprocess.run(cmd, timeout=args.cell_timeout_s).returncode
                cell["run"] = json.loads(row_out.read_text()) if row_out.exists() else {"status": "WORKER_FAILED", "returncode": rc}
        receipt["cells"].append(cell)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print("ALL DONE:", args.out, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("benchmarks/revolve_proof_receipt.json"))
    ap.add_argument("--nvme-dir", type=Path, default=Path("build/nvme_ring_revolve"))
    ap.add_argument("--tile-tokens", type=int, default=16384)
    ap.add_argument("--revolve-slots", type=int, default=6)
    ap.add_argument("--min-free-disk-gib", type=float, default=4.0)
    ap.add_argument("--max-nvme-gib", type=float, default=64.0)
    ap.add_argument("--cell-timeout-s", type=int, default=12 * 3600)
    ap.add_argument("--only", type=int, help="run just this cell index")
    ap.add_argument("--seq-len", type=int, help="override the token count of the selected cells")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--cell", type=int)
    ap.add_argument("--row-out", type=Path)
    args = ap.parse_args()
    worker(args) if args.worker else driver(args)


if __name__ == "__main__":
    main()
