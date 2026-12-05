"""CUDA parity of revolve_slots=6 against checkpoint_stride=1 on a real 28-layer Qwen2.5-1.5B bf16 LoRA (r=16).

Compares loss, LoRA gradients and the weights after one AdamW step, with LoRA dropout off and on:

    python benchmarks/colab_revolve_parity.py --seq-len 32768 --out parity.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch

from bench_v2_rtx3060ti import load_1_5b_lora
from osmose.v2 import run_v2_tiled_fwd_bwd


def one_step(model, ids, args, nvme_dir, **kw):
    params = [p for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    m = run_v2_tiled_fwd_bwd(
        model, ids, ids, tile_tokens=args.tile_tokens, tile_size=4096, head_tile_size=1024,
        nvme_dir=nvme_dir, offload_io_weights=True, min_free_disk_gib=4.0, **kw,
    )
    grads = [p.grad.detach().clone() for p in params]
    torch.optim.AdamW(params, lr=1e-4).step()
    return m, grads, [p.detach().clone() for p in params]


def compare(model, ids, args, nvme_dir, seed):
    params = [p for p in model.parameters() if p.requires_grad]
    start = [p.detach().clone() for p in params]
    ref_m, ref_g, ref_w = one_step(model, ids, args, nvme_dir, checkpoint_stride=1, rng_seed=seed)
    with torch.no_grad():
        for p, s in zip(params, start):
            p.copy_(s)
    rev_m, rev_g, rev_w = one_step(model, ids, args, nvme_dir, revolve_slots=args.revolve_slots, rng_seed=seed)
    with torch.no_grad():
        for p, s in zip(params, start):
            p.copy_(s)
    grad_scale = max(float(g.float().abs().max()) for g in ref_g)
    return {
        "loss_stride1": ref_m.loss,
        "loss_revolve": rev_m.loss,
        "loss_abs_diff": abs(ref_m.loss - rev_m.loss),
        "grad_max_abs_diff": max(float((a.float() - b.float()).abs().max()) for a, b in zip(ref_g, rev_g)),
        "grad_max_abs": grad_scale,
        "weight_max_abs_diff_after_adamw": max(float((a.float() - b.float()).abs().max()) for a, b in zip(ref_w, rev_w)),
        "stride1_ring_gib": round(ref_m.nvme_file_gib, 3),
        "revolve_ring_gib": round(rev_m.nvme_file_gib, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=32768)
    ap.add_argument("--tile-tokens", type=int, default=16384)
    ap.add_argument("--revolve-slots", type=int, default=6)
    ap.add_argument("--nvme-dir", type=Path, default=Path("build/nvme_ring_parity"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.nvme_dir.mkdir(parents=True, exist_ok=True)

    _, model = load_1_5b_lora(lora_dropout=0.1)
    ids = torch.randint(10, 50000, (1, args.seq_len), device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    result = {"gpu": torch.cuda.get_device_name(), "seq_len": args.seq_len, "layers": 28, "revolve_slots": args.revolve_slots}
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(dir=args.nvme_dir) as td:
        model.eval()
        result["dropout_0"] = compare(model, ids, args, td, seed=7)
        model.train()
        result["dropout_0.1"] = compare(model, ids, args, td, seed=7)
    result["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
