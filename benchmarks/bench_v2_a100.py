"""Benchmark Osmose v2 O(1)-VRAM sequence tiling on Colab A100 from 65,536 to 1,048,576 tokens."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

import osmose


def host_ram_gib() -> tuple[float, float]:
    rss = avail = 0.0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 2**20
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) / 2**20
    except OSError:
        pass
    return rss, avail


def load_1_5b_lora(model_id: str = "Qwen/Qwen2.5-1.5B"):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.005)
    model.eval()
    return base, model


def load_7b_qlora(model_id: str = "Qwen/Qwen2.5-7B"):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=qcfg,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.005)
    model.eval()
    return base, model


def run_cell(
    model,
    *,
    model_id: str,
    mode: str,
    seq_len: int,
    tile_tokens: int,
    tile_size: int,
    head_tile_size: int,
    checkpoint_stride: int,
    offload_io_weights: bool,
    nvme_dir: Path | None,
    max_layers: int | None,
    do_opt_step: bool,
) -> dict:
    total_layers = len(osmose.adapt_hf_model(model).layers)
    layers_run = total_layers if max_layers is None else min(total_layers, max_layers)
    scope = f"full_step_{total_layers}_layers" if layers_run == total_layers else f"measured_{layers_run}_layer_trace"

    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    weights_gib = torch.cuda.memory_allocated() / 2**30

    budget = osmose.preflight_budget(
        model, seq_len, tile_tokens, nvme_dir,
        head_tile_size=head_tile_size,
        checkpoint_stride=checkpoint_stride,
        max_layers=layers_run,
        check_available=True,
    )
    print(
        f"[{model_id} | {mode}] S={seq_len:,} W={tile_tokens} stride={checkpoint_stride} "
        f"scope={scope} budget_ok={budget.ok} ram_req={budget.host_ram_required_bytes/2**30:.2f}GiB "
        f"disk_req={budget.disk_required_bytes/2**30:.2f}GiB",
        flush=True,
    )
    if not budget.ok:
        return {
            "model_id": model_id,
            "mode": mode,
            "seq_len": seq_len,
            "scope": scope,
            "status": "PREFLIGHT_REFUSED",
            "reason": budget.reason,
            "budget": budget.as_dict(),
        }

    torch.manual_seed(0)
    ids = torch.randint(10, 50000, (1, seq_len), device="cuda")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4) if do_opt_step else None

    engine = osmose.wrap_model(
        model,
        tile_tokens=tile_tokens,
        tile_size=tile_size,
        head_tile_size=head_tile_size,
        checkpoint_stride=checkpoint_stride,
        nvme_dir=nvme_dir,
        offload_io_weights=offload_io_weights,
        preflight=True,
        max_layers=max_layers,
    )
    m = engine.step(ids)
    grad_norms = [p.grad.float().norm() for p in model.parameters() if p.grad is not None]
    grad_norm = float(torch.norm(torch.stack(grad_norms)).item()) if grad_norms else 0.0
    opt_s = 0.0
    if opt is not None:
        t_opt = time.perf_counter()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        opt_s = time.perf_counter() - t_opt
    else:
        model.zero_grad(set_to_none=True)

    peak_vram_gib = torch.cuda.max_memory_allocated() / 2**30
    total_s = m.step_seconds + opt_s
    rss_gib, avail_gib = host_ram_gib()
    leftovers = list(nvme_dir.glob("osmose_v2_*")) if nvme_dir is not None else []
    per_layer_s = m.step_seconds / layers_run

    row = {
        "model_id": model_id,
        "mode": mode,
        "seq_len": seq_len,
        "tile_tokens": tile_tokens,
        "tile_size": tile_size,
        "head_tile_size": head_tile_size,
        "checkpoint_stride": checkpoint_stride,
        "offload_io_weights": offload_io_weights,
        "scope": scope,
        "layers_run": layers_run,
        "total_layers": total_layers,
        "optimizer_step_completed": bool(opt is not None and layers_run == total_layers),
        "status": "OK",
        "loss": round(m.loss, 5),
        "grad_norm": round(grad_norm, 5),
        "step_seconds": round(total_s, 2),
        "fwd_seconds": round(m.fwd_seconds, 2),
        "bwd_seconds": round(m.bwd_seconds, 2),
        "opt_seconds": round(opt_s, 3),
        "per_layer_seconds": round(per_layer_s, 2),
        "extrapolated_full_step_seconds": round(per_layer_s * total_layers, 1) if layers_run < total_layers else round(total_s, 2),
        "tokens_per_sec": round(seq_len / total_s, 2) if layers_run == total_layers else None,
        "weights_vram_gib": round(weights_gib, 3),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "pinned_host_gib": round(m.pinned_host_gib, 3),
        "host_rss_gib": round(rss_gib, 3),
        "host_avail_gib": round(avail_gib, 3),
        "nvme_file_gib": round(m.nvme_file_gib, 3),
        "nvme_write_ms": round(m.nvme_write_ms, 2),
        "nvme_read_ms": round(m.nvme_read_ms, 2),
        "nvme_cleaned_up": len(leftovers) == 0,
        "d2h_ms": round(m.d2h_ms, 2),
        "h2d_ms": round(m.h2d_ms, 2),
        "stall_ms": round(m.stall_ms, 2),
        "stall_pct_of_step": round(100.0 * m.stall_ms / max(1.0, total_s * 1000.0), 4),
        "overlap_efficiency": round(m.overlap_efficiency, 4),
        "attn_backend": m.attn_backend,
    }
    del ids, opt
    gc.collect()
    torch.cuda.empty_cache()
    print("RESULT:", json.dumps(row), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("benchmarks/a100_v2_1m_flat_vram.json"))
    ap.add_argument("--nvme-dir", type=Path, default=Path("build/nvme_ring_a100"))
    ap.add_argument("--tile-tokens", type=int, default=16384)
    ap.add_argument("--max-1m-full-minutes", type=float, default=42.0)
    ap.add_argument("--stage", choices=["all", "ladder_short", "524k", "1m_trace", "1m_full", "7b"], default="all")
    ap.add_argument("--skip-7b", action="store_true")
    args = ap.parse_args()

    import peft
    import transformers

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.nvme_dir.mkdir(parents=True, exist_ok=True)

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    props = torch.cuda.get_device_properties(0)
    _, ram_avail = host_ram_gib()
    disk_free = shutil.disk_usage(args.nvme_dir).free / 2**30

    receipt = {
        "schema": "osmose_v2_a100_1m_flat_vram_v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "device_name": props.name,
            "total_vram_gib": round(props.total_memory / 2**30, 3),
            "host_ram_avail_gib": round(ram_avail, 2),
            "disk_free_gib": round(disk_free, 2),
            "nvidia_smi": smi,
        },
        "qwen25_1_5b_bf16_lora": [],
        "qwen25_7b_4bit_qlora": [],
    }

    def save():
        args.out.write_text(json.dumps(receipt, indent=2) + "\n")

    save()

    # 1. Qwen2.5-1.5B bf16 LoRA
    if args.stage in ("all", "ladder_short", "524k", "1m_trace", "1m_full"):
        b15, m15 = load_1_5b_lora()
        try:
            short_cells = [
                (65536, 1, None, True, None),
                (131072, 1, None, True, None),
                (262144, 1, None, True, None),
            ]
            if args.stage in ("all", "ladder_short"):
                for S, stride, max_l, do_opt, use_nvme in short_cells:
                    row = run_cell(
                        m15, model_id="Qwen/Qwen2.5-1.5B", mode="bf16_lora_r16",
                        seq_len=S, tile_tokens=args.tile_tokens, tile_size=4096, head_tile_size=1024,
                        checkpoint_stride=stride, offload_io_weights=False, nvme_dir=use_nvme,
                        max_layers=max_l, do_opt_step=do_opt,
                    )
                    receipt["qwen25_1_5b_bf16_lora"].append(row)
                    save()

            if args.stage in ("all", "524k"):
                # Use NVMe ring for 524k boundaries so host RAM stays around 10 GiB with stride=1 (zero recompute)
                row = run_cell(
                    m15, model_id="Qwen/Qwen2.5-1.5B", mode="bf16_lora_r16",
                    seq_len=524288, tile_tokens=args.tile_tokens, tile_size=4096, head_tile_size=1024,
                    checkpoint_stride=1, offload_io_weights=False, nvme_dir=args.nvme_dir,
                    max_layers=None, do_opt_step=True,
                )
                receipt["qwen25_1_5b_bf16_lora"].append(row)
                save()

            if args.stage in ("all", "1m_trace"):
                trace_1m = run_cell(
                    m15, model_id="Qwen/Qwen2.5-1.5B", mode="bf16_lora_r16",
                    seq_len=1048576, tile_tokens=args.tile_tokens, tile_size=4096, head_tile_size=1024,
                    checkpoint_stride=1, offload_io_weights=False, nvme_dir=args.nvme_dir,
                    max_layers=4, do_opt_step=False,
                )
                receipt["qwen25_1_5b_bf16_lora"].append(trace_1m)
                save()

            if args.stage == "1m_full":
                full_1m = run_cell(
                    m15, model_id="Qwen/Qwen2.5-1.5B", mode="bf16_lora_r16",
                    seq_len=1048576, tile_tokens=args.tile_tokens, tile_size=4096, head_tile_size=1024,
                    checkpoint_stride=1, offload_io_weights=False, nvme_dir=args.nvme_dir,
                    max_layers=None, do_opt_step=True,
                )
                receipt["qwen25_1_5b_bf16_lora"].append(full_1m)
                save()
        finally:
            del m15, b15
            gc.collect()
            torch.cuda.empty_cache()

    # 2. Qwen2.5-7B 4-bit NF4 QLoRA: flat VRAM ladder 65k -> 131k -> 262k -> 524k -> 1M
    if (args.stage in ("all", "7b")) and not args.skip_7b:
        b7, m7 = load_7b_qlora()
        try:
            for S, stride, max_l, do_opt in [
                (65536, 1, None, True),
                (131072, 1, 4, False),
                (262144, 1, 2, False),
                (524288, 1, 2, False),
                (1048576, 1, 1, False),
            ]:
                use_nvme = args.nvme_dir if S >= 262144 else None
                row = run_cell(
                    m7, model_id="Qwen/Qwen2.5-7B", mode="4bit_nf4_qlora_r16",
                    seq_len=S, tile_tokens=args.tile_tokens, tile_size=4096, head_tile_size=1024,
                    checkpoint_stride=stride, offload_io_weights=True, nvme_dir=use_nvme,
                    max_layers=max_l, do_opt_step=do_opt,
                )
                receipt["qwen25_7b_4bit_qlora"].append(row)
                save()
        finally:
            del m7, b7
            gc.collect()
            torch.cuda.empty_cache()

    print("ALL DONE:", args.out, flush=True)


if __name__ == "__main__":
    main()
