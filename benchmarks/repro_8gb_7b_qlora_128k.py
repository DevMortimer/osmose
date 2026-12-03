"""Reproduce 4-bit NF4 QLoRA training of Qwen2.5-7B up to 131,072 tokens on an 8 GB GPU.

    pip install -e . transformers peft bitsandbytes accelerate
    huggingface-cli download Qwen/Qwen2.5-7B
    python benchmarks/repro_8gb_7b_qlora_128k.py --nvme-dir ./nvme_ring --out benchmarks/rtx3060ti_7b_qlora_128k.json

Each probe runs in its own subprocess so an OOM cannot poison later cells. Peak host RSS during training is capped by
a watchdog and the NVMe cold-tier ring file is unlinked automatically when each step finishes.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

MODEL_ID = "Qwen/Qwen2.5-7B"


def proc_mem_gib() -> tuple[float, float]:
    """Return (VmRSS GiB, RssAnon GiB) on Linux, or (0.0, 0.0) elsewhere."""
    rss = anon = 0.0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 2**20
                elif line.startswith("RssAnon:"):
                    anon = int(line.split()[1]) / 2**20
    except OSError:
        pass
    return rss, anon


def host_watchdog(limit_gib: float, peak: list[float], stop: threading.Event) -> None:
    while not stop.wait(0.25):
        r, a = proc_mem_gib()
        if r > peak[0]:
            peak[0] = r
        if a > peak[1]:
            peak[1] = a
        if r > limit_gib:
            print(json.dumps({"status": "HOST_OOM", "host_rss_gib": round(r, 3), "host_anon_gib": round(a, 3), "limit_gib": limit_gib}), flush=True)
            os._exit(3)


def load_qlora_model(model_id: str = MODEL_ID, lora_r: int = 16):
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
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.005)
    gc.collect()
    return base, model


def run_stock_probe(model_id: str, seq_len: int, lora_r: int, host_limit: float) -> dict:
    base, model = load_qlora_model(model_id, lora_r=lora_r)
    peak = list(proc_mem_gib())
    stop = threading.Event()
    threading.Thread(target=host_watchdog, args=(host_limit, peak, stop), daemon=True).start()
    try:
        weights_gib = torch.cuda.memory_allocated() / 2**30
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        torch.manual_seed(0)
        ids = torch.randint(10, 50000, (1, seq_len), device="cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            loss.backward()
            grad_norm = torch.norm(torch.stack([p.grad.float().norm() for p in model.parameters() if p.grad is not None])).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            r, a = proc_mem_gib()
            return {
                "seq_len": seq_len,
                "status": "OK",
                "loss": round(float(loss.item()), 5),
                "grad_norm": round(float(grad_norm), 5),
                "step_seconds": round(dt, 3),
                "tokens_per_sec": round(seq_len / dt, 2),
                "weights_vram_gib": round(weights_gib, 3),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "host_rss_gib": round(max(peak[0], r), 3),
                "host_anon_gib": round(max(peak[1], a), 3),
            }
        except torch.OutOfMemoryError as e:
            r, a = proc_mem_gib()
            return {
                "seq_len": seq_len,
                "status": "OOM",
                "weights_vram_gib": round(weights_gib, 3),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "host_rss_gib": round(max(peak[0], r), 3),
                "error": str(e)[:220],
            }
    finally:
        stop.set()


def _compare_qlora_parity(base, model, ids: torch.Tensor, labels: torch.Tensor, nvme_dir: Path, label: str, model_id: str) -> dict:
    import osmose

    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model.train()

    model.zero_grad(set_to_none=True)
    ref_loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    ref_loss.backward()
    ref = {n: p.grad.detach().double().cpu().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    model.zero_grad(set_to_none=True)
    base.gradient_checkpointing_disable()
    torch.cuda.empty_cache()

    engine = osmose.wrap_model(
        model,
        tile_size=1024,
        head_tile_size=512,
        q_heads_per_chunk=7,
        checkpoint_stride=2,
        nvme_dir=nvme_dir,
        offload_io_weights=True,
    )
    m = engine.step(ids, labels)
    got = {n: p.grad.detach().double().cpu().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    assert ref.keys() == got.keys() and len(ref) > 0
    a = torch.cat([ref[k].reshape(-1) for k in sorted(ref)])
    b = torch.cat([got[k].reshape(-1) for k in sorted(got)])
    cos = float((torch.dot(a, b) / (a.norm() * b.norm())).item())
    rel_l2 = float((torch.norm(a - b) / torch.norm(a)).item())
    o_keys = [k for k in sorted(ref) if ".o_proj." in k]
    oa = torch.cat([ref[k].reshape(-1) for k in o_keys])
    ob = torch.cat([got[k].reshape(-1) for k in o_keys])
    o_cos = float((torch.dot(oa, ob) / (oa.norm() * ob.norm())).item())
    return {
        "label": label,
        "model_id": model_id,
        "seq_len": int(ids.shape[1]),
        "status": "OK",
        "num_lora_grad_tensors": len(ref),
        "stock_loss": round(float(ref_loss.item()), 5),
        "osmose_loss": round(float(m.loss), 5),
        "loss_abs_diff": round(abs(float(ref_loss.item()) - float(m.loss)), 6),
        "global_cos_sim": round(cos, 6),
        "o_proj_cos_sim": round(o_cos, 6),
        "rel_l2": round(rel_l2, 6),
        "passed_gt_0_9995": bool(cos > 0.9995),
    }


def run_parity_probe(model_id: str, seq_len: int, lora_r: int, nvme_dir: Path, host_limit: float) -> dict:
    base, model = load_qlora_model(model_id, lora_r=lora_r)
    peak = list(proc_mem_gib())
    stop = threading.Event()
    threading.Thread(target=host_watchdog, args=(host_limit, peak, stop), daemon=True).start()
    try:
        torch.manual_seed(0)
        ids = torch.randint(10, 50000, (1, seq_len), device="cuda")
        labels = ids.clone()
        labels[:, :64] = -100
        try:
            res = _compare_qlora_parity(base, model, ids, labels, nvme_dir, "real_7b", model_id)
        except torch.OutOfMemoryError as e:
            return {"seq_len": seq_len, "status": "STOCK_OOM", "error": str(e)[:220]}
        r, _ = proc_mem_gib()
        res["host_rss_gib"] = round(max(peak[0], r), 3)
        return res
    finally:
        stop.set()


def run_parity_2k_1_5b(lora_r: int, nvme_dir: Path, host_limit: float) -> dict:
    """Real pretrained Qwen2.5-1.5B NF4 QLoRA parity against stock bitsandbytes + peft at 2,048 tokens."""
    base, model = load_qlora_model("Qwen/Qwen2.5-1.5B", lora_r=lora_r)
    peak = list(proc_mem_gib())
    stop = threading.Event()
    threading.Thread(target=host_watchdog, args=(host_limit, peak, stop), daemon=True).start()
    try:
        torch.manual_seed(0)
        ids = torch.randint(10, 50000, (1, 2048), device="cuda")
        labels = ids.clone()
        labels[:, :64] = -100
        res = _compare_qlora_parity(base, model, ids, labels, nvme_dir, "real_qwen25_1_5b_2048", "Qwen/Qwen2.5-1.5B")
        r, _ = proc_mem_gib()
        res["host_rss_gib"] = round(max(peak[0], r), 3)
        return res
    finally:
        stop.set()


def run_osmose_step(
    model_id: str,
    seq_len: int,
    lora_r: int,
    tile_size: int,
    head_tile_size: int,
    q_heads_per_chunk: int,
    checkpoint_stride: int,
    nvme_dir: Path,
    host_limit: float,
) -> dict:
    import osmose

    _, model = load_qlora_model(model_id, lora_r=lora_r)
    peak = list(proc_mem_gib())
    stop = threading.Event()
    threading.Thread(target=host_watchdog, args=(host_limit, peak, stop), daemon=True).start()
    try:
        params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        weights_gib = torch.cuda.memory_allocated() / 2**30
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

        cfg = dict(
            tile_size=tile_size,
            head_tile_size=head_tile_size,
            q_heads_per_chunk=q_heads_per_chunk,
            checkpoint_stride=checkpoint_stride,
            offload_io_weights=True,
        )
        engine = osmose.wrap_model(model, nvme_dir=nvme_dir, **cfg)
        torch.manual_seed(0)
        ids = torch.randint(10, 50000, (1, seq_len), device="cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        m = engine.step(ids)
        grad_norm = torch.norm(torch.stack([p.grad.float().norm() for p in model.parameters() if p.grad is not None])).item()
        t_opt0 = time.perf_counter()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        opt_s = time.perf_counter() - t_opt0
        peak_vram_gib = torch.cuda.max_memory_allocated() / 2**30
        ring_leftovers = list(nvme_dir.glob("osmose_ring_*"))
        total_step_s = m.step_seconds + opt_s
        r, a = proc_mem_gib()
        return {
            "seq_len": seq_len,
            "status": "OK",
            "config": {**cfg, "nvme_cold_tier": True, "lora_r": lora_r},
            "model_stats": {
                "params_full_model": 7_615_616_512,
                "params_trainable_lora": params_trainable,
                "weights_vram_gib": round(weights_gib, 3),
            },
            "steps": [
                {
                    "step": 1,
                    "loss": round(m.loss, 5),
                    "grad_norm": round(float(grad_norm), 5),
                    "step_seconds": round(total_step_s, 2),
                    "fwd_seconds": round(m.fwd_seconds, 2),
                    "bwd_seconds": round(m.bwd_seconds, 2),
                    "opt_seconds": round(opt_s, 3),
                    "tokens_per_sec": round(seq_len / total_step_s, 2),
                    "peak_vram_gib": round(peak_vram_gib, 3),
                    "pinned_host_gib": round(m.pinned_host_gib, 3),
                    "nvme_file_gib": round(m.nvme_file_gib, 3),
                    "nvme_write_ms": round(m.nvme_write_ms, 2),
                    "nvme_read_ms": round(m.nvme_read_ms, 2),
                    "host_rss_gib": round(max(peak[0], r), 3),
                    "host_anon_gib": round(max(peak[1], a), 3),
                    "d2h_ms": round(m.d2h_ms, 2),
                    "h2d_ms": round(m.h2d_ms, 2),
                    "stall_ms": round(m.stall_ms, 2),
                    "stall_pct_of_step": round(100.0 * m.stall_ms / (total_step_s * 1000.0), 4),
                    "overlap_efficiency": round(m.overlap_efficiency, 4),
                    "attn_backend": m.attn_backend,
                    "nvme_ring_cleaned_up": len(ring_leftovers) == 0,
                }
            ],
        }
    except torch.OutOfMemoryError as e:
        r, a = proc_mem_gib()
        return {
            "seq_len": seq_len,
            "status": "OOM",
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "host_rss_gib": round(max(peak[0], r), 3),
            "error": str(e)[:220],
        }
    finally:
        stop.set()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_sub(cmd: list[str]) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if lines:
        return json.loads(lines[-1])
    return {"status": "CRASH", "rc": p.returncode, "stderr": p.stderr[-800:], "stdout": p.stdout[-400:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lengths", type=int, nargs="+", default=[65536, 131072])
    ap.add_argument("--stock-lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--parity-len", type=int, default=1024)
    ap.add_argument("--tile-size", type=int, default=2048)
    ap.add_argument("--head-tile-size", type=int, default=512)
    ap.add_argument("--q-heads-per-chunk", type=int, default=7)
    ap.add_argument("--checkpoint-stride", type=int, default=1)
    ap.add_argument("--nvme-dir", type=Path, default=None)
    ap.add_argument("--host-limit-gib", type=float, default=11.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mode", choices=["all", "stock", "parity", "parity2k", "osmose"], default="all")
    ap.add_argument("--seq-len", type=int, default=None)
    args = ap.parse_args()

    tmp_ctx = tempfile.TemporaryDirectory(prefix="osmose_nvme_") if args.nvme_dir is None else None
    nvme_dir = args.nvme_dir if args.nvme_dir is not None else Path(tmp_ctx.name)
    nvme_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "stock":
            print(json.dumps(run_stock_probe(args.model, args.seq_len, args.lora_r, args.host_limit_gib)), flush=True)
            return
        if args.mode == "parity":
            print(json.dumps(run_parity_probe(args.model, args.seq_len or args.parity_len, args.lora_r, nvme_dir, args.host_limit_gib)), flush=True)
            return
        if args.mode == "parity2k":
            print(json.dumps(run_parity_2k_1_5b(args.lora_r, nvme_dir, args.host_limit_gib)), flush=True)
            return
        if args.mode == "osmose":
            print(json.dumps(run_osmose_step(
                args.model, args.seq_len, args.lora_r, args.tile_size, args.head_tile_size,
                args.q_heads_per_chunk, args.checkpoint_stride, nvme_dir, args.host_limit_gib,
            )), flush=True)
            return

        import bitsandbytes as bnb
        import peft
        import transformers

        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        props = torch.cuda.get_device_properties(0)
        receipt = {
            "schema": "osmose_rtx3060ti_7b_qlora_128k_v1",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hardware": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
                "bitsandbytes": bnb.__version__,
                "device_name": props.name,
                "total_vram_gib": round(props.total_memory / 2**30, 3),
                "nvidia_smi": smi,
            },
            "model_id": args.model,
            "quantization": "NF4 double-quant, bfloat16 compute, LoRA r=16 on all 7 linear projections",
            "qlora_parity": {},
            "stock_qlora_oom_probe": [],
            "engine_ladder": [],
        }

        here = str(Path(__file__).resolve())
        base_cmd = [sys.executable, here, "--model", args.model, "--lora-r", str(args.lora_r),
                    "--nvme-dir", str(nvme_dir), "--host-limit-gib", str(args.host_limit_gib)]

        def save() -> None:
            if args.out is not None:
                args.out.write_text(json.dumps(receipt, indent=1) + "\n")

        p2k = run_sub(base_cmd + ["--mode", "parity2k"])
        receipt["qlora_parity"]["qwen25_1_5b_2048"] = p2k
        print("PARITY 2K (Qwen2.5-1.5B NF4):", json.dumps(p2k), flush=True)
        save()

        p7b = run_sub(base_cmd + ["--mode", "parity", "--seq-len", str(args.parity_len)])
        receipt["qlora_parity"][f"qwen25_7b_full_{args.parity_len}"] = p7b
        print(f"PARITY {args.parity_len} (full 7B):", json.dumps(p7b), flush=True)
        save()

        for S in args.stock_lengths:
            res = run_sub(base_cmd + ["--mode", "stock", "--seq-len", str(S)])
            receipt["stock_qlora_oom_probe"].append(res)
            print(f"STOCK {S}:", json.dumps(res), flush=True)
            save()
            if res.get("status") != "OK":
                break

        for S in args.lengths:
            qh = args.q_heads_per_chunk
            res = run_sub(base_cmd + [
                "--mode", "osmose", "--seq-len", str(S),
                "--tile-size", str(args.tile_size), "--head-tile-size", str(args.head_tile_size),
                "--q-heads-per-chunk", str(qh), "--checkpoint-stride", str(args.checkpoint_stride),
            ])
            if res.get("status") == "OOM" and qh > 1:
                print(f"OSMOSE {S} (q_heads_per_chunk={qh}) OOM; retrying with q_heads_per_chunk=1", flush=True)
                res = run_sub(base_cmd + [
                    "--mode", "osmose", "--seq-len", str(S),
                    "--tile-size", str(args.tile_size), "--head-tile-size", str(args.head_tile_size),
                    "--q-heads-per-chunk", "1", "--checkpoint-stride", str(args.checkpoint_stride),
                ])
            receipt["engine_ladder"].append(res)
            print(f"OSMOSE {S}:", json.dumps(res), flush=True)
            save()
            if res.get("status") != "OK":
                break
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
