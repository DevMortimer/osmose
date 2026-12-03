"""One LoRA training step of Qwen2.5-1.5B on a 262,144-token sequence on an 8 GB GPU, printing GPU memory as it runs.

    pip install -e . transformers peft
    huggingface-cli download Qwen/Qwen2.5-1.5B
    python benchmarks/repro_8gb_262k.py

Needs about 7.3 GiB of GPU memory, 11 GiB of host RAM and half an hour on an RTX 3060 Ti.
"""

from __future__ import annotations

import argparse
import json
import threading
import time

import torch

import osmose

MODEL_ID = "Qwen/Qwen2.5-1.5B"


def load_lora_model(model_id: str = MODEL_ID):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    return base, get_peft_model(base, lora)


def osmose_config(seq_len: int) -> dict:
    """Settings that fit 8 GB: the measured ones from the benchmark receipts."""
    if seq_len >= 262144:
        return dict(tile_size=4096, head_tile_size=1024, q_heads_per_chunk=1, checkpoint_stride=4)
    if seq_len >= 65536:
        return dict(tile_size=4096, head_tile_size=1024, q_heads_per_chunk=2, checkpoint_stride=4)
    return dict(tile_size=2048, head_tile_size=1024, q_heads_per_chunk=2, checkpoint_stride=4)


def watch_vram(every_s: float, stop: threading.Event) -> None:
    t0 = time.perf_counter()
    while not stop.wait(every_s):
        print(f"  {time.perf_counter() - t0:7.1f} s  GPU memory in use {torch.cuda.memory_allocated() / 2**30:5.2f} GiB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=262144)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--every", type=float, default=30.0, help="seconds between memory lines")
    args = ap.parse_args()

    _, model = load_lora_model(args.model)
    torch.manual_seed(0)
    ids = torch.randint(10, 50000, (1, args.seq_len), device="cuda")
    engine = osmose.wrap_model(model, **osmose_config(args.seq_len))
    print(f"weights loaded: {torch.cuda.memory_allocated() / 2**30:.2f} GiB; one step at {args.seq_len:,} tokens", flush=True)

    stop = threading.Event()
    threading.Thread(target=watch_vram, args=(args.every, stop), daemon=True).start()
    try:
        m = engine.step(ids)
    finally:
        stop.set()
    grad_norm = torch.norm(torch.stack([p.grad.float().norm() for p in model.parameters() if p.grad is not None])).item()
    print(json.dumps({"seq_len": args.seq_len, "grad_norm": round(grad_norm, 5), **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.as_dict().items()}}))


if __name__ == "__main__":
    main()
