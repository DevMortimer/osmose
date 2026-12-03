"""Head-to-head on one 8 GB GPU: stock gradient checkpointing, PyTorch save_on_cpu offload, and osmose.

    python benchmarks/crossover_8gb.py --out benchmarks/crossover_8gb.json

Each (method, length) cell runs in its own process so one OOM cannot poison the next. A method that runs out of GPU or
host memory at one length is not tried at longer ones. Host memory is capped (default 12 GiB resident) by a watchdog.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

LENGTHS = [4096, 8192, 32768, 131072, 262144]
METHODS = ["stock_checkpointing", "save_on_cpu", "osmose"]


def rss_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def host_watchdog(limit_gib: float, peak: list) -> None:
    while True:
        r = rss_gib()
        peak[0] = max(peak[0], r)
        if r > limit_gib:
            print(json.dumps({"status": "HOST_OOM", "host_rss_gib": round(r, 2), "limit_gib": limit_gib}), flush=True)
            os._exit(3)
        time.sleep(0.2)


class TimedSaveOnCpu:
    """torch.autograd.graph.save_on_cpu(pin_memory=True), same pack and unpack, with CUDA events around each copy.

    Both copies are issued on the compute stream, so their summed duration is time the GPU spent not computing.
    """

    def __init__(self):
        import torch

        self.events = []

        def pack(t):
            packed = torch.empty(t.size(), dtype=t.dtype, layout=t.layout, pin_memory=not t.is_sparse)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            packed.copy_(t, non_blocking=True)
            b.record()
            self.events.append((a, b))
            return t.device, packed

        def unpack(p):
            device, t = p
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            out = t.to(device, non_blocking=True)
            b.record()
            self.events.append((a, b))
            return out

        self.hooks = torch.autograd.graph.saved_tensors_hooks(pack, unpack)

    def copy_ms(self) -> float:
        return sum(a.elapsed_time(b) for a, b in self.events)


def run_one(method: str, seq_len: int, host_limit: float) -> dict:
    import torch

    from repro_8gb_262k import load_lora_model, osmose_config

    import osmose

    peak = [0.0]
    threading.Thread(target=host_watchdog, args=(host_limit, peak), daemon=True).start()
    base, model = load_lora_model()
    torch.manual_seed(seq_len)
    ids = torch.randint(10, 50000, (1, seq_len), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    row = {"method": method, "seq_len": seq_len, "warmup_steps": int(seq_len <= 32768)}
    try:
        if method == "osmose":
            cfg = osmose_config(seq_len)
            engine = osmose.wrap_model(model, **cfg)
            for _ in range(row["warmup_steps"]):
                engine.step(ids)
                model.zero_grad(set_to_none=True)
            m = engine.step(ids)
            row.update(config=cfg, loss=m.loss, step_seconds=m.step_seconds, stall_ms=m.stall_ms,
                       transfer_ms=m.d2h_ms + m.h2d_ms, overlap_efficiency=m.overlap_efficiency, pinned_host_gib=m.pinned_host_gib)
        else:
            model.train()
            if method == "stock_checkpointing":
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                base.enable_input_require_grads()
            for i in range(row["warmup_steps"] + 1):
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                timed = TimedSaveOnCpu() if method == "save_on_cpu" else None
                if timed:
                    with timed.hooks:
                        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
                else:
                    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
                loss.backward()
                torch.cuda.synchronize()
                seconds = time.perf_counter() - t0
            row.update(loss=float(loss.item()), step_seconds=seconds, stall_ms=timed.copy_ms() if timed else 0.0)
        row["status"] = "OK"
        row["tokens_per_sec"] = seq_len / row["step_seconds"]
        row["stall_pct_of_step"] = 100.0 * row["stall_ms"] / (row["step_seconds"] * 1000.0)
    except torch.OutOfMemoryError as e:
        row.update(status="OOM", error=str(e).split(". ")[0])
    row["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
    row["host_rss_peak_gib"] = max(peak[0], rss_gib())
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--host-limit-gib", type=float, default=12.0)
    ap.add_argument("--one", nargs=2, metavar=("METHOD", "SEQ_LEN"))
    args = ap.parse_args()

    if args.one:
        print(json.dumps(run_one(args.one[0], int(args.one[1]), args.host_limit_gib)), flush=True)
        return

    import torch

    receipt = {"schema": "osmose_crossover_8gb_v1", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "model_id": "Qwen/Qwen2.5-1.5B", "lora": "r16 on all linear layers, bf16", "rows": []}
    here = Path(__file__).resolve().parent
    failed: dict[str, int] = {}
    for S in args.lengths:
        for method in args.methods:
            if method in failed:
                receipt["rows"].append({"method": method, "seq_len": S, "status": f"not run: out of memory at {failed[method]}"})
                continue
            p = subprocess.run([sys.executable, str(here / "crossover_8gb.py"), "--one", method, str(S), "--host-limit-gib", str(args.host_limit_gib)],
                               capture_output=True, text=True, cwd=here)
            lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
            row = json.loads(lines[-1]) if lines else {"status": "CRASH", "stderr": p.stderr[-400:]}
            row.setdefault("method", method)
            row.setdefault("seq_len", S)
            if row["status"] != "OK":
                failed[method] = S
            receipt["rows"].append(row)
            print(json.dumps(row), flush=True)
            if args.out:
                args.out.write_text(json.dumps(receipt, indent=1) + "\n")


if __name__ == "__main__":
    main()
