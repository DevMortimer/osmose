"""Sequence-tiled Osmose v2: O(1)-VRAM single-GPU ring-over-time forward and deterministic KV-outer backward."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import shutil
import time
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .streamer import (
    LayerAdapter,
    ModelAdapter,
    StreamTelemetry,
    adapt_hf_model,
    apply_rope_bshd,
    dequantize_4bit_weight,
    detect_flash_backend,
    rope_cos_sin_tile,
)

_NVME_IO_CHUNK = 64 * 1024 * 1024
_NATIVE_GQA_CACHE: dict[int, bool] = {}


@dataclass
class BudgetReport:
    seq_len: int
    tile_tokens: int
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    checkpoint_stride: int
    dtype: str
    boundary_slots: int
    boundary_slot_bytes: int
    boundary_total_bytes: int
    working_host_bytes: int
    pinned_staging_bytes: int
    host_ram_required_bytes: int
    disk_required_bytes: int
    gpu_activation_bytes_est: int
    host_ram_available_bytes: int | None
    disk_available_bytes: int | None
    spill_working_to_nvme: bool
    ok: bool
    reason: str
    revolve_slots: int | None = None
    revolve_forward_evals: int | None = None
    revolve_max_forwards_per_layer: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _available_host_ram_bytes() -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return int(pages) * int(page_sz)
    except (AttributeError, ValueError, OSError):
        pass
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        if total > 0:
            return int(total * 0.75)
    except (AttributeError, ValueError, OSError):
        pass
    return None


def _available_disk_bytes(path: str | Path) -> int:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return int(shutil.disk_usage(p).free)


def _infer_model_dtype(model: nn.Module, adapter: ModelAdapter) -> torch.dtype:
    p = next(adapter.embed_tokens.parameters(), None)
    if p is not None and p.is_floating_point():
        return p.dtype
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    return torch.bfloat16


_CUR, _OUT = -1, -2  # symbolic work slots, resolved to real slot ids once the checkpoint count is known


@dataclass(frozen=True)
class _RevolvePlan:
    """Layer-granular binomial checkpointing schedule: ("fwd", layer, in, out) | ("head",) | ("bwd", layer, in)."""

    actions: tuple[tuple, ...]
    checkpoint_slots: int
    max_forwards_per_layer: int

    @property
    def cur_slot(self) -> int:
        return self.checkpoint_slots

    @property
    def dh_slot(self) -> int:
        return self.checkpoint_slots + 1

    @property
    def total_slots(self) -> int:
        return self.checkpoint_slots + 2

    @property
    def forward_evals(self) -> int:
        return sum(1 for a in self.actions if a[0] == "fwd")


@functools.lru_cache(maxsize=None)
def _revolve_cost(length: int, free: int) -> tuple[int, int]:
    """Griewank-Walther recursion: (min layer forwards, best split) to reverse `length` layers with `free` spare slots.

    The chain start is already held; advancing `m` layers then reversing the tail with one slot fewer (none when the
    tail is a single layer, which is consumed straight from the working slot) and the head with all slots.
    """
    if length == 1:
        return 0, 0
    best = (math.inf, 0)
    for m in range(1, length):
        tail = length - m
        if tail >= 2 and free < 1:
            continue
        cost = m + _revolve_cost(tail, free - 1 if tail >= 2 else free)[0] + _revolve_cost(m, free)[0]
        if cost < best[0]:
            best = (cost, m)
    return best  # type: ignore[return-value]


@functools.lru_cache(maxsize=None)
def _revolve_plan(num_layers: int, slots: int) -> _RevolvePlan:
    """Optimal binomial (Griewank-Walther, ACM TOMS 799) schedule over layer boundaries with at most `slots` saved states.

    Slot 0 holds the embedding output and counts as one saved state; C(slots + r, r) layers fit with every layer
    forwarded at most r times (28 layers, 6 slots: r = 2). The final layer is forwarded once out of place so its input
    stays resident for its backward after the LM head has overwritten the output with dh.
    """
    if num_layers < 1 or slots < 1:
        raise ValueError(f"num_layers ({num_layers}) and revolve_slots ({slots}) must be at least 1")
    actions: list[tuple] = []
    free = list(range(slots - 1, 0, -1))
    peak = 1

    def build(lo: int, hi: int, start: int) -> None:
        nonlocal peak
        if hi - lo == 1:
            if lo == num_layers - 1:
                actions.append(("fwd", lo, start, _OUT))
                actions.append(("head",))
            actions.append(("bwd", lo, start))
            return
        m = _revolve_cost(hi - lo, len(free))[1]
        target = _CUR if hi - lo - m == 1 else free.pop()
        peak = max(peak, slots - len(free))
        src = start
        for k in range(m):
            actions.append(("fwd", lo + k, src, target))
            src = target
        build(lo + m, hi, target)
        if target != _CUR:
            free.append(target)
        build(lo, lo + m, start)

    build(0, num_layers, 0)
    real = {_CUR: peak, _OUT: peak + 1}
    resolved = tuple((a[0], *(real.get(x, x) for x in a[1:])) for a in actions)
    counts = [0] * num_layers
    for a in resolved:
        if a[0] == "fwd":
            counts[a[1]] += 1
    return _RevolvePlan(resolved, peak, max(counts))


def preflight_budget(
    model: nn.Module,
    seq_len: int,
    tile_tokens: int,
    nvme_dir: str | Path | None = None,
    *,
    batch_size: int = 1,
    dtype: torch.dtype | None = None,
    head_tile_size: int = 1024,
    checkpoint_stride: int = 1,
    revolve_slots: int | None = None,
    spill_working_to_nvme: bool | str = "auto",
    ram_headroom_gib: float = 1.0,
    min_free_disk_gib: float = 4.0,
    disk_headroom_gib: float | None = None,
    max_layers: int | None = None,
    check_available: bool = True,
) -> BudgetReport:
    """Compute exact host RAM, NVMe disk, and flat GPU activation bytes before allocating.

    `revolve_slots` replaces `checkpoint_stride`: that many saved boundaries plus a working and a gradient slot.
    NVMe must keep `min_free_disk_gib` free after the ring file is allocated; `disk_headroom_gib` is the older name
    for it and wins when given.
    """
    if disk_headroom_gib is not None:
        min_free_disk_gib = disk_headroom_gib
    if seq_len <= 0 or tile_tokens <= 0:
        raise ValueError(f"seq_len ({seq_len}) and tile_tokens ({tile_tokens}) must be positive")
    adapter = adapt_hf_model(model)
    dt = dtype or _infer_model_dtype(model, adapter)
    elem = torch.empty((), dtype=dt).element_size()
    acc_elem = 8 if dt == torch.float64 else 4

    num_layers = len(adapter.layers) if max_layers is None else min(len(adapter.layers), max(1, max_layers))
    la0 = adapter.layers[0]
    H = adapter.hidden_size
    Hq, Hkv, D = la0.num_heads, la0.num_kv_heads, la0.head_dim
    W = min(tile_tokens, seq_len)

    stride = max(1, checkpoint_stride)
    revolve = _revolve_plan(num_layers, revolve_slots) if revolve_slots is not None else None
    if revolve is not None:
        stride = 1
        boundary_slots = revolve.total_slots
    else:
        num_blocks = math.ceil(num_layers / stride)
        num_scratch = max(0, stride - 2)
        # Boundaries: checkpoints + scratch + active slot(s) (stride=1 reuses final output slot in-place for dh)
        extra_slots = 1 if stride == 1 else 2
        boundary_slots = num_blocks + num_scratch + extra_slots
    boundary_slot_bytes = batch_size * seq_len * H * elem
    boundary_total_bytes = boundary_slots * boundary_slot_bytes
    ring_slot_stride = -(-boundary_slot_bytes // 4096) * 4096

    # Per-layer working buffers: K, V, dK, dV (bf16), Q, O, dO (bf16), LSE (fp32), dQ (fp32)
    kv_bytes = 4 * batch_size * seq_len * Hkv * D * elem
    qodo_bytes = 3 * batch_size * seq_len * Hq * D * elem
    lse_bytes = batch_size * seq_len * Hq * acc_elem
    dq_bytes = batch_size * seq_len * Hq * D * acc_elem
    working_total = kv_bytes + qodo_bytes + lse_bytes + dq_bytes

    # 2-slot pinned staging ring: (Q, O, LSE, dO) H2D + (dQ) D2H + (K, V) H2D
    pinned_staging = 2 * (
        3 * batch_size * W * Hq * D * elem
        + batch_size * W * Hq * acc_elem
        + batch_size * W * Hq * D * elem
        + 2 * batch_size * W * Hkv * D * elem
    )

    # Flat O(W) GPU activation estimate: Q, K, V, O_fp32, block_out, dO, dK_fp32, dV_fp32, logits chunk
    gpu_attn = (
        batch_size * W * (3 * Hq * D * elem + Hq * D * acc_elem + 2 * Hkv * D * (elem + acc_elem))
    )
    gpu_logits = batch_size * min(head_tile_size, seq_len) * adapter.vocab_size * 4
    gpu_act_est = max(gpu_attn, gpu_logits)

    ram_avail = _available_host_ram_bytes() if check_available else None
    disk_avail = _available_disk_bytes(nvme_dir) if (check_available and nvme_dir is not None) else None

    use_nvme = nvme_dir is not None
    ram_margin = int(ram_headroom_gib * (1 << 30))
    disk_margin = int(min_free_disk_gib * (1 << 30))

    if spill_working_to_nvme == "auto":
        spill_work = False
        if use_nvme and ram_avail is not None:
            if working_total + pinned_staging + ram_margin > ram_avail:
                spill_work = True
    else:
        spill_work = bool(spill_working_to_nvme) and use_nvme

    if use_nvme:
        working_ram = (kv_bytes + lse_bytes + dq_bytes) if spill_work else working_total
        host_ram_req = working_ram + pinned_staging
        disk_req = boundary_slots * ring_slot_stride + (qodo_bytes if spill_work else 0)
    else:
        host_ram_req = boundary_total_bytes + working_total + pinned_staging
        disk_req = 0

    ok = True
    reasons: list[str] = []
    if check_available and ram_avail is not None and (host_ram_req + ram_margin > ram_avail):
        ok = False
        reasons.append(
            f"host RAM insufficient: need {host_ram_req / 2**30:.2f} GiB + {ram_headroom_gib:.2f} GiB margin, "
            f"available {ram_avail / 2**30:.2f} GiB (pass nvme_dir or increase checkpoint_stride)"
        )
    if check_available and use_nvme and disk_avail is not None and (disk_req + disk_margin > disk_avail):
        ok = False
        reasons.append(
            f"NVMe disk insufficient at {nvme_dir}: need {disk_req / 2**30:.2f} GiB + {min_free_disk_gib:.2f} GiB margin, "
            f"available {disk_avail / 2**30:.2f} GiB"
        )

    return BudgetReport(
        seq_len=seq_len,
        tile_tokens=W,
        num_layers=num_layers,
        hidden_size=H,
        num_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        checkpoint_stride=stride,
        dtype=str(dt).replace("torch.", ""),
        boundary_slots=boundary_slots,
        boundary_slot_bytes=boundary_slot_bytes,
        boundary_total_bytes=boundary_total_bytes,
        working_host_bytes=working_total,
        pinned_staging_bytes=pinned_staging,
        host_ram_required_bytes=host_ram_req,
        disk_required_bytes=disk_req,
        gpu_activation_bytes_est=gpu_act_est,
        host_ram_available_bytes=ram_avail,
        disk_available_bytes=disk_avail,
        spill_working_to_nvme=spill_work,
        ok=ok,
        reason="; ".join(reasons) if reasons else "ok",
        revolve_slots=revolve.checkpoint_slots if revolve is not None else None,
        revolve_forward_evals=revolve.forward_evals if revolve is not None else None,
        revolve_max_forwards_per_layer=revolve.max_forwards_per_layer if revolve is not None else None,
    )


def _supports_native_flash_gqa(device: torch.device, dtype: torch.dtype) -> bool:
    idx = device.index or 0
    if idx in _NATIVE_GQA_CACHE:
        return _NATIVE_GQA_CACHE[idx]
    try:
        q = torch.empty((1, 4, 16, 64), device=device, dtype=dtype)
        k = torch.empty((1, 2, 16, 64), device=device, dtype=dtype)
        v = torch.empty((1, 2, 16, 64), device=device, dtype=dtype)
        out, lse, cq, ck, mq, mk, rng, unused, _ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, True, False, scale=0.125
        )
        torch.ops.aten._scaled_dot_product_flash_attention_backward(
            out, q, k, v, out, lse, cq, ck, mq, mk, 0.0, True, rng, unused, scale=0.125
        )
        _NATIVE_GQA_CACHE[idx] = True
    except Exception:
        _NATIVE_GQA_CACHE[idx] = False
    return _NATIVE_GQA_CACHE[idx]


def _block_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    is_causal: bool,
    q_start: int,
    k_start: int,
    sliding_window: int | None,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Exact single-block attention returning (block_out, block_lse, meta) for [B, H, T, D] inputs."""
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and sliding_window is None:
        Hq, Hkv = q.shape[1], k.shape[1]
        use_raw = (Hq == Hkv) or _supports_native_flash_gqa(q.device, q.dtype)
        kk = k if use_raw else k.repeat_interleave(Hq // Hkv, dim=1).contiguous()
        vv = v if use_raw else v.repeat_interleave(Hq // Hkv, dim=1).contiguous()
        bo, blse, cq, ck, mq, mk, rng, unused, _ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, kk, vv, 0.0, is_causal, False, scale=scale
        )
        return bo, blse, (cq, ck, rng, unused, use_raw)

    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    Hq, Hkv = q.shape[1], k.shape[1]
    qf, kf, vf = q.to(acc_dt), k.to(acc_dt), v.to(acc_dt)
    if Hkv != Hq:
        kf = kf.repeat_interleave(Hq // Hkv, dim=1)
        vf = vf.repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    Tq, Tk = q.shape[2], k.shape[2]
    if is_causal or sliding_window is not None:
        qi = torch.arange(q_start, q_start + Tq, device=q.device)[:, None]
        kj = torch.arange(k_start, k_start + Tk, device=q.device)[None, :]
        diff = qi - kj
        mask = diff >= 0
        if sliding_window is not None:
            mask = mask & (diff < sliding_window)
        scores = scores.masked_fill(~mask, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    if sliding_window is not None:
        probs = torch.nan_to_num(probs, 0.0)
    out = torch.matmul(probs, vf)
    return out.to(q.dtype), lse, None


def _block_attn_bwd(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float,
    is_causal: bool,
    q_start: int,
    k_start: int,
    sliding_window: int | None,
    meta: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact single-block attention backward using global (out, lse), returning (dQ_b, dK_b, dV_b)."""
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and sliding_window is None and meta is not None:
        cq, ck, rng, unused, use_raw = meta
        B, Hq, Tq, D = q.shape
        Hkv, Tk = k.shape[1], k.shape[2]
        kk = k if use_raw else k.repeat_interleave(Hq // Hkv, dim=1).contiguous()
        vv = v if use_raw else v.repeat_interleave(Hq // Hkv, dim=1).contiguous()
        dq_b, dk_b, dv_b = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            do, q, kk, vv, out, lse, cq, ck, Tq, Tk, 0.0, is_causal, rng, unused, scale=scale
        )
        if not use_raw and Hq != Hkv:
            g = Hq // Hkv
            dk_b = dk_b.float().view(B, Hkv, g, Tk, D).sum(dim=2)
            dv_b = dv_b.float().view(B, Hkv, g, Tk, D).sum(dim=2)
        return dq_b, dk_b, dv_b

    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    B, Hq, Tq, D = q.shape
    Hkv, Tk = k.shape[1], k.shape[2]
    qf, kf, vf = q.to(acc_dt), k.to(acc_dt), v.to(acc_dt)
    of, dof, lsef = out.to(acc_dt), do.to(acc_dt), lse.to(acc_dt)
    if Hkv != Hq:
        kf = kf.repeat_interleave(Hq // Hkv, dim=1)
        vf = vf.repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if is_causal or sliding_window is not None:
        qi = torch.arange(q_start, q_start + Tq, device=q.device)[:, None]
        kj = torch.arange(k_start, k_start + Tk, device=q.device)[None, :]
        diff = qi - kj
        mask = diff >= 0
        if sliding_window is not None:
            mask = mask & (diff < sliding_window)
        scores = scores.masked_fill(~mask, float("-inf"))
    p = torch.exp(scores - lsef.unsqueeze(-1))
    if sliding_window is not None:
        p = torch.nan_to_num(p, 0.0)
    dv_f = torch.matmul(p.transpose(-2, -1), dof)
    dp = torch.matmul(dof, vf.transpose(-2, -1))
    delta = (dof * of).sum(dim=-1, keepdim=True)
    ds = p * (dp - delta) * scale
    dq_f = torch.matmul(ds, kf)
    dk_f = torch.matmul(ds.transpose(-2, -1), qf)
    if Hkv != Hq:
        g = Hq // Hkv
        dk_f = dk_f.view(B, Hkv, g, Tk, D).sum(dim=2)
        dv_f = dv_f.view(B, Hkv, g, Tk, D).sum(dim=2)
    return dq_f, dk_f, dv_f


def _pwrite_all(fd: int, offset: int, mv: memoryview) -> None:
    pos, total = 0, len(mv)
    while pos < total:
        end = min(pos + _NVME_IO_CHUNK, total)
        n = os.pwrite(fd, mv[pos:end], offset + pos)
        if n <= 0:
            raise OSError("short pwrite to NVMe store")
        pos += n


def _pread_all(fd: int, offset: int, mv: memoryview) -> None:
    pos, total = 0, len(mv)
    while pos < total:
        end = min(pos + _NVME_IO_CHUNK, total)
        chunk = os.pread(fd, end - pos, offset + pos)
        if not chunk:
            raise OSError("unexpected EOF reading NVMe store")
        mv[pos : pos + len(chunk)] = chunk
        pos += len(chunk)


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise") and length > 0:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _row_digests(tile: torch.Tensor) -> np.ndarray:
    """One 64-bit digest per token row of a [B, T, H] tile: CRC-32 in the high half, Adler-32 in the low half."""
    rows = tile.transpose(0, 1).reshape(tile.shape[1], -1).contiguous().view(torch.uint8).numpy()
    out = np.empty(rows.shape[0], dtype=np.uint64)
    for r in range(rows.shape[0]):
        row = rows[r]
        out[r] = (zlib.crc32(row) << 32) | zlib.adler32(row)
    return out


class _SeqStore:
    """Stores full-sequence [B, S, H] boundary slots in pageable host RAM or an NVMe ring file, accessed tile-by-tile.

    Every write records a per-row digest and every read verifies it, so a flipped bit on disk or a slot read after
    being reused fails loudly instead of feeding a wrong activation into the backward.
    """

    def __init__(
        self,
        num_slots: int,
        batch_size: int,
        seq_len: int,
        hidden_size: int,
        dtype: torch.dtype,
        nvme_dir: str | Path | None,
        telemetry: StreamTelemetry,
    ) -> None:
        self.num_slots = num_slots
        self.B = batch_size
        self.S = seq_len
        self.H = hidden_size
        self.dtype = dtype
        self.elem = torch.empty((), dtype=dtype).element_size()
        self.row_bytes = batch_size * hidden_size * self.elem
        self.slot_bytes = seq_len * self.row_bytes
        self.slot_stride = -(-self.slot_bytes // 4096) * 4096
        self.telemetry = telemetry
        self._use_nvme = nvme_dir is not None
        self._fd: int | None = None
        self._path: Path | None = None
        self._ram: list[torch.Tensor] = []
        self._digests = np.zeros((num_slots, seq_len), dtype=np.uint64)

        if self._use_nvme:
            ring_dir = Path(nvme_dir)
            ring_dir.mkdir(parents=True, exist_ok=True)
            self._path = ring_dir / f"osmose_v2_ring_{os.getpid()}_{id(self)}.bin"
            self._fd = os.open(self._path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            total = self.slot_stride * num_slots
            if total > 0:
                if hasattr(os, "posix_fallocate"):
                    try:
                        os.posix_fallocate(self._fd, 0, total)
                    except OSError:
                        os.ftruncate(self._fd, total)
                else:
                    os.ftruncate(self._fd, total)
            telemetry.nvme_file_bytes += total
        else:
            self._ram = [torch.empty((batch_size, seq_len, hidden_size), dtype=dtype) for _ in range(num_slots)]

    def read_tile(self, slot: int, start: int, end: int) -> torch.Tensor:
        if not self._use_nvme:
            out = self._ram[slot][:, start:end, :]
        else:
            assert self._fd is not None
            t0 = time.perf_counter()
            out = torch.empty((self.B, end - start, self.H), dtype=self.dtype)
            mv = memoryview(out.reshape(-1).view(torch.uint8).numpy())
            off = slot * self.slot_stride + start * self.row_bytes
            _pread_all(self._fd, off, mv)
            _fadvise_dontneed(self._fd, off, len(mv))
            self.telemetry.nvme_reads += 1
            self.telemetry.nvme_read_ms += (time.perf_counter() - t0) * 1000.0
        bad = np.flatnonzero(_row_digests(out) != self._digests[slot, start:end])
        if bad.size:
            raise RuntimeError(
                f"boundary slot {slot} failed its integrity digest at token {start + int(bad[0])} "
                f"({bad.size} of {end - start} rows): corrupted, never written, or reused too early"
            )
        return out

    def write_tile(self, slot: int, start: int, end: int, tile_cpu: torch.Tensor) -> None:
        if not self._use_nvme:
            dst = self._ram[slot][:, start:end, :]
            dst.copy_(tile_cpu)
            self._digests[slot, start:end] = _row_digests(dst)
            return
        assert self._fd is not None
        t0 = time.perf_counter()
        src = tile_cpu.contiguous()
        self._digests[slot, start:end] = _row_digests(src)
        mv = memoryview(src.reshape(-1).view(torch.uint8).numpy())
        off = slot * self.slot_stride + start * self.row_bytes
        _pwrite_all(self._fd, off, mv)
        _fadvise_dontneed(self._fd, off, len(mv))
        self.telemetry.nvme_writes += 1
        self.telemetry.nvme_write_ms += (time.perf_counter() - t0) * 1000.0

    def release(self) -> None:
        self._ram.clear()
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._path is not None:
            try:
                self._path.unlink(missing_ok=True)
            except OSError:
                pass
            self._path = None


class _TileStore:
    """Per-layer list of contiguous [B, H, T_i, D] tiles in host RAM or an unlinked NVMe spill file."""

    def __init__(
        self,
        tile_bounds: list[tuple[int, int]],
        batch_size: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        nvme_dir: str | Path | None,
        telemetry: StreamTelemetry,
        *,
        zero_init: bool = False,
    ) -> None:
        self.bounds = tile_bounds
        self.B = batch_size
        self.H = num_heads
        self.D = head_dim
        self.dtype = dtype
        self.elem = torch.empty((), dtype=dtype).element_size()
        self.telemetry = telemetry
        self._use_nvme = nvme_dir is not None
        self._fd: int | None = None
        self._path: Path | None = None
        self._offsets: list[int] = []
        self._ram: list[torch.Tensor] = []

        if self._use_nvme:
            ring_dir = Path(nvme_dir)
            ring_dir.mkdir(parents=True, exist_ok=True)
            self._path = ring_dir / f"osmose_v2_work_{os.getpid()}_{id(self)}.bin"
            self._fd = os.open(self._path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            off = 0
            for s, e in tile_bounds:
                self._offsets.append(off)
                nb = batch_size * num_heads * (e - s) * head_dim * self.elem
                off += -(-nb // 4096) * 4096
            if off > 0:
                if hasattr(os, "posix_fallocate"):
                    try:
                        os.posix_fallocate(self._fd, 0, off)
                    except OSError:
                        os.ftruncate(self._fd, off)
                else:
                    os.ftruncate(self._fd, off)
            self._file_bytes = off
            telemetry.nvme_file_bytes = max(telemetry.nvme_file_bytes, off)
        else:
            self._file_bytes = 0
            alloc = torch.zeros if zero_init else torch.empty
            self._ram = [alloc((batch_size, num_heads, e - s, head_dim), dtype=dtype) for s, e in tile_bounds]

    def read_tile(self, idx: int) -> torch.Tensor:
        if not self._use_nvme:
            return self._ram[idx]
        assert self._fd is not None
        s, e = self.bounds[idx]
        t0 = time.perf_counter()
        out = torch.empty((self.B, self.H, e - s, self.D), dtype=self.dtype)
        mv = memoryview(out.reshape(-1).view(torch.uint8).numpy())
        _pread_all(self._fd, self._offsets[idx], mv)
        _fadvise_dontneed(self._fd, self._offsets[idx], len(mv))
        self.telemetry.nvme_reads += 1
        self.telemetry.nvme_read_ms += (time.perf_counter() - t0) * 1000.0
        return out

    def write_tile(self, idx: int, tile_cpu: torch.Tensor) -> None:
        if not self._use_nvme:
            self._ram[idx].copy_(tile_cpu)
            return
        assert self._fd is not None
        t0 = time.perf_counter()
        src = tile_cpu.contiguous()
        mv = memoryview(src.reshape(-1).view(torch.uint8).numpy())
        _pwrite_all(self._fd, self._offsets[idx], mv)
        _fadvise_dontneed(self._fd, self._offsets[idx], len(mv))
        self.telemetry.nvme_writes += 1
        self.telemetry.nvme_write_ms += (time.perf_counter() - t0) * 1000.0

    def add_tile(self, idx: int, delta_cpu: torch.Tensor) -> None:
        assert not self._use_nvme, "dQ accumulator stays in host RAM"
        self._ram[idx].add_(delta_cpu)

    def release(self) -> None:
        self._ram.clear()
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._path is not None:
            try:
                self._path.unlink(missing_ok=True)
            except OSError:
                pass
            self._path = None


class _DoubleBufH2D:
    """2-slot pinned host + GPU double buffer on a side CUDA stream with O(1) retired GPU-clock telemetry."""

    def __init__(
        self,
        specs: list[tuple[tuple[int, ...], torch.dtype]],
        device: torch.device,
        copy_stream: Any,
        telemetry: StreamTelemetry,
    ) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.copy_stream = copy_stream
        self.telemetry = telemetry
        self.n_tensors = len(specs)
        self._cpu_slots: list[list[torch.Tensor] | None] = [None, None]
        self._pin: list[list[torch.Tensor]] = []
        self._gpu: list[list[torch.Tensor]] = []
        self._h2d_start: list[Any] = [None, None]
        self._h2d_done: list[Any] = [None, None]
        self._comp_done: list[Any] = [None, None]
        self._need_ev: list[Any] = [None, None]
        self._lens: list[int] = [0, 0]

        if self.is_cuda:
            pinned_bytes = 0
            for _ in range(2):
                p_list, g_list = [], []
                for shape, dt in specs:
                    p_t = torch.empty(shape, dtype=dt, pin_memory=True)
                    g_t = torch.empty(shape, dtype=dt, device=device)
                    pinned_bytes += p_t.numel() * p_t.element_size()
                    p_list.append(p_t)
                    g_list.append(g_t)
                self._pin.append(p_list)
                self._gpu.append(g_list)
            telemetry.pinned_host_bytes = max(telemetry.pinned_host_bytes, pinned_bytes)

    def _retire(self, slot: int) -> None:
        if not self.is_cuda or self._h2d_done[slot] is None:
            return
        self._h2d_done[slot].synchronize()
        self.telemetry.h2d_ms += self._h2d_start[slot].elapsed_time(self._h2d_done[slot])
        if self._need_ev[slot] is not None:
            # If need_ev has not completed while h2d_done already finished, the copy beat compute (0 stall).
            if self._need_ev[slot].query():
                self.telemetry.stall_ms += max(0.0, self._need_ev[slot].elapsed_time(self._h2d_done[slot]))
            self._need_ev[slot] = None
        self._h2d_start[slot] = None
        self._h2d_done[slot] = None

    def prefetch(self, slot: int, host_tensors: list[torch.Tensor], seq_len_dim: int = 2) -> None:
        self.telemetry.h2d_transfers += 1
        if not self.is_cuda:
            self._cpu_slots[slot] = host_tensors
            return
        self._retire(slot)
        T = host_tensors[0].shape[seq_len_dim]
        self._lens[slot] = T
        for k, ht in enumerate(host_tensors):
            if ht.ndim == 4:
                self._pin[slot][k][:, :, :T, :].copy_(ht)
            else:
                self._pin[slot][k][:, :, :T].copy_(ht)
        start = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.copy_stream):
            if self._comp_done[slot] is not None:
                self.copy_stream.wait_event(self._comp_done[slot])
            start.record(self.copy_stream)
            for k, ht in enumerate(host_tensors):
                if ht.ndim == 4:
                    self._gpu[slot][k][:, :, :T, :].copy_(self._pin[slot][k][:, :, :T, :], non_blocking=True)
                else:
                    self._gpu[slot][k][:, :, :T].copy_(self._pin[slot][k][:, :, :T], non_blocking=True)
            done.record(self.copy_stream)
        self._h2d_start[slot] = start
        self._h2d_done[slot] = done

    def consume(self, slot: int) -> list[torch.Tensor]:
        if not self.is_cuda:
            out = self._cpu_slots[slot]
            assert out is not None
            return out
        need = torch.cuda.Event(enable_timing=True)
        need.record(torch.cuda.current_stream(self.device))
        torch.cuda.current_stream(self.device).wait_event(self._h2d_done[slot])
        self._need_ev[slot] = need
        T = self._lens[slot]
        return [
            (g[:, :, :T, :] if g.ndim == 4 else g[:, :, :T])
            for g in self._gpu[slot]
        ]

    def release_compute(self, slot: int) -> None:
        if not self.is_cuda:
            return
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.device))
        self._comp_done[slot] = ev

    def flush(self) -> None:
        if not self.is_cuda:
            return
        for slot in (0, 1):
            if self._comp_done[slot] is not None:
                self._comp_done[slot].synchronize()
                self._comp_done[slot] = None
            self._retire(slot)


class _AsyncDqAccum:
    """2-slot pinned D2H ring + 1-worker thread accumulating partial dQ into fp32 host RAM in fixed j order."""

    def __init__(
        self,
        dq_store: _TileStore,
        shape: tuple[int, int, int, int],
        dtype: torch.dtype,
        device: torch.device,
        copy_stream: Any,
        telemetry: StreamTelemetry,
    ) -> None:
        self.dq_store = dq_store
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.copy_stream = copy_stream
        self.telemetry = telemetry
        self._pin: list[torch.Tensor] = []
        self._futs: list[Future | None] = [None, None]
        self._pool: ThreadPoolExecutor | None = None
        if self.is_cuda:
            self._pin = [torch.empty(shape, dtype=dtype, pin_memory=True) for _ in range(2)]
            self._pinned_bytes = 2 * self._pin[0].numel() * self._pin[0].element_size()
            self._pool = ThreadPoolExecutor(max_workers=1)
        else:
            self._pinned_bytes = 0

    def submit(self, slot: int, tile_idx: int, dq_gpu: torch.Tensor) -> None:
        self.telemetry.d2h_transfers += 1
        if not self.is_cuda:
            self.dq_store.add_tile(tile_idx, dq_gpu)
            return
        if self._futs[slot] is not None:
            self._futs[slot].result()
            self._futs[slot] = None
        T = dq_gpu.shape[2]
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        dq_gpu.record_stream(self.copy_stream)
        start = torch.cuda.Event(enable_timing=True)
        done = torch.cuda.Event(enable_timing=True)
        pin_view = self._pin[slot][:, :, :T, :]
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(ready)
            start.record(self.copy_stream)
            pin_view.copy_(dq_gpu, non_blocking=True)
            done.record(self.copy_stream)
        assert self._pool is not None

        def _accum(src_keep=dq_gpu, pv=pin_view, ti=tile_idx, st=start, dn=done) -> None:
            dn.synchronize()
            self.telemetry.d2h_ms += st.elapsed_time(dn)
            self.dq_store.add_tile(ti, pv)
            del src_keep

        self._futs[slot] = self._pool.submit(_accum)

    def flush(self) -> None:
        for slot in (0, 1):
            if self._futs[slot] is not None:
                self._futs[slot].result()
                self._futs[slot] = None

    def close(self) -> None:
        self.flush()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self._pin.clear()


class _GradAccum:
    """Accumulates trainable parameter gradients in fp32 (or fp64) across all tiles of a layer."""

    def __init__(self, modules: list[nn.Module | None]) -> None:
        seen: set[int] = set()
        self.params: list[nn.Parameter] = []
        for m in modules:
            if m is None:
                continue
            for p in m.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    self.params.append(p)
        self.saved_existing: dict[int, torch.Tensor] = {}
        self.acc: dict[int, torch.Tensor] = {}
        for p in self.params:
            acc_dt = torch.float64 if p.dtype == torch.float64 else torch.float32
            if p.grad is not None:
                self.saved_existing[id(p)] = p.grad.detach().to(acc_dt)
                p.grad = None
            self.acc[id(p)] = torch.zeros(p.shape, device=p.device, dtype=acc_dt)

    def step(self) -> None:
        for p in self.params:
            if p.grad is not None:
                self.acc[id(p)].add_(p.grad.detach().to(self.acc[id(p)].dtype))
                p.grad = None

    def commit(self) -> None:
        self.step()
        for p in self.params:
            total = self.acc[id(p)]
            if id(p) in self.saved_existing:
                total = total + self.saved_existing[id(p)]
            p.grad = total.to(p.dtype)
        self.acc.clear()
        self.saved_existing.clear()


def _linear_cached(module: nn.Module, x: torch.Tensor, base_weight: torch.Tensor | None) -> torch.Tensor:
    """Linear through nn.Linear, Linear4bit (using a per-sweep cached dense base weight), or PEFT LoRA."""
    if base_weight is None:
        return module(x)
    is_lora = hasattr(module, "base_layer") and hasattr(module, "lora_A")
    base = module.base_layer if is_lora else module
    bias = getattr(base, "bias", None)
    b = bias.to(base_weight.dtype) if bias is not None else None
    out = F.linear(x.to(base_weight.dtype), base_weight, b).to(x.dtype)
    if is_lora and not getattr(module, "disable_adapters", False) and not getattr(module, "merged", False):
        for name in module.active_adapters:
            if name not in module.lora_A:
                continue
            lora_a, lora_b = module.lora_A[name], module.lora_B[name]
            drop = module.lora_dropout[name] if hasattr(module, "lora_dropout") and name in module.lora_dropout else None
            xh = drop(x) if drop is not None else x
            h = F.linear(xh.to(lora_a.weight.dtype), lora_a.weight)
            out = out + (F.linear(h, lora_b.weight) * module.scaling[name]).to(out.dtype)
    return out


def _dequant_mlp(la: LayerAdapter, dtype: torch.dtype) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
    mlp = la.mlp
    if not (hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj") and hasattr(mlp, "act_fn")):
        return None
    gw = dequantize_4bit_weight(mlp.gate_proj, dtype=dtype)
    uw = dequantize_4bit_weight(mlp.up_proj, dtype=dtype)
    dw = dequantize_4bit_weight(mlp.down_proj, dtype=dtype)
    if gw is None and uw is None and dw is None:
        return None
    return (gw, uw, dw)


def _mlp_block_cached(la: LayerAdapter, xs: torch.Tensor, mlp_ws) -> torch.Tensor:
    h = la.pre_mlp_norm(xs)
    if mlp_ws is None:
        m = la.mlp(h)
    else:
        gw, uw, dw = mlp_ws
        m = _linear_cached(la.mlp.down_proj, la.mlp.act_fn(_linear_cached(la.mlp.gate_proj, h, gw)) * _linear_cached(la.mlp.up_proj, h, uw), dw)
    return xs + (la.post_mlp_norm(m) if la.post_mlp_norm is not None else m)


def _post_attn_cached(
    la: LayerAdapter,
    xs: torch.Tensor,
    o_flat: torch.Tensor,
    o_w: torch.Tensor | None,
    gate_w: torch.Tensor | None,
) -> torch.Tensor:
    if la.attn_gate_proj is not None:
        o_flat = o_flat * torch.sigmoid(_linear_cached(la.attn_gate_proj, la.input_layernorm(xs), gate_w))
    proj = _linear_cached(la.attn.o_proj, o_flat, o_w)
    return la.post_attn_norm(proj) if la.post_attn_norm is not None else proj


def _rope_v2(la: LayerAdapter, rotary_emb: nn.Module, s: int, e: int, x: torch.Tensor):
    if not la.use_rope:
        return None, None
    return rope_cos_sin_tile(rotary_emb, s, e, x.shape[0], x.device, x.dtype, la.per_layer_theta)


def _project_q_cached(la: LayerAdapter, rotary_emb: nn.Module, xs: torch.Tensor, s: int, q_w: torch.Tensor | None) -> torch.Tensor:
    h = la.input_layernorm(xs)
    B, T, _ = h.shape
    q = _linear_cached(la.attn.q_proj, h, q_w).view(B, T, la.num_heads, la.head_dim)
    if la.qk_norm is not None:
        q = la.qk_norm(q) * la.qk_scale_factor
    elif la.q_norm is not None:
        q = la.q_norm(q)
    cos, sin = _rope_v2(la, rotary_emb, s, s + T, xs)
    return apply_rope_bshd(q, cos, sin) if cos is not None else q


def _project_kv_cached(
    la: LayerAdapter,
    rotary_emb: nn.Module,
    xs: torch.Tensor,
    s: int,
    k_w: torch.Tensor | None,
    v_w: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = la.input_layernorm(xs)
    B, T, _ = h.shape
    k = _linear_cached(la.attn.k_proj, h, k_w).view(B, T, la.num_kv_heads, la.head_dim)
    v = _linear_cached(la.attn.v_proj, h, v_w).view(B, T, la.num_kv_heads, la.head_dim)
    if la.qk_norm is not None:
        k = la.qk_norm(k)
    elif la.k_norm is not None:
        k = la.k_norm(k)
    cos, sin = _rope_v2(la, rotary_emb, s, s + T, xs)
    return (apply_rope_bshd(k, cos, sin) if cos is not None else k), v


def _project_qkv_cached(
    la: LayerAdapter,
    rotary_emb: nn.Module,
    xs: torch.Tensor,
    s: int,
    q_w: torch.Tensor | None,
    k_w: torch.Tensor | None,
    v_w: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = la.input_layernorm(xs)
    B, T, _ = h.shape
    q = _linear_cached(la.attn.q_proj, h, q_w).view(B, T, la.num_heads, la.head_dim)
    k = _linear_cached(la.attn.k_proj, h, k_w).view(B, T, la.num_kv_heads, la.head_dim)
    v = _linear_cached(la.attn.v_proj, h, v_w).view(B, T, la.num_kv_heads, la.head_dim)
    if la.qk_norm is not None:
        q = la.qk_norm(q) * la.qk_scale_factor
        k = la.qk_norm(k)
    else:
        if la.q_norm is not None:
            q = la.q_norm(q)
        if la.k_norm is not None:
            k = la.k_norm(k)
    cos, sin = _rope_v2(la, rotary_emb, s, s + T, xs)
    if cos is not None:
        q = apply_rope_bshd(q, cos, sin)
        k = apply_rope_bshd(k, cos, sin)
    return q, k, v


def _online_lse_merge(
    o_acc: torch.Tensor | None,
    lse_acc: torch.Tensor | None,
    bo: torch.Tensor,
    blse: torch.Tensor,
    acc_dt: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    bo_f = bo.to(acc_dt)
    blse_f = blse.to(acc_dt)
    if o_acc is None or lse_acc is None:
        return bo_f, blse_f
    w = torch.sigmoid(blse_f - lse_acc).unsqueeze(-1)
    o_new = o_acc - w * (o_acc - bo_f)
    lse_new = lse_acc - F.logsigmoid(lse_acc - blse_f)
    return o_new, lse_new


def _active_kv_tiles(bounds: list[tuple[int, int]], i: int, sliding_window: int | None) -> list[int]:
    if sliding_window is None:
        return list(range(i + 1))
    q_start = bounds[i][0]
    return [j for j in range(i + 1) if q_start - (bounds[j][1] - 1) < sliding_window]


def _active_q_tiles(bounds: list[tuple[int, int]], j: int, sliding_window: int | None) -> list[int]:
    n = len(bounds)
    if sliding_window is None:
        return list(range(j, n))
    k_end_m1 = bounds[j][1] - 1
    return [i for i in range(j, n) if bounds[i][0] - k_end_m1 < sliding_window]


@torch.no_grad()
def _v2_layer_forward(
    la: LayerAdapter,
    rotary_emb: nn.Module,
    h_store: _SeqStore,
    h_in_slot: int,
    h_out_slot: int,
    bounds: list[tuple[int, int]],
    B: int,
    W: int,
    mlp_tile: int,
    dtype: torch.dtype,
    device: torch.device,
    copy_stream: Any,
    telemetry: StreamTelemetry,
) -> None:
    """Layer-major outer, tile-minor inner forward: weights stay stationary per sweep; activations stay O(W) on GPU."""
    acc_dt = torch.float64 if dtype == torch.float64 else torch.float32
    k_store = _TileStore(bounds, B, la.num_kv_heads, la.head_dim, dtype, None, telemetry)
    v_store = _TileStore(bounds, B, la.num_kv_heads, la.head_dim, dtype, None, telemetry)
    try:
        # Sweep 1: RMSNorm -> K, V -> RoPE (k_proj and v_proj dequantized at most once)
        k_w = dequantize_4bit_weight(la.attn.k_proj, dtype=dtype)
        v_w = dequantize_4bit_weight(la.attn.v_proj, dtype=dtype)
        try:
            for j, (sj, ej) in enumerate(bounds):
                hj = h_store.read_tile(h_in_slot, sj, ej).to(device)
                kj, vj = _project_kv_cached(la, rotary_emb, hj, sj, k_w, v_w)
                k_store.write_tile(j, kj.transpose(1, 2).contiguous().cpu())
                v_store.write_tile(j, vj.transpose(1, 2).contiguous().cpu())
                del hj, kj, vj
        finally:
            del k_w, v_w

        # Sweep 2: Q + causal tiled online-LSE attention (double-buffered H2D K/V) + O_proj + residual -> h_out_slot
        q_w = dequantize_4bit_weight(la.attn.q_proj, dtype=dtype)
        o_w = dequantize_4bit_weight(la.attn.o_proj, dtype=dtype)
        gate_w = dequantize_4bit_weight(la.attn_gate_proj, dtype=dtype) if la.attn_gate_proj is not None else None
        kv_buf = _DoubleBufH2D(
            [((B, la.num_kv_heads, W, la.head_dim), dtype), ((B, la.num_kv_heads, W, la.head_dim), dtype)],
            device, copy_stream, telemetry,
        )
        try:
            for i, (si, ei) in enumerate(bounds):
                hi = h_store.read_tile(h_in_slot, si, ei).to(device)
                qi = _project_q_cached(la, rotary_emb, hi, si, q_w).transpose(1, 2).contiguous()
                js = _active_kv_tiles(bounds, i, la.sliding_window)
                o_acc, lse_acc = None, None
                if js:
                    kv_buf.prefetch(0, [k_store.read_tile(js[0]), v_store.read_tile(js[0])])
                    for step_idx, j in enumerate(js):
                        slot = step_idx & 1
                        if step_idx + 1 < len(js):
                            jn = js[step_idx + 1]
                            kv_buf.prefetch(slot ^ 1, [k_store.read_tile(jn), v_store.read_tile(jn)])
                        kj_g, vj_g = kv_buf.consume(slot)
                        bo, blse, _ = _block_attn_fwd(
                            qi, kj_g, vj_g,
                            scale=la.scaling, is_causal=(i == j),
                            q_start=si, k_start=bounds[j][0], sliding_window=la.sliding_window,
                        )
                        o_acc, lse_acc = _online_lse_merge(o_acc, lse_acc, bo, blse, acc_dt)
                        kv_buf.release_compute(slot)
                        del bo, blse
                assert o_acc is not None
                oi = o_acc.to(dtype).transpose(1, 2).reshape(B, ei - si, la.num_heads * la.head_dim)
                del qi, o_acc, lse_acc
                x_mid = torch.empty_like(hi)
                for a in range(0, ei - si, mlp_tile):
                    b = min(a + mlp_tile, ei - si)
                    xs = hi[:, a:b, :]
                    x_mid[:, a:b, :] = xs + _post_attn_cached(la, xs, oi[:, a:b, :], o_w, gate_w)
                h_store.write_tile(h_out_slot, si, ei, x_mid.cpu())
                del hi, oi, x_mid
        finally:
            kv_buf.flush()
            del kv_buf, q_w, o_w, gate_w
    finally:
        k_store.release()
        v_store.release()

    # Sweep 3: SwiGLU MLP + residual in-place on h_out_slot (MLP 4-bit weights dequantized at most once)
    mlp_ws = _dequant_mlp(la, dtype)
    try:
        for si, ei in bounds:
            xm = h_store.read_tile(h_out_slot, si, ei).to(device)
            ho = torch.empty_like(xm)
            for a in range(0, ei - si, mlp_tile):
                b = min(a + mlp_tile, ei - si)
                ho[:, a:b, :] = _mlp_block_cached(la, xm[:, a:b, :], mlp_ws)
            h_store.write_tile(h_out_slot, si, ei, ho.cpu())
            del xm, ho
    finally:
        del mlp_ws


def _v2_layer_backward(
    la: LayerAdapter,
    rotary_emb: nn.Module,
    h_store: _SeqStore,
    h_in_slot: int,
    dh_slot: int,
    bounds: list[tuple[int, int]],
    B: int,
    W: int,
    mlp_tile: int,
    dtype: torch.dtype,
    device: torch.device,
    copy_stream: Any,
    d2h_stream: Any,
    telemetry: StreamTelemetry,
    work_nvme_dir: str | Path | None,
) -> None:
    """5-step deterministic KV-outer layer backward: fp32 dK/dV on GPU, fixed-j fp32 dQ, fp32 param grads."""
    acc_dt = torch.float64 if dtype == torch.float64 else torch.float32
    grad_acc = _GradAccum([la.input_layernorm, la.attn, la.post_attn_norm, la.pre_mlp_norm, la.mlp, la.post_mlp_norm])

    k_store = _TileStore(bounds, B, la.num_kv_heads, la.head_dim, dtype, None, telemetry)
    v_store = _TileStore(bounds, B, la.num_kv_heads, la.head_dim, dtype, None, telemetry)
    q_store = _TileStore(bounds, B, la.num_heads, la.head_dim, dtype, work_nvme_dir, telemetry)
    o_store = _TileStore(bounds, B, la.num_heads, la.head_dim, dtype, work_nvme_dir, telemetry)
    do_store = _TileStore(bounds, B, la.num_heads, la.head_dim, dtype, work_nvme_dir, telemetry)
    if work_nvme_dir is not None:
        telemetry.nvme_file_bytes = max(
            telemetry.nvme_file_bytes,
            h_store.slot_stride * h_store.num_slots + q_store._file_bytes + o_store._file_bytes + do_store._file_bytes,
        )
    dq_store = _TileStore(bounds, B, la.num_heads, la.head_dim, acc_dt, None, telemetry, zero_init=True)
    dk_store = _TileStore(bounds, B, la.num_kv_heads, la.head_dim, dtype, None, telemetry)
    dv_store = _TileStore(bounds, B, la.num_kv_heads, la.head_dim, dtype, None, telemetry)
    lse_list: list[torch.Tensor] = [torch.empty(0) for _ in bounds]
    flash_meta: Any = None

    try:
        # Step B1: rebuild K, V from h_in_slot
        with torch.no_grad():
            k_w = dequantize_4bit_weight(la.attn.k_proj, dtype=dtype)
            v_w = dequantize_4bit_weight(la.attn.v_proj, dtype=dtype)
            try:
                for j, (sj, ej) in enumerate(bounds):
                    hj = h_store.read_tile(h_in_slot, sj, ej).to(device)
                    kj, vj = _project_kv_cached(la, rotary_emb, hj, sj, k_w, v_w)
                    k_store.write_tile(j, kj.transpose(1, 2).contiguous().cpu())
                    v_store.write_tile(j, vj.transpose(1, 2).contiguous().cpu())
                    del hj, kj, vj
            finally:
                del k_w, v_w

        # Step B2: rebuild Q and recompute global (O, LSE) with double-buffered H2D K/V
        with torch.no_grad():
            q_w = dequantize_4bit_weight(la.attn.q_proj, dtype=dtype)
            kv_buf = _DoubleBufH2D(
                [((B, la.num_kv_heads, W, la.head_dim), dtype), ((B, la.num_kv_heads, W, la.head_dim), dtype)],
                device, copy_stream, telemetry,
            )
            try:
                for i, (si, ei) in enumerate(bounds):
                    hi = h_store.read_tile(h_in_slot, si, ei).to(device)
                    qi = _project_q_cached(la, rotary_emb, hi, si, q_w).transpose(1, 2).contiguous()
                    q_store.write_tile(i, qi.cpu())
                    del hi
                    js = _active_kv_tiles(bounds, i, la.sliding_window)
                    o_acc, lse_acc = None, None
                    if js:
                        kv_buf.prefetch(0, [k_store.read_tile(js[0]), v_store.read_tile(js[0])])
                        for step_idx, j in enumerate(js):
                            slot = step_idx & 1
                            if step_idx + 1 < len(js):
                                jn = js[step_idx + 1]
                                kv_buf.prefetch(slot ^ 1, [k_store.read_tile(jn), v_store.read_tile(jn)])
                            kj_g, vj_g = kv_buf.consume(slot)
                            bo, blse, meta = _block_attn_fwd(
                                qi, kj_g, vj_g,
                                scale=la.scaling, is_causal=(i == j),
                                q_start=si, k_start=bounds[j][0], sliding_window=la.sliding_window,
                            )
                            if flash_meta is None and meta is not None:
                                flash_meta = meta
                            o_acc, lse_acc = _online_lse_merge(o_acc, lse_acc, bo, blse, acc_dt)
                            kv_buf.release_compute(slot)
                            del bo, blse
                    assert o_acc is not None and lse_acc is not None
                    o_store.write_tile(i, o_acc.to(dtype).cpu())
                    lse_list[i] = lse_acc.cpu()
                    del qi, o_acc, lse_acc
            finally:
                kv_buf.flush()
                del kv_buf, q_w

        # Step B3: tiled MLP + O_proj backward -> dO and residual dh_in
        o_w = dequantize_4bit_weight(la.attn.o_proj, dtype=dtype)
        gate_w = dequantize_4bit_weight(la.attn_gate_proj, dtype=dtype) if la.attn_gate_proj is not None else None
        mlp_ws = _dequant_mlp(la, dtype)
        try:
            for i, (si, ei) in enumerate(bounds):
                hi = h_store.read_tile(h_in_slot, si, ei).to(device)
                dh_out_i = h_store.read_tile(dh_slot, si, ei).to(device)
                oi = o_store.read_tile(i).to(device)
                do_i = torch.empty_like(oi)
                dh_in_i = torch.empty_like(hi)
                Ti = ei - si
                for a in range(0, Ti, mlp_tile):
                    b = min(a + mlp_tile, Ti)
                    xs = hi[:, a:b, :].detach()
                    os_flat = oi[:, :, a:b, :].transpose(1, 2).reshape(B, b - a, la.num_heads * la.head_dim).detach()
                    with torch.no_grad():
                        x_mid = xs + _post_attn_cached(la, xs, os_flat, o_w, gate_w)
                    x_mid_leaf = x_mid.detach().requires_grad_(True)
                    with torch.enable_grad():
                        mlp_out = _mlp_block_cached(la, x_mid_leaf, mlp_ws)
                    torch.autograd.backward(mlp_out, dh_out_i[:, a:b, :].detach())
                    dx_mid = x_mid_leaf.grad.detach()
                    grad_acc.step()
                    del x_mid, x_mid_leaf, mlp_out

                    os_leaf = os_flat.requires_grad_(True)
                    xs_leaf = xs.requires_grad_(True) if la.attn_gate_proj is not None else xs
                    with torch.enable_grad():
                        pa_out = _post_attn_cached(la, xs_leaf, os_leaf, o_w, gate_w)
                    torch.autograd.backward(pa_out, dx_mid)
                    do_i[:, :, a:b, :] = os_leaf.grad.view(B, b - a, la.num_heads, la.head_dim).transpose(1, 2)
                    if la.attn_gate_proj is not None and xs_leaf.grad is not None:
                        dh_in_i[:, a:b, :] = dx_mid + xs_leaf.grad
                    else:
                        dh_in_i[:, a:b, :] = dx_mid
                    grad_acc.step()
                    del os_leaf, xs_leaf, pa_out, dx_mid
                do_store.write_tile(i, do_i.cpu())
                h_store.write_tile(dh_slot, si, ei, dh_in_i.cpu())
                del hi, dh_out_i, oi, do_i, dh_in_i
        finally:
            del o_w, gate_w, mlp_ws

        # Step B4: deterministic KV-outer attention backward (fp32 dK/dV on GPU, fixed-j fp32 dQ on host)
        q_buf = _DoubleBufH2D(
            [
                ((B, la.num_heads, W, la.head_dim), dtype),
                ((B, la.num_heads, W, la.head_dim), dtype),
                ((B, la.num_heads, W), acc_dt),
                ((B, la.num_heads, W, la.head_dim), dtype),
            ],
            device, copy_stream, telemetry,
        )
        dq_d2h_dt = dtype if (device.type == "cuda" and dtype in (torch.bfloat16, torch.float16) and la.sliding_window is None) else acc_dt
        dq_accum = _AsyncDqAccum(dq_store, (B, la.num_heads, W, la.head_dim), dq_d2h_dt, device, d2h_stream, telemetry)
        if device.type == "cuda":
            q_pin_bytes = sum(t.numel() * t.element_size() for slot_t in q_buf._pin for t in slot_t)
            telemetry.pinned_host_bytes = max(telemetry.pinned_host_bytes, q_pin_bytes + dq_accum._pinned_bytes)
        try:
            with torch.no_grad():
                for j, (sj, ej) in enumerate(bounds):
                    kj = k_store.read_tile(j).to(device)
                    vj = v_store.read_tile(j).to(device)
                    dk_j = torch.zeros_like(kj, dtype=acc_dt)
                    dv_j = torch.zeros_like(vj, dtype=acc_dt)
                    active_i = _active_q_tiles(bounds, j, la.sliding_window)
                    if active_i:
                        i0 = active_i[0]
                        q_buf.prefetch(0, [q_store.read_tile(i0), o_store.read_tile(i0), lse_list[i0], do_store.read_tile(i0)])
                        for step_idx, i in enumerate(active_i):
                            slot = step_idx & 1
                            if step_idx + 1 < len(active_i):
                                inxt = active_i[step_idx + 1]
                                q_buf.prefetch(slot ^ 1, [q_store.read_tile(inxt), o_store.read_tile(inxt), lse_list[inxt], do_store.read_tile(inxt)])
                            qi_g, oi_g, lsei_g, doi_g = q_buf.consume(slot)
                            dq_b, dk_b, dv_b = _block_attn_bwd(
                                doi_g, qi_g, kj, vj, oi_g, lsei_g,
                                scale=la.scaling, is_causal=(i == j),
                                q_start=bounds[i][0], k_start=sj, sliding_window=la.sliding_window,
                                meta=flash_meta,
                            )
                            dk_j.add_(dk_b.to(acc_dt))
                            dv_j.add_(dv_b.to(acc_dt))
                            dq_accum.submit(slot, i, dq_b)
                            q_buf.release_compute(slot)
                            del dq_b, dk_b, dv_b
                    dq_accum.flush()
                    dk_store.write_tile(j, dk_j.to(dtype).cpu())
                    dv_store.write_tile(j, dv_j.to(dtype).cpu())
                    del kj, vj, dk_j, dv_j
        finally:
            q_buf.flush()
            dq_accum.close()
            del q_buf, dq_accum

        k_store.release()
        v_store.release()
        q_store.release()
        o_store.release()
        do_store.release()
        lse_list.clear()

        # Step B5: tiled QKV + RMSNorm backward into dh_slot and fp32 param grad accumulators
        q_w = dequantize_4bit_weight(la.attn.q_proj, dtype=dtype)
        k_w = dequantize_4bit_weight(la.attn.k_proj, dtype=dtype)
        v_w = dequantize_4bit_weight(la.attn.v_proj, dtype=dtype)
        try:
            for i, (si, ei) in enumerate(bounds):
                hi = h_store.read_tile(h_in_slot, si, ei).to(device)
                dh_in_i = h_store.read_tile(dh_slot, si, ei).to(device)
                dqi = dq_store.read_tile(i).to(device=device, dtype=dtype)
                dki = dk_store.read_tile(i).to(device)
                dvi = dv_store.read_tile(i).to(device)
                Ti = ei - si
                for a in range(0, Ti, mlp_tile):
                    b = min(a + mlp_tile, Ti)
                    xs = hi[:, a:b, :].detach().requires_grad_(True)
                    with torch.enable_grad():
                        qs, ks, vs = _project_qkv_cached(la, rotary_emb, xs, si + a, q_w, k_w, v_w)
                    torch.autograd.backward(
                        [qs, ks, vs],
                        [
                            dqi[:, :, a:b, :].transpose(1, 2).contiguous(),
                            dki[:, :, a:b, :].transpose(1, 2).contiguous(),
                            dvi[:, :, a:b, :].transpose(1, 2).contiguous(),
                        ],
                    )
                    if xs.grad is not None:
                        dh_in_i[:, a:b, :].add_(xs.grad)
                    grad_acc.step()
                    del xs, qs, ks, vs
                h_store.write_tile(dh_slot, si, ei, dh_in_i.cpu())
                del hi, dh_in_i, dqi, dki, dvi
        finally:
            del q_w, k_w, v_w
        grad_acc.commit()
    finally:
        k_store.release()
        v_store.release()
        q_store.release()
        o_store.release()
        do_store.release()
        dq_store.release()
        dk_store.release()
        dv_store.release()


def _v2_lm_head_loss_backward(
    adapter: ModelAdapter,
    h_store: _SeqStore,
    h_last_slot: int,
    dh_slot: int,
    labels: torch.Tensor,
    S: int,
    head_tile: int,
    dtype: torch.dtype,
    device: torch.device,
) -> float:
    """Chunked cross-entropy over host-stored h_last, holding at most head_tile rows of logits on GPU."""
    grad_acc = _GradAccum([adapter.final_norm, adapter.lm_head])
    shift = labels[:, 1:]
    n_valid = int((shift != -100).sum().item())
    if n_valid == 0:
        for s in range(0, S, head_tile):
            e = min(s + head_tile, S)
            h_store.write_tile(dh_slot, s, e, torch.zeros((labels.shape[0], e - s, adapter.hidden_size), dtype=dtype))
        return 0.0
    inv_valid = 1.0 / n_valid
    total = 0.0
    for s in range(0, S - 1, head_tile):
        e = min(s + head_tile, S - 1)
        xs = h_store.read_tile(h_last_slot, s, e).to(device).detach().requires_grad_(True)
        ys = shift[:, s:e].to(device)
        with torch.enable_grad():
            logits = adapter.lm_head(adapter.final_norm(xs))
            if adapter.output_multiplier is not None:
                logits = logits * adapter.output_multiplier
            if adapter.logit_softcap is not None and adapter.logit_softcap > 0:
                logits = torch.tanh(logits / adapter.logit_softcap) * adapter.logit_softcap
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ys.reshape(-1), ignore_index=-100, reduction="sum")
        total += float(loss.detach().item())
        (loss * inv_valid).backward()
        h_store.write_tile(dh_slot, s, e, xs.grad.detach().cpu())
        grad_acc.step()
        del xs, ys, logits, loss
    # Last token position S - 1 has no shifted target, so its gradient is zero.
    h_store.write_tile(dh_slot, S - 1, S, torch.zeros((labels.shape[0], 1, adapter.hidden_size), dtype=dtype))
    grad_acc.commit()
    return total * inv_valid


def _require_resident(resident: dict[int, int], slot: int, layer: int) -> None:
    if resident.get(slot) != layer:
        raise RuntimeError(
            f"revolve: slot {slot} holds the input of layer {resident.get(slot)}, not layer {layer} "
            "(a replay segment was skipped or a slot was reused too early)"
        )


def _execute_revolve(
    plan: _RevolvePlan,
    num_layers: int,
    fwd: Callable[[int, int, int], None],
    head: Callable[[int, int], float],
    bwd: Callable[[int, int, int], None],
) -> float:
    """Run a plan, refusing any step whose input state is not resident and any backward that is not once per layer, in reverse."""
    resident = {0: 0}
    bwd_visit_counts = [0] * num_layers
    next_bwd = num_layers - 1
    loss: float | None = None
    for act in plan.actions:
        if act[0] == "fwd":
            _, layer, src, dst = act
            _require_resident(resident, src, layer)
            if loss is not None and dst == plan.dh_slot:
                raise RuntimeError(f"revolve: forward of layer {layer} would overwrite the gradient slot")
            fwd(layer, src, dst)
            resident[dst] = layer + 1
        elif act[0] == "head":
            _require_resident(resident, plan.dh_slot, num_layers)
            loss = head(plan.dh_slot, plan.dh_slot)
            del resident[plan.dh_slot]
        else:
            _, layer, src = act
            if loss is None:
                raise RuntimeError("revolve: backward scheduled before the loss")
            _require_resident(resident, src, layer)
            bwd_visit_counts[layer] += 1
            if bwd_visit_counts[layer] != 1 or layer != next_bwd:
                raise RuntimeError(f"revolve: backward of layer {layer} visited out of order or twice (expected layer {next_bwd})")
            bwd(layer, src, plan.dh_slot)
            next_bwd -= 1
    if loss is None or any(c != 1 for c in bwd_visit_counts):
        raise RuntimeError(f"revolve: backward visit counts {bwd_visit_counts} are not all 1")
    return loss


@contextlib.contextmanager
def _seeded_rng(seed: int, device: torch.device):
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        yield


def run_v2_tiled_fwd_bwd(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    tile_tokens: int = 16384,
    tile_size: int = 4096,
    head_tile_size: int = 1024,
    checkpoint_stride: int = 1,
    revolve_slots: int | None = None,
    rng_seed: int | None = None,
    attn_backend: str | None = None,
    nvme_dir: str | Path | None = None,
    offload_io_weights: bool = False,
    preflight: bool = True,
    spill_working_to_nvme: bool | str = "auto",
    ram_headroom_gib: float = 1.0,
    min_free_disk_gib: float = 4.0,
    disk_headroom_gib: float | None = None,
    max_layers: int | None = None,
):
    """Run one O(1)-VRAM sequence-tiled forward + backward pass (Osmose v2).

    `revolve_slots=c` keeps at most c layer boundaries (O(log L) of them) and replays the rest under no_grad, at most
    r forwards per layer where C(c + r, r) >= num_layers, with results identical to storing every boundary. It replaces
    `checkpoint_stride`. When any dropout is active, layer i runs under seed `rng_seed + i` (a fresh `rng_seed` is drawn
    from the global generator if omitted) so forward, replay and backward see the same masks.
    """
    from .tiled import StepMetrics, _is_frozen, _mod_device

    adapter = adapt_hf_model(model)
    B, S = input_ids.shape
    W = min(max(1, tile_tokens), S)
    mlp_tile = min(max(1, tile_size), W)
    head_tile = min(max(1, head_tile_size), S)
    device = input_ids.device
    is_cuda = device.type == "cuda"
    stride = max(1, checkpoint_stride)
    layers = adapter.layers if max_layers is None else adapter.layers[: max(1, min(max_layers, len(adapter.layers)))]
    num_layers = len(layers)
    plan = _revolve_plan(num_layers, revolve_slots) if revolve_slots is not None else None
    if plan is not None:
        stride = 1
    dropout_active = any(isinstance(m, (nn.Dropout, nn.AlphaDropout)) and m.training and m.p > 0 for m in model.modules())
    base_seed = rng_seed if rng_seed is not None else (int(torch.randint(2**31 - 1, ()).item()) if dropout_active else 0)

    emb_dev = _mod_device(adapter.embed_tokens) or device
    with torch.no_grad():
        sample = adapter.embed_tokens(input_ids[:, :1].to(emb_dev)).to(device)
        dtype = sample.dtype
        del sample

    budget = preflight_budget(
        model, S, W, nvme_dir,
        batch_size=B, dtype=dtype, head_tile_size=head_tile,
        checkpoint_stride=stride, revolve_slots=revolve_slots, spill_working_to_nvme=spill_working_to_nvme,
        ram_headroom_gib=ram_headroom_gib, min_free_disk_gib=min_free_disk_gib,
        disk_headroom_gib=disk_headroom_gib, max_layers=num_layers, check_available=preflight,
    )
    if preflight and not budget.ok:
        raise MemoryError(budget.reason)

    backend = attn_backend or (
        "aten_flash_v2" if (is_cuda and dtype in (torch.bfloat16, torch.float16)) else "eager_v2"
    )
    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    moved_io: list[tuple[nn.Module, torch.device]] = []
    lm_head_offloaded = False
    if offload_io_weights and is_cuda:
        if emb_dev.type == "cuda" and _is_frozen(adapter.embed_tokens):
            adapter.embed_tokens.to("cpu")
            moved_io.append((adapter.embed_tokens, emb_dev))
        lm_dev = _mod_device(adapter.lm_head)
        if lm_dev is not None and lm_dev.type == "cuda" and _is_frozen(adapter.lm_head):
            adapter.lm_head.to("cpu")
            moved_io.append((adapter.lm_head, lm_dev))
            lm_head_offloaded = True
        elif lm_dev is not None and lm_dev.type == "cpu":
            lm_head_offloaded = True
        if moved_io:
            torch.cuda.empty_cache()

    bounds = [(s, min(s + W, S)) for s in range(0, S, W)]
    num_blocks = math.ceil(num_layers / stride)
    num_scratch = max(0, stride - 2)
    # Slot layout: [0..num_blocks-1] checkpoints, [num_blocks..num_blocks+num_scratch-1] scratch,
    # slot_cur = num_blocks + num_scratch, slot_next = slot_cur + 1 (reused as dh_slot in backward).
    slot_cur = num_blocks + num_scratch
    slot_dh = slot_cur if stride == 1 else (slot_cur + 1)
    total_slots = slot_dh + 1 if plan is None else plan.total_slots

    telemetry = StreamTelemetry(
        num_checkpoint_slots=num_blocks if plan is None else plan.checkpoint_slots,
        num_scratch_slots=num_scratch if plan is None else 0,
    )
    copy_stream = torch.cuda.Stream(device=device) if is_cuda else None
    d2h_stream = torch.cuda.Stream(device=device) if is_cuda else None
    work_nvme = nvme_dir if budget.spill_working_to_nvme else None
    h_store: _SeqStore | None = None

    try:
        h_store = _SeqStore(total_slots, B, S, adapter.hidden_size, dtype, nvme_dir, telemetry)

        # Embed tokens tile by tile into slot 0 (checkpoint 0) and active slot
        cur_slot = 0
        emb_run_dev = _mod_device(adapter.embed_tokens) or device
        with torch.no_grad():
            for si, ei in bounds:
                e_tile = adapter.embed_tokens(input_ids[:, si:ei].to(emb_run_dev)).to(dtype).cpu()
                h_store.write_tile(cur_slot, si, ei, e_tile)
                del e_tile

        verbose = os.environ.get("OSMOSE_V2_VERBOSE") == "1"
        marks: dict[str, float] = {}

        def layer_rng(idx: int):
            return _seeded_rng(base_seed + idx, device) if dropout_active else contextlib.nullcontext()

        def layer_fwd(idx: int, in_slot: int, out_slot: int) -> None:
            t_l0 = time.perf_counter()
            with layer_rng(idx), torch.no_grad():
                _v2_layer_forward(
                    layers[idx], adapter.rotary_emb, h_store, in_slot, out_slot,
                    bounds, B, W, mlp_tile, dtype, device, copy_stream, telemetry,
                )
            if verbose:
                vram = torch.cuda.max_memory_allocated(device) / 2**30 if is_cuda else 0.0
                print(f"  [v2 fwd] layer {idx + 1}/{num_layers} ({time.perf_counter() - t_l0:.1f}s) peak_vram={vram:.3f}GiB", flush=True)

        def layer_bwd(idx: int, in_slot: int, dh: int) -> None:
            t_b0 = time.perf_counter()
            with layer_rng(idx):
                _v2_layer_backward(
                    layers[idx], adapter.rotary_emb, h_store, in_slot, dh,
                    bounds, B, W, mlp_tile, dtype, device, copy_stream, d2h_stream, telemetry, work_nvme,
                )
            if verbose:
                vram = torch.cuda.max_memory_allocated(device) / 2**30 if is_cuda else 0.0
                print(f"  [v2 bwd] layer {idx + 1}/{num_layers} ({time.perf_counter() - t_b0:.1f}s) peak_vram={vram:.3f}GiB", flush=True)

        def head(h_slot: int, dh: int) -> float:
            # LM head chunked cross-entropy (1,024-token chunks) overwrites the final output slot with dh in place.
            if is_cuda:
                torch.cuda.synchronize(device)
            marks["fwd_end"] = time.perf_counter()
            lm_was_cpu = lm_head_offloaded or (_mod_device(adapter.lm_head) is not None and _mod_device(adapter.lm_head) != device)
            if lm_was_cpu:
                adapter.lm_head.to(device)
            try:
                return _v2_lm_head_loss_backward(adapter, h_store, h_slot, dh, labels, S, head_tile, dtype, device)
            finally:
                if lm_was_cpu:
                    adapter.lm_head.to("cpu")
                    if is_cuda:
                        torch.cuda.empty_cache()

        if plan is not None:
            dh_slot = plan.dh_slot
            loss = _execute_revolve(plan, num_layers, layer_fwd, head, layer_bwd)
        else:
            # Layer-major forward
            for idx in range(num_layers):
                if idx % stride == 0:
                    in_slot = idx // stride
                else:
                    in_slot = cur_slot
                nxt_idx = idx + 1
                if nxt_idx < num_layers and (nxt_idx % stride == 0):
                    out_slot = nxt_idx // stride
                else:
                    out_slot = slot_cur if in_slot != slot_cur else slot_dh
                layer_fwd(idx, in_slot, out_slot)
                cur_slot = out_slot

            dh_slot = cur_slot if stride == 1 else (slot_dh if cur_slot != slot_dh else slot_cur)
            loss = head(cur_slot, dh_slot)

            # Block-wise backward using checkpoint_stride
            scratch_base = num_blocks
            for b in range(num_blocks - 1, -1, -1):
                l_start = b * stride
                block_len = min(l_start + stride, num_layers) - l_start
                # Map each layer offset in this block to the slot holding its input h
                layer_in_slots = [b]
                if block_len > 1:
                    cur_rec = b
                    for off in range(block_len - 1):
                        dst_slot = (scratch_base + off) if off < block_len - 2 else (slot_cur if dh_slot != slot_cur else slot_dh)
                        layer_fwd(l_start + off, cur_rec, dst_slot)
                        layer_in_slots.append(dst_slot)
                        cur_rec = dst_slot
                for off in range(block_len - 1, -1, -1):
                    layer_bwd(l_start + off, layer_in_slots[off], dh_slot)

        if any(p.requires_grad for p in adapter.embed_tokens.parameters()):
            emb_grad_acc = _GradAccum([adapter.embed_tokens])
            for si, ei in bounds:
                dh_t = h_store.read_tile(dh_slot, si, ei).to(device)
                for a in range(0, ei - si, mlp_tile):
                    b_end = min(a + mlp_tile, ei - si)
                    with torch.enable_grad():
                        emb = adapter.embed_tokens(input_ids[:, si + a : si + b_end])
                    torch.autograd.backward(emb, dh_t[:, a:b_end, :])
                    emb_grad_acc.step()
                    del emb
                del dh_t
            emb_grad_acc.commit()

        if is_cuda:
            torch.cuda.synchronize(device)
        t_end = time.perf_counter()
        t_fwd = marks["fwd_end"]
        return StepMetrics(
            loss=loss,
            step_seconds=t_end - t0,
            fwd_seconds=t_fwd - t0,
            bwd_seconds=t_end - t_fwd,
            peak_vram_gib=torch.cuda.max_memory_allocated(device) / 2**30 if is_cuda else 0.0,
            pinned_host_gib=telemetry.pinned_host_bytes / 2**30,
            d2h_ms=telemetry.d2h_ms,
            h2d_ms=telemetry.h2d_ms,
            stall_ms=telemetry.stall_ms,
            overlap_efficiency=telemetry.overlap_efficiency,
            attn_backend=backend,
            nvme_file_gib=telemetry.nvme_file_bytes / 2**30,
            nvme_write_ms=telemetry.nvme_write_ms,
            nvme_read_ms=telemetry.nvme_read_ms,
        )
    finally:
        if h_store is not None:
            h_store.release()
        for mod, orig_dev in moved_io:
            mod.to(orig_dev)
