"""Pinned host-RAM activation streamer, exact attention dispatch, tiled RoPE and the Hugging Face model adapter."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def detect_flash_backend() -> str:
    """Return the fastest installed exact attention backend for the current GPU."""
    if not torch.cuda.is_available():
        return "sdpa_eager"
    major, _ = torch.cuda.get_device_capability()
    if major >= 10:
        try:
            from flash_attn.cute.interface import flash_attn_func  # noqa: F401

            return "flash_attention_4"
        except Exception:
            pass
    try:
        from flash_attn import flash_attn_func  # noqa: F401

        return "flash_attention_2"
    except Exception:
        pass
    return "sdpa_flash"


def _sliding_sdpa(q_bshd, k_bshd, v_bshd, scale: float, sliding_window: int) -> torch.Tensor:
    """Causal sliding-window attention through SDPA with an explicit mask (small S, no FlashAttention installed)."""
    _, S, Hq, _ = q_bshd.shape
    Hkv = k_bshd.shape[2]
    q, k, v = (t.transpose(1, 2) for t in (q_bshd, k_bshd, v_bshd))
    if Hkv != Hq:
        k = k.repeat_interleave(Hq // Hkv, dim=1)
        v = v.repeat_interleave(Hq // Hkv, dim=1)
    idx = torch.arange(S, device=q.device)
    diff = idx[:, None] - idx[None, :]
    mask = (diff >= 0) & (diff < sliding_window)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    return out.transpose(1, 2).contiguous()


def run_attention_bshd(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    *,
    scale: float,
    sliding_window: int | None,
    backend: str,
) -> torch.Tensor:
    """Exact causal (or causal sliding-window) attention on [B, S, H, D] tensors; K and V may have fewer heads (GQA)."""
    if backend in ("flash_attention_4", "flash_attention_2"):
        if backend == "flash_attention_4":
            from flash_attn.cute.interface import flash_attn_func
        else:
            from flash_attn import flash_attn_func
        # A key at distance sliding_window - 1 is the oldest one a query still sees, as in the Hugging Face mask.
        win = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
        out = flash_attn_func(q_bshd, k_bshd, v_bshd, softmax_scale=scale, causal=True, window_size=win)
        return out[0] if isinstance(out, tuple) else out
    if sliding_window is not None:
        return _sliding_sdpa(q_bshd, k_bshd, v_bshd, scale, sliding_window)
    q, k, v = (t.transpose(1, 2) for t in (q_bshd, k_bshd, v_bshd))
    enable_gqa = q.shape[1] != k.shape[1]
    if backend == "sdpa_flash" and q.dtype in (torch.bfloat16, torch.float16):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa)
    else:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa)
    return out.transpose(1, 2).contiguous()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rope_cos_sin_tile(
    rotary_emb: nn.Module,
    start: int,
    end: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    per_layer_theta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE (cos, sin) of shape [B, end - start, 1, head_dim] for positions [start, end), bit-identical to the model's own."""
    pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
    if per_layer_theta:
        inv_freq = rotary_emb.inv_freq.to(device=device, dtype=torch.float32)
        emb = torch.cat((pos[..., None].float() * inv_freq,) * 2, dim=-1)
        scale = getattr(rotary_emb, "attention_scaling", 1.0)
        cos, sin = (emb.cos() * scale).to(dtype), (emb.sin() * scale).to(dtype)
    else:
        cos, sin = rotary_emb(torch.empty((batch_size, end - start, 1), device=device, dtype=dtype), pos)
    return cos.unsqueeze(2), sin.unsqueeze(2)


def apply_rope_bshd(x_bshd: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x_bshd * cos) + (rotate_half(x_bshd) * sin)


def dequantize_4bit_weight(module: nn.Module, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    """Dequantize a bitsandbytes Linear4bit (or PEFT LoRA wrapping one) into a transient dense weight, or return None."""
    base = module.base_layer if (hasattr(module, "base_layer") and hasattr(module, "lora_A")) else module
    w = getattr(base, "weight", None)
    if w is None:
        return None
    qs = getattr(w, "quant_state", None)
    if qs is None and not getattr(w, "bnb_quantized", False) and getattr(base, "quant_state", None) is None:
        return None
    import bitsandbytes as bnb

    if qs is None and hasattr(bnb.nn.modules, "fix_4bit_weight_quant_state_from_module"):
        bnb.nn.modules.fix_4bit_weight_quant_state_from_module(base)
        qs = getattr(base.weight, "quant_state", None)
    if qs is None:
        return None
    target = getattr(base, "compute_dtype", None) or dtype or qs.dtype
    with torch.no_grad():
        return bnb.functional.dequantize_4bit(base.weight.data, qs).to(target)


def linear_col_slice(
    module: nn.Module,
    x_chunk: torch.Tensor,
    col_start: int,
    col_end: int,
    add_bias: bool,
    *,
    base_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Contribution of input columns [col_start, col_end) through nn.Linear, bitsandbytes Linear4bit, or PEFT LoRA."""
    is_lora = hasattr(module, "base_layer") and hasattr(module, "lora_A")
    base = module.base_layer if is_lora else module
    w = base_weight if base_weight is not None else dequantize_4bit_weight(base, dtype=x_chunk.dtype)
    bias = base.bias if (add_bias and getattr(base, "bias", None) is not None) else None
    if w is not None:
        b = bias.to(w.dtype) if bias is not None else None
        out = F.linear(x_chunk.to(w.dtype), w[:, col_start:col_end], b).to(x_chunk.dtype)
    else:
        out = F.linear(x_chunk, base.weight[:, col_start:col_end], bias)
    if is_lora and not getattr(module, "disable_adapters", False) and not getattr(module, "merged", False):
        for name in module.active_adapters:
            if name not in module.lora_A:
                continue
            lora_a, lora_b = module.lora_A[name], module.lora_B[name]
            h = F.linear(x_chunk.to(lora_a.weight.dtype), lora_a.weight[:, col_start:col_end])
            out = out + (F.linear(h, lora_b.weight) * module.scaling[name]).to(out.dtype)
    return out


@dataclass
class StreamTelemetry:
    pinned_host_bytes: int = 0
    num_checkpoint_slots: int = 0
    num_scratch_slots: int = 0
    d2h_transfers: int = 0
    h2d_transfers: int = 0
    d2h_ms: float = 0.0
    h2d_ms: float = 0.0
    stall_ms: float = 0.0
    nvme_file_bytes: int = 0
    nvme_writes: int = 0
    nvme_reads: int = 0
    nvme_write_ms: float = 0.0
    nvme_read_ms: float = 0.0

    @property
    def total_transfer_ms(self) -> float:
        return self.d2h_ms + self.h2d_ms

    @property
    def overlap_efficiency(self) -> float:
        """Share of copy time hidden under compute: 1 - (GPU time spent waiting on copies) / (time the copies took)."""
        tot = self.total_transfer_ms
        if tot <= 0.0:
            return 1.0
        return max(0.0, min(1.0, 1.0 - self.stall_ms / tot))


_NVME_IO_CHUNK = 64 * 1024 * 1024


class OsmoseStreamer:
    """Keeps layer-boundary activations in pinned host RAM (or a two-stage pinned-DMA + NVMe ring), copied on a CUDA stream.

    Slots: one checkpoint per `checkpoint_stride` layers plus `stride - 2` scratch slots reused by every block's
    recompute. When `nvme_dir` is set, only two pinned DMA staging buffers live in host RAM (one for D2H, one for H2D)
    and cold slots spill asynchronously to a preallocated file on NVMe that is unlinked on release.
    """

    def __init__(
        self,
        num_layers: int,
        checkpoint_stride: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        *,
        nvme_dir: str | Path | None = None,
    ) -> None:
        self.num_layers = num_layers
        self.stride = max(1, checkpoint_stride)
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        self.num_blocks = math.ceil(num_layers / self.stride)
        self.num_scratch = max(0, self.stride - 2)
        self._slot_nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        self._slot_stride = -(-self._slot_nbytes // 4096) * 4096

        self._registered: list[int] = []
        self._use_nvme = nvme_dir is not None
        self._nvme_fd: int | None = None
        self._nvme_path: Path | None = None
        self._d2h_pool: ThreadPoolExecutor | None = None
        self._h2d_pool: ThreadPoolExecutor | None = None
        self._d2h_io_future: Future | None = None
        self._h2d_io_future: Future | None = None
        self._h2d_stage_key: tuple[str, int] | None = None
        self._h2d_cuda_end: Any = None
        self._slot_write_futures: dict[tuple[str, int], Future] = {}
        self._slot_read_futures: dict[tuple[str, int], Future] = {}

        if self._use_nvme:
            self.ckpt_host: list[torch.Tensor] = []
            self.scratch_host: list[torch.Tensor] = []
            self._d2h_stage: torch.Tensor | None = self._alloc_host()
            self._h2d_stage: torch.Tensor | None = self._alloc_host()
            self._d2h_mv = memoryview(self._d2h_stage.reshape(-1).view(torch.uint8).numpy())
            self._h2d_mv = memoryview(self._h2d_stage.reshape(-1).view(torch.uint8).numpy())
            ring_dir = Path(nvme_dir)
            ring_dir.mkdir(parents=True, exist_ok=True)
            self._nvme_path = ring_dir / f"osmose_ring_{os.getpid()}_{id(self)}.bin"
            self._nvme_fd = os.open(self._nvme_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            total_slots = self.num_blocks + self.num_scratch
            nvme_bytes = self._slot_stride * total_slots
            if nvme_bytes > 0:
                if hasattr(os, "posix_fallocate"):
                    try:
                        os.posix_fallocate(self._nvme_fd, 0, nvme_bytes)
                    except OSError:
                        os.ftruncate(self._nvme_fd, nvme_bytes)
                else:
                    os.ftruncate(self._nvme_fd, nvme_bytes)
            self._d2h_pool = ThreadPoolExecutor(max_workers=1)
            self._h2d_pool = ThreadPoolExecutor(max_workers=1)
            pinned_bytes = 2 * self._slot_nbytes
        else:
            self._d2h_stage = None
            self._h2d_stage = None
            self._d2h_mv = None
            self._h2d_mv = None
            self.ckpt_host = [self._alloc_host() for _ in range(self.num_blocks)]
            self.scratch_host = [self._alloc_host() for _ in range(self.num_scratch)]
            pinned_bytes = self._slot_nbytes * (self.num_blocks + self.num_scratch)
            nvme_bytes = 0

        self.telemetry = StreamTelemetry(
            pinned_host_bytes=pinned_bytes,
            num_checkpoint_slots=self.num_blocks,
            num_scratch_slots=self.num_scratch,
            nvme_file_bytes=nvme_bytes,
        )

        self._pending_d2h: list[tuple[torch.Tensor, Any, Any]] = []
        self._d2h_events: dict[tuple[str, int], Any] = {}
        self._prefetch_slot: tuple[tuple[str, int], torch.Tensor, Any, Any] | None = None
        self._needs: list[tuple[Any, Any]] = []

    def _slot_offset(self, kind: str, idx: int) -> int:
        slot = idx if kind == "ckpt" else (self.num_blocks + idx)
        return slot * self._slot_stride

    def _pwrite_all(self, offset: int, mv: memoryview) -> None:
        assert self._nvme_fd is not None
        pos = 0
        total = len(mv)
        while pos < total:
            end = min(pos + _NVME_IO_CHUNK, total)
            n = os.pwrite(self._nvme_fd, mv[pos:end], offset + pos)
            if n <= 0:
                raise OSError("short pwrite to NVMe ring")
            pos += n

    def _pread_all(self, offset: int, mv: memoryview) -> None:
        assert self._nvme_fd is not None
        pos = 0
        total = len(mv)
        while pos < total:
            end = min(pos + _NVME_IO_CHUNK, total)
            chunk = os.pread(self._nvme_fd, end - pos, offset + pos)
            if not chunk:
                raise OSError("unexpected EOF reading NVMe ring")
            mv[pos : pos + len(chunk)] = chunk
            pos += len(chunk)

    def _fadvise_dontneed(self, offset: int) -> None:
        if self._nvme_fd is not None and hasattr(os, "posix_fadvise") and self._slot_stride > 0:
            try:
                os.posix_fadvise(self._nvme_fd, offset, self._slot_stride, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def _alloc_host(self) -> torch.Tensor:
        """A pinned host buffer of exactly the activation's size.

        PyTorch's caching host allocator rounds requests above 1 GiB up to a power of two (14 GB becomes 16 GB), so large
        buffers are page-aligned and cudaHostRegister'd at their exact size; on failure they stay pageable.
        """
        nbytes = self._slot_nbytes
        if not self.is_cuda or nbytes < (1 << 30):
            return torch.empty(self.shape, dtype=self.dtype, pin_memory=self.is_cuda)
        page = 4096
        padded = -(-nbytes // page) * page
        raw = torch.empty(padded + page, dtype=torch.uint8)
        off = (-raw.data_ptr()) % page
        view = raw[off : off + padded]
        if int(torch.cuda.cudart().cudaHostRegister(view.data_ptr(), padded, 0)) == 0:
            self._registered.append(view.data_ptr())
        return view[:nbytes].view(self.dtype).view(self.shape)

    def _host(self, kind: str, idx: int) -> torch.Tensor:
        return self.ckpt_host[idx] if kind == "ckpt" else self.scratch_host[idx]

    def drain_completed_d2h(self) -> None:
        """Retire finished offloads so their GPU source tensors can be freed."""
        if not self.is_cuda:
            return
        still = []
        for src, start, end in self._pending_d2h:
            if end.query():
                self.telemetry.d2h_ms += start.elapsed_time(end)
            else:
                still.append((src, start, end))
        self._pending_d2h = still

    def _mark_need(self, ready) -> None:
        """Record when the compute stream reaches a point that needs `ready`; settle() turns the pair into GPU stall time."""
        need = torch.cuda.Event(enable_timing=True)
        need.record(torch.cuda.current_stream(self.device))
        self._needs.append((need, ready))

    def flush_all_d2h(self) -> None:
        if not self.is_cuda or not self._pending_d2h:
            return
        self._mark_need(self._pending_d2h[-1][2])
        for _, start, end in self._pending_d2h:
            end.synchronize()
            self.telemetry.d2h_ms += start.elapsed_time(end)
        self._pending_d2h.clear()

    def settle(self) -> StreamTelemetry:
        """After a device synchronize: stall = time the GPU had no queued compute because it waited for a copy.

        Measured on the GPU clock (copy end minus the moment compute needed it), not as host wait time, which would
        also count compute still queued ahead of the copy.
        """
        if self.is_cuda:
            self.telemetry.stall_ms = sum(max(0.0, need.elapsed_time(ready)) for need, ready in self._needs)
        return self.telemetry

    def stage_host_async(self, kind: str, idx: int) -> None:
        """Start reading a cold NVMe slot into the pinned H2D staging buffer on a CPU thread (no-op in RAM mode)."""
        if not self._use_nvme:
            return
        key = (kind, idx)
        if self._h2d_stage_key == key:
            return
        if self._h2d_io_future is not None:
            self._h2d_io_future.result()
        prev_cuda_end = self._h2d_cuda_end
        write_fut = self._slot_write_futures.get(key)
        off = self._slot_offset(kind, idx)
        self._h2d_stage_key = key
        assert self._h2d_pool is not None and self._h2d_mv is not None

        def _read_slot() -> None:
            if prev_cuda_end is not None:
                prev_cuda_end.synchronize()
            if write_fut is not None:
                write_fut.result()
            t0 = time.perf_counter()
            self._pread_all(off, self._h2d_mv)
            self._fadvise_dontneed(off)
            self.telemetry.nvme_reads += 1
            self.telemetry.nvme_read_ms += (time.perf_counter() - t0) * 1000.0

        fut = self._h2d_pool.submit(_read_slot)
        self._h2d_io_future = fut
        self._slot_read_futures[key] = fut

    def offload_async(self, kind: str, idx: int, x_gpu: torch.Tensor) -> None:
        self.drain_completed_d2h()
        key = (kind, idx)
        self.telemetry.d2h_transfers += 1
        if self._use_nvme:
            if self._d2h_io_future is not None:
                self._d2h_io_future.result()
            host = self._d2h_stage
            assert host is not None and self._d2h_pool is not None and self._d2h_mv is not None
            # Invalidate H2D stage cache if it held an older version of this same slot (e.g. reused scratch slot).
            if self._h2d_stage_key == key:
                if self._h2d_io_future is not None:
                    self._h2d_io_future.result()
                self._h2d_stage_key = None
            prior_read = self._slot_read_futures.get(key)
            off = self._slot_offset(kind, idx)
            if not self.is_cuda:
                host.copy_(x_gpu)
                end = None
            else:
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(self.device))
                x_gpu.record_stream(self.copy_stream)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_event(ready)
                    start.record(self.copy_stream)
                    host.copy_(x_gpu, non_blocking=True)
                    end.record(self.copy_stream)
                self._pending_d2h.append((x_gpu, start, end))

            def _write_slot() -> None:
                if end is not None:
                    end.synchronize()
                if prior_read is not None:
                    prior_read.result()
                t0 = time.perf_counter()
                self._pwrite_all(off, self._d2h_mv)
                self._fadvise_dontneed(off)
                self.telemetry.nvme_writes += 1
                self.telemetry.nvme_write_ms += (time.perf_counter() - t0) * 1000.0

            fut = self._d2h_pool.submit(_write_slot)
            self._d2h_io_future = fut
            self._slot_write_futures[key] = fut
            return

        host = self._host(kind, idx)
        if not self.is_cuda:
            host.copy_(x_gpu)
            return
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        x_gpu.record_stream(self.copy_stream)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(ready)
            start.record(self.copy_stream)
            host.copy_(x_gpu, non_blocking=True)
            end.record(self.copy_stream)
        self._d2h_events[key] = end
        self._pending_d2h.append((x_gpu, start, end))

    def prefetch_async(self, kind: str, idx: int, dst: torch.Tensor | None = None) -> None:
        key = (kind, idx)
        if self._prefetch_slot is not None and self._prefetch_slot[0] == key:
            return
        if self._use_nvme:
            self.stage_host_async(kind, idx)
            if self._h2d_io_future is not None:
                self._h2d_io_future.result()
            host = self._h2d_stage
            assert host is not None
        else:
            host = self._host(kind, idx)
        self.telemetry.h2d_transfers += 1
        if not self.is_cuda:
            out = host.clone() if dst is None else dst.copy_(host)
            self._prefetch_slot = (key, out, None, None)
            return
        if dst is None:
            dst = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        # The caching allocator (or caller reusing a dead buffer) may still have compute using dst; wait for it.
        alloc = torch.cuda.Event()
        alloc.record(torch.cuda.current_stream(self.device))
        dst.record_stream(self.copy_stream)
        d2h = None if self._use_nvme else self._d2h_events.get(key)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(alloc)
            if d2h is not None:
                self.copy_stream.wait_event(d2h)
            start.record(self.copy_stream)
            dst.copy_(host, non_blocking=True)
            end.record(self.copy_stream)
        if self._use_nvme:
            self._h2d_cuda_end = end
        self._prefetch_slot = (key, dst, start, end)

    def consume_prefetched(self, kind: str, idx: int) -> torch.Tensor:
        key = (kind, idx)
        if self._prefetch_slot is None or self._prefetch_slot[0] != key:
            self.prefetch_async(kind, idx)
        assert self._prefetch_slot is not None
        _, dst, start, end = self._prefetch_slot
        self._prefetch_slot = None
        if self.is_cuda:
            self._mark_need(end)
            torch.cuda.current_stream(self.device).wait_event(end)
            end.synchronize()
            self.telemetry.h2d_ms += start.elapsed_time(end)
        return dst

    def release(self) -> None:
        if self._d2h_io_future is not None:
            try:
                self._d2h_io_future.result()
            except Exception:
                pass
            self._d2h_io_future = None
        if self._h2d_io_future is not None:
            try:
                self._h2d_io_future.result()
            except Exception:
                pass
            self._h2d_io_future = None
        if self._d2h_pool is not None:
            self._d2h_pool.shutdown(wait=True)
            self._d2h_pool = None
        if self._h2d_pool is not None:
            self._h2d_pool.shutdown(wait=True)
            self._h2d_pool = None
        self._slot_write_futures.clear()
        self._slot_read_futures.clear()
        self._h2d_stage_key = None
        self._h2d_cuda_end = None
        if self._nvme_fd is not None:
            try:
                os.close(self._nvme_fd)
            except OSError:
                pass
            self._nvme_fd = None
        if self._nvme_path is not None:
            try:
                self._nvme_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._nvme_path = None
        self._pending_d2h.clear()
        self._d2h_events.clear()
        self._needs.clear()
        self._prefetch_slot = None
        self._d2h_mv = None
        self._h2d_mv = None
        for ptr in self._registered:
            torch.cuda.cudart().cudaHostUnregister(ptr)
        self._registered.clear()
        self._d2h_stage = None
        self._h2d_stage = None
        self.ckpt_host.clear()
        self.scratch_host.clear()


@dataclass
class LayerAdapter:
    layer_idx: int
    attn: nn.Module
    mlp: nn.Module
    input_layernorm: nn.Module
    post_attn_norm: nn.Module | None
    pre_mlp_norm: nn.Module
    post_mlp_norm: nn.Module | None
    num_heads: int
    num_kv_heads: int
    head_dim: int
    scaling: float
    sliding_window: int | None
    use_rope: bool
    per_layer_theta: bool
    qk_norm: nn.Module | None
    q_norm: nn.Module | None
    k_norm: nn.Module | None
    qk_scale_factor: float
    attn_gate_proj: nn.Module | None

    @property
    def requires_full_o_buffer(self) -> bool:
        """A norm or gate after attention needs every head's output for a token before o_proj can run."""
        return self.post_attn_norm is not None or self.attn_gate_proj is not None


@dataclass
class ModelAdapter:
    embed_tokens: nn.Module
    layers: list[LayerAdapter]
    final_norm: nn.Module
    lm_head: nn.Module
    rotary_emb: nn.Module
    hidden_size: int
    vocab_size: int
    output_multiplier: float | None
    logit_softcap: float | None


def adapt_hf_model(model: nn.Module) -> ModelAdapter:
    """Read the decoder of a Hugging Face causal LM, unwrapping PEFT.

    Two families: Llama-style decoders (Llama, Qwen2, Qwen3: pre-norm, optional q/k norm) and multimodal wrappers whose
    text decoder sits at `model.language_model` with sandwich norms, a sigmoid attention gate, a shared q/k RMSNorm,
    per-layer RoPE on/off, and a scaled, soft-capped LM head.
    """
    base = model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model

    sandwich = hasattr(base, "model") and hasattr(base.model, "language_model")
    if sandwich:
        decoder, cfg = base.model.language_model, base.config.text_config
        output_multiplier = getattr(cfg, "output_multiplier", None)
        logit_softcap = getattr(cfg, "final_logit_softcapping", None)
    else:
        decoder, cfg = base.model, base.config
        output_multiplier = logit_softcap = None

    layer_rope_theta = getattr(cfg, "layer_rope_theta", None)
    layer_types = getattr(cfg, "layer_types", None)
    layers: list[LayerAdapter] = []
    for idx, layer in enumerate(decoder.layers):
        attn = layer.self_attn
        head_dim = getattr(attn, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        sw = getattr(attn, "sliding_window", None)
        if sandwich:
            theta = layer_rope_theta[idx] if layer_rope_theta is not None else None
            extra = dict(
                post_attn_norm=layer.post_attention_layernorm,
                pre_mlp_norm=layer.pre_feedforward_layernorm,
                post_mlp_norm=layer.post_feedforward_layernorm,
                use_rope=theta is None or float(theta) > 0.0,
                per_layer_theta=theta is not None and float(theta) > 0.0,
                qk_norm=getattr(attn, "qk_norm", None),
                q_norm=None,
                k_norm=None,
                qk_scale_factor=float(getattr(attn, "qk_scale_factor", 1.0)),
                attn_gate_proj=getattr(attn, "gate_proj", None),
            )
        else:
            if layer_types is not None and layer_types[idx] != "sliding_attention":
                sw = None
            extra = dict(
                post_attn_norm=None,
                pre_mlp_norm=layer.post_attention_layernorm,
                post_mlp_norm=None,
                use_rope=True,
                per_layer_theta=False,
                qk_norm=None,
                q_norm=getattr(attn, "q_norm", None),
                k_norm=getattr(attn, "k_norm", None),
                qk_scale_factor=1.0,
                attn_gate_proj=None,
            )
        layers.append(
            LayerAdapter(
                layer_idx=idx,
                attn=attn,
                mlp=layer.mlp,
                input_layernorm=layer.input_layernorm,
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=head_dim,
                scaling=getattr(attn, "scaling", head_dim**-0.5),
                sliding_window=sw,
                **extra,
            )
        )

    return ModelAdapter(
        embed_tokens=decoder.embed_tokens,
        layers=layers,
        final_norm=decoder.norm,
        lm_head=base.lm_head,
        rotary_emb=decoder.rotary_emb,
        hidden_size=cfg.hidden_size,
        vocab_size=cfg.vocab_size,
        output_multiplier=output_multiplier,
        logit_softcap=logit_softcap,
    )
