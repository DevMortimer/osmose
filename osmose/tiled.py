"""Sequence-tiled, head-chunked, host-streamed forward and backward for one long sequence on one GPU.

Peak GPU memory holds the weights, a few full-length activations [B, S, hidden] and one attention head chunk.
Layer-boundary activations live in pinned host RAM (OsmoseStreamer) and come back one layer ahead of the backward.
Every result is exact: tiling splits rows, and head chunks split heads, so in float32 the gradients match stock autograd
to rounding (about 1e-7).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .streamer import (
    LayerAdapter,
    ModelAdapter,
    OsmoseStreamer,
    adapt_hf_model,
    apply_rope_bshd,
    dequantize_4bit_weight,
    detect_flash_backend,
    linear_col_slice,
    rope_cos_sin_tile,
    run_attention_bshd,
)


def _rope(la: LayerAdapter, rotary_emb: nn.Module, s: int, e: int, x: torch.Tensor):
    if not la.use_rope:
        return None, None
    return rope_cos_sin_tile(rotary_emb, s, e, x.shape[0], x.device, x.dtype, la.per_layer_theta)


def _q_step(la: LayerAdapter, q_heads_per_chunk: int) -> int:
    """Largest head count <= q_heads_per_chunk that divides the GQA group, so a chunk never spans two KV heads."""
    group = la.num_heads // la.num_kv_heads
    step = min(max(1, q_heads_per_chunk), group)
    while group % step:
        step -= 1
    return step


def _project_q(la: LayerAdapter, rotary_emb: nn.Module, xs: torch.Tensor, s: int) -> torch.Tensor:
    """Query heads for rows xs, which sit at positions [s, s + T)."""
    h = la.input_layernorm(xs)
    B, T, _ = h.shape
    q = la.attn.q_proj(h).view(B, T, la.num_heads, la.head_dim)
    if la.qk_norm is not None:
        q = la.qk_norm(q) * la.qk_scale_factor
    elif la.q_norm is not None:
        q = la.q_norm(q)
    cos, sin = _rope(la, rotary_emb, s, s + T, xs)
    return apply_rope_bshd(q, cos, sin) if cos is not None else q


def _project_kv(la: LayerAdapter, rotary_emb: nn.Module, xs: torch.Tensor, s: int) -> tuple[torch.Tensor, torch.Tensor]:
    h = la.input_layernorm(xs)
    B, T, _ = h.shape
    k = la.attn.k_proj(h).view(B, T, la.num_kv_heads, la.head_dim)
    v = la.attn.v_proj(h).view(B, T, la.num_kv_heads, la.head_dim)
    if la.qk_norm is not None:
        k = la.qk_norm(k)
    elif la.k_norm is not None:
        k = la.k_norm(k)
    cos, sin = _rope(la, rotary_emb, s, s + T, xs)
    return (apply_rope_bshd(k, cos, sin) if cos is not None else k), v


@torch.no_grad()
def _q_chunk(la, rotary_emb, x, h0: int, h1: int, tile: int) -> torch.Tensor:
    B, S, _ = x.shape
    q = torch.empty((B, S, h1 - h0, la.head_dim), device=x.device, dtype=x.dtype)
    for s in range(0, S, tile):
        e = min(s + tile, S)
        q[:, s:e] = _project_q(la, rotary_emb, x[:, s:e, :], s)[:, :, h0:h1, :]
    return q


@torch.no_grad()
def _kv_full(la, rotary_emb, x, tile: int, kv: slice = slice(None)) -> tuple[torch.Tensor, torch.Tensor]:
    B, S, _ = x.shape
    n = len(range(la.num_kv_heads)[kv])
    k = torch.empty((B, S, n, la.head_dim), device=x.device, dtype=x.dtype)
    v = torch.empty_like(k)
    for s in range(0, S, tile):
        e = min(s + tile, S)
        kt, vt = _project_kv(la, rotary_emb, x[:, s:e, :], s)
        k[:, s:e], v[:, s:e] = kt[:, :, kv, :], vt[:, :, kv, :]
    return k, v


def _attend(la: LayerAdapter, q, k, v, backend: str) -> torch.Tensor:
    return run_attention_bshd(q, k, v, scale=la.scaling, sliding_window=la.sliding_window, backend=backend)


def _backprop_rows(x: torch.Tensor, s: int, e: int, fn, grads, dx: torch.Tensor) -> None:
    """Recompute fn on rows [s, e) of x with autograd, push grads through it, and add d/dx into dx."""
    xs = x[:, s:e, :].detach().requires_grad_(True)
    with torch.enable_grad():
        outs = fn(xs)
    torch.autograd.backward(outs, grads)
    if xs.grad is not None:
        dx[:, s:e, :].add_(xs.grad)


def _post_attention(la: LayerAdapter, xs: torch.Tensor, o_flat: torch.Tensor) -> torch.Tensor:
    if la.attn_gate_proj is not None:
        o_flat = o_flat * torch.sigmoid(la.attn_gate_proj(la.input_layernorm(xs)))
    proj = la.attn.o_proj(o_flat)
    return la.post_attn_norm(proj) if la.post_attn_norm is not None else proj


def _mlp_block(la: LayerAdapter, xs: torch.Tensor) -> torch.Tensor:
    m = la.mlp(la.pre_mlp_norm(xs))
    return xs + (la.post_mlp_norm(m) if la.post_mlp_norm is not None else m)


@torch.no_grad()
def tiled_mlp_forward(la: LayerAdapter, x: torch.Tensor, tile: int) -> torch.Tensor:
    y = torch.empty_like(x)
    for s in range(0, x.shape[1], tile):
        e = min(s + tile, x.shape[1])
        y[:, s:e, :] = _mlp_block(la, x[:, s:e, :])
    return y


def tiled_mlp_backward_inplace(la: LayerAdapter, x: torch.Tensor, dy: torch.Tensor, tile: int) -> torch.Tensor:
    """Backward of tiled_mlp_forward; overwrites dy with dx tile by tile."""
    for s in range(0, x.shape[1], tile):
        e = min(s + tile, x.shape[1])
        xs = x[:, s:e, :].detach().requires_grad_(True)
        with torch.enable_grad():
            out = _mlp_block(la, xs)
        torch.autograd.backward(out, dy[:, s:e, :].detach())
        dy[:, s:e, :].copy_(xs.grad)
    return dy


@torch.no_grad()
def tiled_attn_forward(la: LayerAdapter, rotary_emb: nn.Module, x: torch.Tensor, tile: int, q_heads_per_chunk: int, backend: str) -> torch.Tensor:
    """x + attention(x), one KV head and one query-head chunk at a time."""
    B, S, _ = x.shape
    D, group = la.head_dim, la.num_heads // la.num_kv_heads
    q_step = _q_step(la, q_heads_per_chunk)

    if not la.requires_full_o_buffer:
        # o_proj is linear in its input columns, so each head chunk adds its share straight into the residual.
        # For 4-bit QLoRA layers, dequantize o_proj once per layer into a small transient dense weight and free it right after.
        o_weight = dequantize_4bit_weight(la.attn.o_proj, dtype=x.dtype)
        try:
            y = x.clone()
            first = True
            for kv in range(la.num_kv_heads):
                k, v = _kv_full(la, rotary_emb, x, tile, slice(kv, kv + 1))
                for h0 in range(kv * group, (kv + 1) * group, q_step):
                    h1 = h0 + q_step
                    o = _attend(la, _q_chunk(la, rotary_emb, x, h0, h1, tile), k, v, backend)
                    for s in range(0, S, tile):
                        e = min(s + tile, S)
                        y[:, s:e, :] += linear_col_slice(
                            la.attn.o_proj, o[:, s:e].reshape(B, e - s, q_step * D),
                            h0 * D, h1 * D, add_bias=first, base_weight=o_weight,
                        )
                    first = False
                    del o
                del k, v
            return y
        finally:
            del o_weight

    k_all, v_all = _kv_full(la, rotary_emb, x, tile)
    o_all = torch.empty((B, S, la.num_heads, D), device=x.device, dtype=x.dtype)
    for kv in range(la.num_kv_heads):
        for h0 in range(kv * group, (kv + 1) * group, q_step):
            h1 = h0 + q_step
            o_all[:, :, h0:h1, :] = _attend(la, _q_chunk(la, rotary_emb, x, h0, h1, tile), k_all[:, :, kv : kv + 1], v_all[:, :, kv : kv + 1], backend)
    del k_all, v_all
    y = torch.empty_like(x)
    for s in range(0, S, tile):
        e = min(s + tile, S)
        xs = x[:, s:e, :]
        y[:, s:e, :] = xs + _post_attention(la, xs, o_all[:, s:e].reshape(B, e - s, la.num_heads * D))
    return y


def tiled_layer_backward_inplace(
    la: LayerAdapter,
    rotary_emb: nn.Module,
    x: torch.Tensor,
    dy: torch.Tensor,
    tile: int,
    q_heads_per_chunk: int,
    backend: str,
    prefetch_cb=None,
    *,
    reuse_dy_for_prefetch: bool = False,
) -> torch.Tensor:
    """Backward of one decoder layer given its input x and output grad dy; returns dx.

    prefetch_cb starts the next layer's host-to-GPU copy at the point where this layer's scratch memory is freed, so the
    copy runs under the remaining compute. When reuse_dy_for_prefetch is True, the dead dy buffer is handed to
    prefetch_cb(dy) as the H2D destination so peak GPU memory never holds a fourth full-length activation.
    """
    B, S, _ = x.shape
    D, group = la.head_dim, la.num_heads // la.num_kv_heads
    q_step = _q_step(la, q_heads_per_chunk)

    if not la.requires_full_o_buffer:
        # Pre-norm layers: no full O buffer; each head chunk recomputes its attention once for its own backward.
        x_mid = tiled_attn_forward(la, rotary_emb, x, tile, q_heads_per_chunk, backend)
        dy = tiled_mlp_backward_inplace(la, x_mid, dy, tile)
        del x_mid
        dx = dy.clone()
        o_weight = dequantize_4bit_weight(la.attn.o_proj, dtype=x.dtype)
        try:
            first = True
            for kv in range(la.num_kv_heads):
                k, v = _kv_full(la, rotary_emb, x, tile, slice(kv, kv + 1))
                k_leaf, v_leaf = k.requires_grad_(True), v.requires_grad_(True)
                for h0 in range(kv * group, (kv + 1) * group, q_step):
                    h1 = h0 + q_step
                    c0, c1 = h0 * D, h1 * D
                    q_leaf = _q_chunk(la, rotary_emb, x, h0, h1, tile).requires_grad_(True)
                    with torch.enable_grad():
                        o = _attend(la, q_leaf, k_leaf, v_leaf, backend)
                    do = torch.empty_like(o)
                    for s in range(0, S, tile):
                        e = min(s + tile, S)
                        os_leaf = o[:, s:e].detach().reshape(B, e - s, q_step * D).requires_grad_(True)
                        with torch.enable_grad():
                            proj = linear_col_slice(la.attn.o_proj, os_leaf, c0, c1, add_bias=first, base_weight=o_weight)
                        torch.autograd.backward(proj, dy[:, s:e, :].detach())
                        do[:, s:e] = os_leaf.grad.view(B, e - s, q_step, D)
                    first = False
                    torch.autograd.backward(o, do)
                    del o, do
                    dq = q_leaf.grad
                    del q_leaf
                    for s in range(0, S, tile):
                        e = min(s + tile, S)
                        _backprop_rows(x, s, e, lambda xs, s=s: _project_q(la, rotary_emb, xs, s)[:, :, h0:h1, :], dq[:, s:e], dx)
                    del dq
                if kv == la.num_kv_heads - 1:
                    o_weight = None
                    if prefetch_cb is not None:
                        prefetch_cb(dy) if reuse_dy_for_prefetch else prefetch_cb()
                dk, dv = k_leaf.grad, v_leaf.grad
                del k_leaf, v_leaf
                for s in range(0, S, tile):
                    e = min(s + tile, S)
                    _backprop_rows(
                        x, s, e,
                        lambda xs, s=s: [t[:, :, kv : kv + 1, :] for t in _project_kv(la, rotary_emb, xs, s)],
                        [dk[:, s:e], dv[:, s:e]], dx,
                    )
                del dk, dv
        finally:
            del o_weight
        if reuse_dy_for_prefetch:
            return dx
        dy.copy_(dx)
        return dy

    # Sandwich-norm or gated layers: one attention forward per layer backward, O kept per chunk for x_mid and dO.
    k_all, v_all = _kv_full(la, rotary_emb, x, tile)
    k_leaf, v_leaf = k_all.requires_grad_(True), v_all.requires_grad_(True)
    chunks: list = []
    for kv in range(la.num_kv_heads):
        for h0 in range(kv * group, (kv + 1) * group, q_step):
            q_leaf = _q_chunk(la, rotary_emb, x, h0, h0 + q_step, tile).requires_grad_(True)
            with torch.enable_grad():
                o = _attend(la, q_leaf, k_leaf[:, :, kv : kv + 1], v_leaf[:, :, kv : kv + 1], backend)
            chunks.append((h0, h0 + q_step, q_leaf, o))

    def o_rows(s, e):
        return torch.cat([c[3][:, s:e].detach() for c in chunks], dim=2).reshape(B, e - s, la.num_heads * D)

    with torch.no_grad():
        x_mid = torch.empty_like(x)
        for s in range(0, S, tile):
            e = min(s + tile, S)
            x_mid[:, s:e, :] = x[:, s:e, :] + _post_attention(la, x[:, s:e, :], o_rows(s, e))
    dy = tiled_mlp_backward_inplace(la, x_mid, dy, tile)
    del x_mid

    dx = dy.clone()
    do_chunks = [torch.empty_like(c[3]) for c in chunks]
    for s in range(0, S, tile):
        e = min(s + tile, S)
        o_tile = o_rows(s, e).requires_grad_(True)
        _backprop_rows(x, s, e, lambda xs, o_tile=o_tile: _post_attention(la, xs, o_tile), dy[:, s:e, :].detach(), dx)
        do_tile = o_tile.grad.view(B, e - s, la.num_heads, D)
        for ci, (h0, h1, _, _) in enumerate(chunks):
            do_chunks[ci][:, s:e] = do_tile[:, :, h0:h1, :]
    if prefetch_cb is not None:
        prefetch_cb(dy) if reuse_dy_for_prefetch else prefetch_cb()

    for ci in range(len(chunks)):
        h0, h1, q_leaf, o = chunks[ci]
        chunks[ci] = None
        torch.autograd.backward(o, do_chunks[ci])
        do_chunks[ci] = None
        del o
        dq = q_leaf.grad
        del q_leaf
        for s in range(0, S, tile):
            e = min(s + tile, S)
            _backprop_rows(x, s, e, lambda xs, s=s: _project_q(la, rotary_emb, xs, s)[:, :, h0:h1, :], dq[:, s:e], dx)
        del dq

    dk, dv = k_leaf.grad, v_leaf.grad
    del k_leaf, v_leaf
    for s in range(0, S, tile):
        e = min(s + tile, S)
        _backprop_rows(x, s, e, lambda xs, s=s: list(_project_kv(la, rotary_emb, xs, s)), [dk[:, s:e], dv[:, s:e]], dx)
    del dk, dv
    if reuse_dy_for_prefetch:
        return dx
    dy.copy_(dx)
    return dy


def tiled_lm_head_loss_backward(adapter: ModelAdapter, x_last: torch.Tensor, labels: torch.Tensor, tile: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean shifted causal-LM cross-entropy and its grad w.r.t. x_last, never holding more than `tile` rows of logits."""
    S = x_last.shape[1]
    shift = labels[:, 1:]
    n_valid = int((shift != -100).sum().item())
    if n_valid == 0:
        return torch.zeros((), device=x_last.device), torch.zeros_like(x_last)
    inv_valid = 1.0 / n_valid
    dx = torch.zeros_like(x_last)
    total = torch.zeros((), device=x_last.device, dtype=torch.float32)
    for s in range(0, S - 1, tile):
        e = min(s + tile, S - 1)
        xs = x_last[:, s:e, :].detach().requires_grad_(True)
        with torch.enable_grad():
            logits = adapter.lm_head(adapter.final_norm(xs))
            if adapter.output_multiplier is not None:
                logits = logits * adapter.output_multiplier
            if adapter.logit_softcap is not None and adapter.logit_softcap > 0:
                logits = torch.tanh(logits / adapter.logit_softcap) * adapter.logit_softcap
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), shift[:, s:e].reshape(-1), ignore_index=-100, reduction="sum")
        total.add_(loss.detach())
        (loss * inv_valid).backward()
        dx[:, s:e, :].copy_(xs.grad)
    return total * inv_valid, dx


def _mod_device(mod: nn.Module) -> torch.device | None:
    p = next(mod.parameters(), None)
    return p.device if p is not None else None


def _is_frozen(mod: nn.Module) -> bool:
    return not any(p.requires_grad for p in mod.parameters())


@dataclass
class StepMetrics:
    loss: float
    step_seconds: float
    fwd_seconds: float
    bwd_seconds: float
    peak_vram_gib: float
    pinned_host_gib: float
    d2h_ms: float
    h2d_ms: float
    stall_ms: float
    overlap_efficiency: float
    attn_backend: str
    nvme_file_gib: float = 0.0
    nvme_write_ms: float = 0.0
    nvme_read_ms: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def run_tiled_streamed_fwd_bwd(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    tile_size: int = 8192,
    head_tile_size: int = 2048,
    q_heads_per_chunk: int = 8,
    checkpoint_stride: int = 4,
    revolve_slots: int | None = None,
    attn_backend: str | None = None,
    nvme_dir: str | Path | None = None,
    offload_io_weights: bool = False,
    tile_tokens: int | None = None,
    preflight: bool = True,
    spill_working_to_nvme: bool | str = "auto",
    ram_headroom_gib: float = 1.0,
    min_free_disk_gib: float = 4.0,
    disk_headroom_gib: float | None = None,
    max_layers: int | None = None,
) -> StepMetrics:
    """One exact forward and backward over (input_ids, labels), accumulating into each trainable parameter's .grad."""
    if tile_tokens is not None:
        from .v2 import run_v2_tiled_fwd_bwd

        return run_v2_tiled_fwd_bwd(
            model,
            input_ids,
            labels,
            tile_tokens=tile_tokens,
            tile_size=tile_size,
            head_tile_size=min(head_tile_size, 1024) if head_tile_size == 2048 else head_tile_size,
            checkpoint_stride=checkpoint_stride,
            revolve_slots=revolve_slots,
            attn_backend=attn_backend,
            nvme_dir=nvme_dir,
            offload_io_weights=offload_io_weights,
            preflight=preflight,
            spill_working_to_nvme=spill_working_to_nvme,
            ram_headroom_gib=ram_headroom_gib,
            min_free_disk_gib=min_free_disk_gib,
            disk_headroom_gib=disk_headroom_gib,
            max_layers=max_layers,
        )
    if revolve_slots is not None:
        raise ValueError("revolve_slots needs the v2 engine: pass tile_tokens")
    adapter = adapt_hf_model(model)
    backend = attn_backend or detect_flash_backend()
    B, S = input_ids.shape
    device = input_ids.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    moved_io: list[tuple[nn.Module, torch.device]] = []
    lm_head_offloaded = False
    if offload_io_weights and device.type == "cuda":
        emb_dev = _mod_device(adapter.embed_tokens)
        if emb_dev is not None and emb_dev.type == "cuda" and _is_frozen(adapter.embed_tokens):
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

    st: OsmoseStreamer | None = None
    try:
        emb_dev = _mod_device(adapter.embed_tokens) or device
        with torch.no_grad():
            first = adapter.embed_tokens(input_ids[:, : min(S, tile_size)].to(emb_dev)).to(device)
            dtype = first.dtype
            x = torch.empty((B, S, adapter.hidden_size), device=device, dtype=dtype)
            x[:, : first.shape[1], :] = first
            del first
            for s in range(tile_size, S, tile_size):
                e = min(s + tile_size, S)
                x[:, s:e, :] = adapter.embed_tokens(input_ids[:, s:e].to(emb_dev)).to(device)

        num_layers = len(adapter.layers)
        st = OsmoseStreamer(num_layers, checkpoint_stride, (B, S, adapter.hidden_size), dtype, device, nvme_dir=nvme_dir)

        def forward_layer(la, h):
            return tiled_mlp_forward(la, tiled_attn_forward(la, adapter.rotary_emb, h, tile_size, q_heads_per_chunk, backend), tile_size)

        for idx, la in enumerate(adapter.layers):
            st.drain_completed_d2h()
            if idx % st.stride == 0:
                st.offload_async("ckpt", idx // st.stride, x)
            x = forward_layer(la, x)
        st.flush_all_d2h()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_fwd = time.perf_counter()

        # Pre-stage the last checkpoint from NVMe into pinned RAM while the LM head computes loss and backward.
        st.stage_host_async("ckpt", st.num_blocks - 1)
        lm_was_cpu = lm_head_offloaded or (_mod_device(adapter.lm_head) is not None and _mod_device(adapter.lm_head) != device)
        if lm_was_cpu:
            adapter.lm_head.to(device)
        try:
            loss_t, dy = tiled_lm_head_loss_backward(adapter, x, labels, head_tile_size)
        finally:
            if lm_was_cpu:
                adapter.lm_head.to("cpu")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        loss = float(loss_t.item())
        del x

        st.prefetch_async("ckpt", st.num_blocks - 1)
        for b in range(st.num_blocks - 1, -1, -1):
            l_start = b * st.stride
            block_len = min(l_start + st.stride, num_layers) - l_start
            # Recompute the block from its checkpoint; inner boundaries go to scratch slots, the last stays on GPU.
            cur = st.consume_prefetched("ckpt", b)
            for off in range(block_len - 1):
                cur = forward_layer(adapter.layers[l_start + off], cur)
                if off < block_len - 2:
                    st.offload_async("scratch", off, cur)
            st.flush_all_d2h()

            for off in range(block_len - 1, -1, -1):
                if off == block_len - 1:
                    x_l, cur = cur, None
                elif off == 0:
                    x_l = st.consume_prefetched("ckpt", b)
                else:
                    x_l = st.consume_prefetched("scratch", off - 1)

                next_slot = (
                    ("scratch", off - 2) if off >= 2
                    else ("ckpt", b) if off == 1
                    else ("ckpt", b - 1) if b > 0
                    else None
                )
                if next_slot is not None:
                    st.stage_host_async(*next_slot)

                def next_prefetch(dst=None, slot=next_slot):
                    if slot is not None:
                        st.prefetch_async(*slot, dst=dst)

                dy = tiled_layer_backward_inplace(
                    adapter.layers[l_start + off], adapter.rotary_emb, x_l, dy,
                    tile_size, q_heads_per_chunk, backend,
                    prefetch_cb=next_prefetch, reuse_dy_for_prefetch=True,
                )
                del x_l
        st.flush_all_d2h()

        if any(p.requires_grad for p in adapter.embed_tokens.parameters()):
            for s in range(0, S, tile_size):
                e = min(s + tile_size, S)
                with torch.enable_grad():
                    emb = adapter.embed_tokens(input_ids[:, s:e])
                torch.autograd.backward(emb, dy[:, s:e, :])
        del dy
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_end = time.perf_counter()
        tel = st.settle()
        return StepMetrics(
            loss=loss,
            step_seconds=t_end - t0,
            fwd_seconds=t_fwd - t0,
            bwd_seconds=t_end - t_fwd,
            peak_vram_gib=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0,
            pinned_host_gib=tel.pinned_host_bytes / 2**30,
            d2h_ms=tel.d2h_ms,
            h2d_ms=tel.h2d_ms,
            stall_ms=tel.stall_ms,
            overlap_efficiency=tel.overlap_efficiency,
            attn_backend=backend,
            nvme_file_gib=tel.nvme_file_bytes / 2**30,
            nvme_write_ms=tel.nvme_write_ms,
            nvme_read_ms=tel.nvme_read_ms,
        )
    finally:
        if st is not None:
            st.release()
        for mod, orig_dev in moved_io:
            mod.to(orig_dev)


class TiledTransformerEngine:
    """A model plus its tiling settings. `step` runs one exact forward and backward and returns StepMetrics."""

    def __init__(
        self,
        model: nn.Module,
        *,
        tile_size: int = 8192,
        head_tile_size: int = 2048,
        q_heads_per_chunk: int = 8,
        checkpoint_stride: int = 4,
        revolve_slots: int | None = None,
        attn_backend: str | None = None,
        nvme_dir: str | Path | None = None,
        offload_io_weights: bool = False,
        tile_tokens: int | None = None,
        preflight: bool = True,
        spill_working_to_nvme: bool | str = "auto",
        ram_headroom_gib: float = 1.0,
        min_free_disk_gib: float = 4.0,
        disk_headroom_gib: float | None = None,
        max_layers: int | None = None,
    ) -> None:
        self.model = model
        self.config = dict(
            tile_size=tile_size,
            head_tile_size=head_tile_size,
            q_heads_per_chunk=q_heads_per_chunk,
            checkpoint_stride=checkpoint_stride,
            revolve_slots=revolve_slots,
            attn_backend=attn_backend,
            nvme_dir=nvme_dir,
            offload_io_weights=offload_io_weights,
            tile_tokens=tile_tokens,
            preflight=preflight,
            spill_working_to_nvme=spill_working_to_nvme,
            ram_headroom_gib=ram_headroom_gib,
            min_free_disk_gib=min_free_disk_gib,
            disk_headroom_gib=disk_headroom_gib,
            max_layers=max_layers,
        )

    def step(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None) -> StepMetrics:
        return run_tiled_streamed_fwd_bwd(self.model, input_ids, input_ids if labels is None else labels, **self.config)


def wrap_model(model: nn.Module, **config) -> TiledTransformerEngine:
    """Wrap a Hugging Face causal LM (optionally PEFT LoRA) for long-sequence training on one GPU."""
    adapt_hf_model(model)  # fail early on an unsupported architecture
    return TiledTransformerEngine(model, **config)
