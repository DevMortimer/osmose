"""CPU checks: exact float32 gradient parity with stock autograd, the streamer's host round trip, and the receipts."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import osmose
from osmose.streamer import OsmoseStreamer, run_attention_bshd

ROOT = Path(__file__).resolve().parents[1]
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


def tiny(kind: str, lora: bool):
    torch.manual_seed(0)
    common = dict(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=5, num_attention_heads=8,
                  num_key_value_heads=2, tie_word_embeddings=False)
    if kind == "qwen3":
        cfg = transformers.Qwen3Config(head_dim=16, **common)
        model = transformers.Qwen3ForCausalLM(cfg)
    else:
        cfg = transformers.Qwen2Config(**common)
        model = transformers.Qwen2ForCausalLM(cfg)
    model.config._attn_implementation = "sdpa"
    if lora:
        model = peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0.0, 0.02)
    return model.float().eval()


def grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


@pytest.mark.parametrize("kind,lora", [("qwen2", True), ("qwen3", True), ("qwen2", False)])
def test_fp32_gradients_match_stock_autograd(kind, lora):
    model = tiny(kind, lora)
    S = 96
    ids = torch.randint(3, 500, (1, S), generator=torch.Generator().manual_seed(1))
    labels = ids.clone()
    labels[:, :12] = -100

    model.zero_grad(set_to_none=True)
    ref_loss = model(input_ids=ids, labels=labels).loss
    ref_loss.backward()
    ref = grads(model)

    model.zero_grad(set_to_none=True)
    # Tiles, head chunks and checkpoint blocks that do not divide evenly, so every edge case runs.
    m = osmose.wrap_model(model, tile_size=40, head_tile_size=24, q_heads_per_chunk=3, checkpoint_stride=3).step(ids, labels)
    got = grads(model)

    assert abs(m.loss - ref_loss.item()) < 1e-5
    assert ref.keys() == got.keys() and len(ref) > 0
    for n in ref:
        torch.testing.assert_close(got[n], ref[n], atol=2e-6, rtol=1e-4, msg=n)
    assert m.overlap_efficiency == 1.0 and m.peak_vram_gib == 0.0


def test_sliding_window_attention_matches_masked_softmax():
    torch.manual_seed(2)
    q, k, v = torch.randn(1, 33, 4, 8), torch.randn(1, 33, 2, 8), torch.randn(1, 33, 2, 8)
    out = run_attention_bshd(q, k, v, scale=0.3, sliding_window=5, backend="sdpa_eager")
    kk, vv = k.repeat_interleave(2, dim=2), v.repeat_interleave(2, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q, kk) * 0.3
    i = torch.arange(33)
    keep = (i[:, None] - i[None, :] >= 0) & (i[:, None] - i[None, :] < 5)
    ref = torch.einsum("bhqk,bkhd->bqhd", F.softmax(scores.masked_fill(~keep, float("-inf")), -1), vv)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_streamer_round_trips_checkpoints_and_scratch():
    st = OsmoseStreamer(num_layers=7, checkpoint_stride=3, shape=(1, 5, 4), dtype=torch.float32, device=torch.device("cpu"))
    assert (st.num_blocks, st.num_scratch) == (3, 1)
    xs = [torch.full((1, 5, 4), float(i)) for i in range(4)]
    for i in range(3):
        st.offload_async("ckpt", i, xs[i])
    st.offload_async("scratch", 0, xs[3])
    st.prefetch_async("ckpt", 2)
    assert torch.equal(st.consume_prefetched("ckpt", 2), xs[2])
    assert torch.equal(st.consume_prefetched("scratch", 0), xs[3])
    assert st.telemetry.pinned_host_bytes == 4 * 5 * 4 * 4
    st.release()


def test_nvme_cold_ring_round_trips_and_matches_stock(tmp_path):
    st = OsmoseStreamer(num_layers=7, checkpoint_stride=3, shape=(1, 5, 4), dtype=torch.bfloat16, device=torch.device("cpu"), nvme_dir=tmp_path)
    ring_path = st._nvme_path
    assert ring_path is not None and ring_path.exists()
    assert st.telemetry.pinned_host_bytes == 2 * 5 * 4 * 2
    xs = [torch.full((1, 5, 4), float(i + 1), dtype=torch.bfloat16) for i in range(5)]
    for i in range(3):
        st.offload_async("ckpt", i, xs[i])
    st.offload_async("scratch", 0, xs[3])
    st.stage_host_async("ckpt", 2)
    assert torch.equal(st.consume_prefetched("ckpt", 2), xs[2])
    assert torch.equal(st.consume_prefetched("scratch", 0), xs[3])
    # Reusing the same scratch slot overwrites cleanly and invalidates stale staged data.
    st.offload_async("scratch", 0, xs[4])
    assert torch.equal(st.consume_prefetched("scratch", 0), xs[4])
    st.release()
    assert not ring_path.exists()

    model = tiny("qwen2", lora=True)
    ids = torch.randint(3, 500, (1, 96), generator=torch.Generator().manual_seed(7))
    labels = ids.clone()
    labels[:, :12] = -100
    model.zero_grad(set_to_none=True)
    ref_loss = model(input_ids=ids, labels=labels).loss
    ref_loss.backward()
    ref = grads(model)

    model.zero_grad(set_to_none=True)
    m = osmose.wrap_model(model, tile_size=40, head_tile_size=24, q_heads_per_chunk=3, checkpoint_stride=2, nvme_dir=tmp_path).step(ids, labels)
    got = grads(model)
    assert abs(m.loss - ref_loss.item()) < 1e-5
    assert m.nvme_file_gib > 0.0 and list(tmp_path.glob("osmose_ring_*")) == []
    for n in ref:
        torch.testing.assert_close(got[n], ref[n], atol=2e-6, rtol=1e-4, msg=n)


def test_qlora_4bit_gradients_match_stock(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for bitsandbytes NF4 QLoRA parity check")
    bnb = pytest.importorskip("bitsandbytes")

    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
        num_attention_heads=8, num_key_value_heads=2, tie_word_embeddings=False,
    )
    base = transformers.Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16)
    base.config._attn_implementation = "sdpa"
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    for parent in base.modules():
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, torch.nn.Linear):
                q = bnb.nn.Linear4bit(
                    child.in_features, child.out_features, bias=child.bias is not None,
                    compute_dtype=torch.bfloat16, compress_statistics=True, quant_type="nf4",
                )
                q.load_state_dict(child.state_dict())
                setattr(parent, name, q)
    base = base.cuda()
    model = peft.get_peft_model(base, peft.LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=sorted(targets),
    ))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.02)
    model.eval()

    ids = torch.randint(3, 500, (1, 2048), device="cuda", generator=torch.Generator(device="cuda").manual_seed(11))
    labels = ids.clone()
    labels[:, :64] = -100

    model.zero_grad(set_to_none=True)
    ref_loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    ref_loss.backward()
    ref = grads(model)

    model.zero_grad(set_to_none=True)
    m = osmose.wrap_model(
        model, tile_size=512, head_tile_size=512, q_heads_per_chunk=2,
        checkpoint_stride=2, nvme_dir=tmp_path, offload_io_weights=True,
    ).step(ids, labels)
    got = grads(model)

    assert abs(m.loss - ref_loss.item()) < 5e-3
    assert ref.keys() == got.keys() and len(ref) == 4 * 7 * 2
    assert list(tmp_path.glob("osmose_ring_*")) == []
    a = torch.cat([ref[k].double().reshape(-1) for k in sorted(ref)])
    b = torch.cat([got[k].double().reshape(-1) for k in sorted(got)])
    cos = float((torch.dot(a, b) / (a.norm() * b.norm())).item())
    assert cos > 0.9995, f"QLoRA global gradient cosine {cos:.6f} <= 0.9995"


def test_unsupported_model_fails_early():
    with pytest.raises(AttributeError):
        osmose.wrap_model(torch.nn.Linear(2, 2))


def _tiny_v2(num_kv_heads: int, dtype: torch.dtype, lora: bool = True, num_layers: int = 3):
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=num_kv_heads,
        tie_word_embeddings=False,
    )
    model = transformers.Qwen2ForCausalLM(cfg)
    model.config._attn_implementation = "eager" if dtype == torch.float64 else "sdpa"
    if lora:
        model = peft.get_peft_model(
            model,
            peft.LoraConfig(
                r=4,
                lora_alpha=8,
                lora_dropout=0.0,
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0.0, 0.02)
    return model.to(dtype=dtype).eval()


@pytest.mark.parametrize("num_kv_heads,dtype", [(2, torch.float32), (4, torch.float32), (2, torch.float64)])
def test_v2_tile_tokens_256_at_2048_matches_stock_and_repeats(num_kv_heads, dtype, tmp_path):
    model = _tiny_v2(num_kv_heads=num_kv_heads, dtype=dtype, lora=True, num_layers=2)
    S = 2048
    ids = torch.randint(3, 250, (1, S), generator=torch.Generator().manual_seed(17))
    labels = ids.clone()
    labels[:, :64] = -100

    model.zero_grad(set_to_none=True)
    ref_loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    ref_loss.backward()
    ref = grads(model)

    model.zero_grad(set_to_none=True)
    engine = osmose.wrap_model(
        model,
        tile_tokens=256,
        tile_size=256,
        head_tile_size=256,
        checkpoint_stride=2,
        nvme_dir=tmp_path,
        preflight=True,
    )
    m1 = engine.step(ids, labels)
    g1 = grads(model)

    assert abs(m1.loss - ref_loss.item()) < 1e-5
    assert ref.keys() == g1.keys() and len(ref) > 0
    assert list(tmp_path.glob("osmose_v2_*")) == []
    a = torch.cat([ref[k].double().reshape(-1) for k in sorted(ref)])
    b = torch.cat([g1[k].double().reshape(-1) for k in sorted(g1)])
    cos = float((torch.dot(a, b) / (a.norm() * b.norm())).item())
    assert cos > 0.9999, f"v2 global gradient cosine {cos:.8f} <= 0.9999"
    if dtype == torch.float64:
        assert cos > 0.99999999, f"fp64 cosine {cos:.12f}"
        for k in ref:
            torch.testing.assert_close(g1[k], ref[k], atol=1e-8, rtol=1e-6, msg=k)

    # Bitwise repeatability across two v2 runs (fixed tile reduction order).
    model.zero_grad(set_to_none=True)
    m2 = engine.step(ids, labels)
    g2 = grads(model)
    assert m1.loss == m2.loss
    for k in g1:
        assert torch.equal(g1[k], g2[k]), f"non-deterministic gradient on {k}"


def test_v2_non_divisible_tiles_and_full_finetune():
    model = _tiny_v2(num_kv_heads=2, dtype=torch.float32, lora=False, num_layers=3)
    S = 300
    ids = torch.randint(3, 250, (1, S), generator=torch.Generator().manual_seed(23))
    labels = ids.clone()
    labels[:, :15] = -100

    model.zero_grad(set_to_none=True)
    ref_loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    ref_loss.backward()
    ref = grads(model)

    model.zero_grad(set_to_none=True)
    m = osmose.wrap_model(
        model, tile_tokens=110, tile_size=64, head_tile_size=75, checkpoint_stride=2, preflight=True,
    ).step(ids, labels)
    got = grads(model)

    assert abs(m.loss - ref_loss.item()) < 1e-5
    a = torch.cat([ref[k].double().reshape(-1) for k in sorted(ref)])
    b = torch.cat([got[k].double().reshape(-1) for k in sorted(got)])
    cos = float((torch.dot(a, b) / (a.norm() * b.norm())).item())
    assert cos > 0.9999


def test_preflight_budget_and_refusal(tmp_path):
    model = _tiny_v2(num_kv_heads=2, dtype=torch.bfloat16, lora=True, num_layers=4)
    rep = osmose.preflight_budget(model, seq_len=2048, tile_tokens=256, nvme_dir=tmp_path, checkpoint_stride=1)
    assert rep.ok is True
    assert rep.boundary_slots == 4 + 1
    assert rep.boundary_slot_bytes == 2048 * 32 * 2
    assert rep.disk_required_bytes >= rep.boundary_total_bytes
    assert rep.pinned_staging_bytes > 0

    # Absurd sequence length must refuse cleanly before any allocation.
    huge = osmose.preflight_budget(model, seq_len=10**12, tile_tokens=16384, nvme_dir=None, checkpoint_stride=1)
    assert huge.ok is False and "insufficient" in huge.reason
    ids = torch.randint(3, 250, (1, 16))
    with pytest.raises(MemoryError, match="insufficient"):
        osmose.wrap_model(model, tile_tokens=8, checkpoint_stride=1, ram_headroom_gib=1e9, preflight=True).step(ids, ids)


def test_v2_qlora_4bit_cuda_parity(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for v2 bitsandbytes NF4 QLoRA parity check")
    bnb = pytest.importorskip("bitsandbytes")

    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=3,
        num_attention_heads=8, num_key_value_heads=2, tie_word_embeddings=False,
    )
    base = transformers.Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16)
    base.config._attn_implementation = "sdpa"
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    for parent in base.modules():
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, torch.nn.Linear):
                q = bnb.nn.Linear4bit(
                    child.in_features, child.out_features, bias=child.bias is not None,
                    compute_dtype=torch.bfloat16, compress_statistics=True, quant_type="nf4",
                )
                q.load_state_dict(child.state_dict())
                setattr(parent, name, q)
    base = base.cuda()
    model = peft.get_peft_model(base, peft.LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=sorted(targets),
    ))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.02)
    model.eval()

    ids = torch.randint(3, 500, (1, 2048), device="cuda", generator=torch.Generator(device="cuda").manual_seed(11))
    labels = ids.clone()
    labels[:, :64] = -100

    model.zero_grad(set_to_none=True)
    ref_loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    ref_loss.backward()
    ref = grads(model)

    model.zero_grad(set_to_none=True)
    m = osmose.wrap_model(
        model, tile_tokens=256, tile_size=256, head_tile_size=512,
        checkpoint_stride=2, nvme_dir=tmp_path, offload_io_weights=True, preflight=True,
    ).step(ids, labels)
    got = grads(model)

    assert abs(m.loss - ref_loss.item()) < 5e-3
    assert ref.keys() == got.keys() and len(ref) == 3 * 7 * 2
    assert list(tmp_path.glob("osmose_v2_*")) == []
    a = torch.cat([ref[k].double().reshape(-1) for k in sorted(ref)])
    b = torch.cat([got[k].double().reshape(-1) for k in sorted(got)])
    cos = float((torch.dot(a, b) / (a.norm() * b.norm())).item())
    assert cos > 0.9995, f"v2 QLoRA global gradient cosine {cos:.6f} <= 0.9995"


def load(name):
    return json.loads((ROOT / "benchmarks" / name).read_text())


def test_receipts_back_the_readme_headlines():
    rtx = load("rtx3060ti_262k.json")["engine_ladder"][0]
    step = rtx["steps"][0]
    assert rtx["seq_len"] == 262144 and round(step["peak_vram_gib"], 2) == 7.27 and round(step["overlap_efficiency"] * 100) == 98
    q7 = load("rtx3060ti_7b_qlora_128k.json")
    assert q7["model_id"] == "Qwen/Qwen2.5-7B"
    assert q7["qlora_parity"]["qwen25_1_5b_2048"]["global_cos_sim"] > 0.9995
    assert q7["qlora_parity"]["qwen25_7b_full_1024"]["global_cos_sim"] > 0.9995
    stock_by = {r["seq_len"]: r for r in q7["stock_qlora_oom_probe"]}
    assert stock_by[1024]["status"] == "OK" and stock_by[2048]["status"] == "OOM"
    q7_by = {r["seq_len"]: r["steps"][0] for r in q7["engine_ladder"]}
    assert round(q7_by[65536]["peak_vram_gib"], 2) == 6.20 and round(q7_by[65536]["overlap_efficiency"] * 100, 2) == 98.24
    s128 = q7_by[131072]
    assert round(s128["peak_vram_gib"], 2) == 7.08 and s128["host_rss_gib"] < 11.0
    assert round(s128["overlap_efficiency"] * 100, 2) == 98.24 and s128["nvme_ring_cleaned_up"] is True
    big = {r["seq_len"]: r for r in load("h200_30b_long_context.json")["engine_ladder"]}
    s = big[524288]["steps"][0]
    assert round(s["overlap_efficiency"] * 100, 2) == 98.94 and s["peak_vram_allocated_gib"] == 119.22
    assert load("h200_30b_long_context.json")["context_parallel"] == 1


def test_horizon_receipt_backs_the_readme_table():
    raw = (ROOT / "benchmarks" / "agent_horizon_telemetry.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "b06a114eef465317582c15e97022723d16c8b27edff8d4fe4c1df8804228fd09"
    summary = json.loads(raw)

    def leaves(v):
        v = list(v.values()) if isinstance(v, dict) else v
        return [x for item in v for x in leaves(item)] if isinstance(v, list) else [v]
    assert all(isinstance(x, (int, float)) for x in leaves(summary))
    every = summary["sources"]["all"]
    assert (every["sessions_real"], every["tool_calls_total"], summary["scan"]["gb_scanned"]) == (5417, 349409, 9.211)
    readme = (ROOT / "README.org").read_text()
    for h in every["horizons"]:
        assert re.search(rf"^\| {h['tokens']:,} \|[^|]*\| {h['sessions_covered_pct']:.2f}% \| {h['turns_covered_pct']:.2f}% \|$", readme, re.M), h["tokens"]
    by = {h["tokens"]: h for h in every["horizons"]}
    assert f"too short for {by[2048]['sessions_exceeding_pct']:.2f}% of sessions" in readme
    assert f"{by[262144]['turns_covered'] / by[2048]['turns_covered']:.1f} times as many assistant turns" in readme


def test_repository_text_is_clean():
    assert not (ROOT / "README.md").exists()
    readme = (ROOT / "README.org").read_text()
    assert readme.startswith("#+BEGIN_CENTER\n/Teaching a tiny desk to hold a whole library without slowing down./\n#+END_CENTER\n#+TITLE: osmose\n")
    tracked: list[Path] | None = None
    if (ROOT / ".git").exists():
        proc = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=False)
        if proc.returncode == 0:
            tracked = [ROOT / rel.decode("utf-8") for rel in proc.stdout.split(b"\x00") if rel]
    if tracked is None:
        skip = {".git", ".venv", "venv", "__pycache__", ".pytest_cache"}
        tracked = [p for p in ROOT.rglob("*") if not (skip & set(p.parts))]
    for p in tracked:
        if p.is_file() and p.suffix != ".pyc":
            text = p.read_text(errors="replace")
            assert "\u2014" not in text, p
            assert "/" + "Users/" not in text and "/" + "home/" not in text, p
            assert not re.search(r"hf_[A-Za-z0-9]{30,}", text), p
