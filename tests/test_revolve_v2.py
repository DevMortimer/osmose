"""Revolve (optimal binomial checkpointing) in v2: exact against store-everything, plus planted faults that must raise."""

import copy
import dataclasses
import math

import pytest
import torch

import osmose
from osmose import v2

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

LAYERS, SEQ, TILE = 28, 100, 32


def tiny28(dtype=torch.float32, dropout=0.0):
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=LAYERS,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
    )
    model = transformers.Qwen2ForCausalLM(cfg)
    model.config._attn_implementation = "eager" if dtype == torch.float64 else "sdpa"
    model = peft.get_peft_model(model, peft.LoraConfig(
        r=4, lora_alpha=8, lora_dropout=dropout, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.05)
    model = model.to(dtype=dtype)
    return model.train() if dropout > 0 else model.eval()


def batch():
    ids = torch.randint(3, 120, (1, SEQ), generator=torch.Generator().manual_seed(5))
    labels = ids.clone()
    labels[:, :7] = -100
    return ids, labels


def step(model, **kw):
    """One v2 step plus one AdamW update on a private copy: returns loss, grads, updated weights."""
    m = copy.deepcopy(model)
    ids, labels = batch()
    loss = v2.run_v2_tiled_fwd_bwd(m, ids, labels, tile_tokens=TILE, tile_size=TILE, head_tile_size=40, **kw).loss
    params = {n: p for n, p in m.named_parameters() if p.requires_grad}
    grads = {n: p.grad.clone() for n, p in params.items()}
    assert len(grads) > 0 and all(g is not None for g in grads.values())
    torch.optim.AdamW(params.values(), lr=1e-2).step()
    return loss, grads, {n: p.detach().clone() for n, p in params.items()}


def assert_same(a, b, tol):
    assert abs(a[0] - b[0]) <= tol, (a[0], b[0])
    for part in (1, 2):
        assert a[part].keys() == b[part].keys()
        worst = max(float((a[part][k].float() - b[part][k].float()).abs().max()) for k in a[part])
        assert worst <= tol, f"max_abs_diff {worst}"


@pytest.fixture(scope="module")
def fp32_model():
    return tiny28()


@pytest.fixture(scope="module")
def reference(fp32_model):
    return step(fp32_model, checkpoint_stride=1)


@pytest.mark.parametrize("slots", [4, 6, 8])
def test_revolve_is_bitwise_equal_to_store_everything_fp32(fp32_model, reference, slots):
    got = step(fp32_model, revolve_slots=slots)
    assert_same(got, reference, 0.0)
    again = step(fp32_model, revolve_slots=slots)
    assert_same(again, got, 0.0)


def test_revolve_matches_store_everything_in_bf16():
    model = tiny28(torch.bfloat16)
    ref = step(model, checkpoint_stride=1)
    for slots in (4, 6, 8):
        assert_same(step(model, revolve_slots=slots), ref, 1e-5)


def test_revolve_through_nvme_ring_matches_and_cleans_up(fp32_model, reference, tmp_path):
    got = step(fp32_model, revolve_slots=6, nvme_dir=tmp_path, min_free_disk_gib=0.1)
    assert_same(got, reference, 0.0)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("layers,slots", [(28, 6), (28, 8), (28, 4), (28, 2), (28, 1), (5, 2), (1, 1), (2, 1), (60, 5)])
def test_plan_reverses_every_layer_once_within_the_binomial_bound(layers, slots):
    plan = v2._revolve_plan(layers, slots)
    assert plan.checkpoint_slots <= slots and plan.total_slots == plan.checkpoint_slots + 2
    assert [a[1] for a in plan.actions if a[0] == "bwd"] == list(range(layers - 1, -1, -1))
    r = next(r for r in range(1, 100) if math.comb(slots + r, r) >= layers)
    assert plan.max_forwards_per_layer <= max(r, 1) if slots > 1 else True
    if (layers, slots) == (28, 6):
        assert (plan.checkpoint_slots, plan.max_forwards_per_layer) == (6, 2)


def test_replays_run_without_grad_with_identical_tiles_and_backward_runs_once_per_layer(fp32_model, monkeypatch):
    fwd_calls, bwd_order = [], []
    real_fwd, real_bwd = v2._v2_layer_forward, v2._v2_layer_backward

    def spy_fwd(la, rope, store, i, o, bounds, B, W, mlp_tile, *rest):
        fwd_calls.append((torch.is_grad_enabled(), tuple(bounds), B, W, mlp_tile))
        return real_fwd(la, rope, store, i, o, bounds, B, W, mlp_tile, *rest)

    def spy_bwd(la, *rest):
        bwd_order.append(id(la.attn))
        return real_bwd(la, *rest)

    monkeypatch.setattr(v2, "_v2_layer_forward", spy_fwd)
    monkeypatch.setattr(v2, "_v2_layer_backward", spy_bwd)
    model = copy.deepcopy(fp32_model)
    ids, labels = batch()
    v2.run_v2_tiled_fwd_bwd(model, ids, labels, tile_tokens=TILE, tile_size=TILE, head_tile_size=40, revolve_slots=6)
    assert len(fwd_calls) == v2._revolve_plan(LAYERS, 6).forward_evals == 49
    assert len(set(fwd_calls)) == 1 and not fwd_calls[0][0]
    assert bwd_order == [id(la.attn) for la in reversed(osmose.adapt_hf_model(model).layers)]


def test_dropout_is_seeded_per_layer_so_replays_reproduce_the_forward():
    model = tiny28(dropout=0.3)
    ref = step(model, checkpoint_stride=1, rng_seed=11)
    assert_same(step(model, revolve_slots=6, rng_seed=11), ref, 0.0)
    assert abs(step(model, revolve_slots=6, rng_seed=12)[0] - ref[0]) > 0.0


def test_preflight_counts_revolve_slots_exactly(fp32_model, tmp_path):
    rep = osmose.preflight_budget(fp32_model, seq_len=SEQ, tile_tokens=TILE, nvme_dir=tmp_path, revolve_slots=6, min_free_disk_gib=0.1)
    assert rep.revolve_slots == 6 and rep.boundary_slots == 8 and rep.revolve_max_forwards_per_layer == 2
    assert rep.disk_required_bytes == 8 * 16384 and rep.ok  # 100 rows x 128 B padded to 4 KiB multiples


def test_disk_headroom_gib_is_the_old_name_for_min_free_disk_gib(fp32_model, tmp_path):
    kw = dict(seq_len=SEQ, tile_tokens=TILE, nvme_dir=tmp_path, revolve_slots=6)
    free_gib = osmose.preflight_budget(fp32_model, **kw).disk_available_bytes / 2**30
    assert osmose.preflight_budget(fp32_model, disk_headroom_gib=0.1, **kw).ok
    assert not osmose.preflight_budget(fp32_model, disk_headroom_gib=free_gib + 1, **kw).ok
    assert osmose.preflight_budget(fp32_model, disk_headroom_gib=0.1, min_free_disk_gib=free_gib + 1, **kw).ok
    ids, labels = batch()
    engine = osmose.wrap_model(copy.deepcopy(fp32_model), tile_tokens=TILE, nvme_dir=tmp_path, revolve_slots=6, disk_headroom_gib=free_gib + 1)
    with pytest.raises(MemoryError):
        engine.step(ids, labels)


def test_one_million_token_boundary_footprint_on_a_qwen25_1p5b_shape():
    cfg = transformers.Qwen2Config(
        vocab_size=151936, hidden_size=1536, intermediate_size=8960, num_hidden_layers=28,
        num_attention_heads=12, num_key_value_heads=2, tie_word_embeddings=True)
    with torch.device("meta"):
        model = transformers.Qwen2ForCausalLM(cfg).to(torch.bfloat16)
    kw = dict(seq_len=1 << 20, tile_tokens=16384, nvme_dir="/", check_available=False)
    everything = osmose.preflight_budget(model, checkpoint_stride=1, **kw)
    revolve = osmose.preflight_budget(model, revolve_slots=6, **kw)
    gib = 1 << 30
    assert everything.boundary_slots - 1 == 28 and everything.boundary_total_bytes == 29 * 3 * gib
    assert (revolve.boundary_slots - 2) * revolve.boundary_slot_bytes == 18 * gib
    assert revolve.disk_required_bytes == 8 * 3 * gib


# ---- planted faults: each must raise a clear error instead of producing a wrong gradient


def with_plan(monkeypatch, edit):
    real = v2._revolve_plan
    monkeypatch.setattr(v2, "_revolve_plan", lambda n, c: dataclasses.replace(real(n, c), actions=tuple(edit(list(real(n, c).actions)))))


def test_fault_skipped_replay_segment_raises(fp32_model, monkeypatch):
    def drop_first_replay(actions):
        head = next(i for i, a in enumerate(actions) if a[0] == "head")
        del actions[next(i for i in range(head, len(actions)) if actions[i][0] == "fwd")]
        return actions

    with_plan(monkeypatch, drop_first_replay)
    with pytest.raises(RuntimeError, match="replay segment was skipped"):
        step(fp32_model, revolve_slots=6)


def test_fault_double_counted_backward_visit_raises(fp32_model, monkeypatch):
    def twice(actions):
        i = next(i for i, a in enumerate(actions) if a[0] == "bwd")
        actions.insert(i + 1, actions[i])
        return actions

    with_plan(monkeypatch, twice)
    with pytest.raises(RuntimeError, match="out of order or twice"):
        step(fp32_model, revolve_slots=6)


def test_fault_missing_backward_visit_raises(fp32_model, monkeypatch):
    with_plan(monkeypatch, lambda actions: actions[:-1])
    with pytest.raises(RuntimeError, match="visit counts"):
        step(fp32_model, revolve_slots=6)


def test_fault_flipped_byte_in_nvme_slot_is_caught_by_digest(fp32_model, tmp_path, monkeypatch):
    real_fwd, calls = v2._v2_layer_forward, []

    def flip_after_first_layer(*args, **kw):
        out = real_fwd(*args, **kw)
        calls.append(1)
        if len(calls) == 1:
            ring = next(tmp_path.glob("osmose_v2_ring_*.bin"))
            with open(ring, "r+b") as f:
                f.seek(3)
                byte = f.read(1)
                f.seek(3)
                f.write(bytes([byte[0] ^ 0x40]))
        return out

    monkeypatch.setattr(v2, "_v2_layer_forward", flip_after_first_layer)
    with pytest.raises(RuntimeError, match="integrity digest"):
        step(fp32_model, revolve_slots=6, nvme_dir=tmp_path, min_free_disk_gib=0.1)
    assert list(tmp_path.iterdir()) == []


def test_fault_free_disk_below_min_free_refuses_before_creating_files(fp32_model, tmp_path, monkeypatch):
    monkeypatch.setattr(v2, "_available_disk_bytes", lambda path: 3 * (1 << 30))
    with pytest.raises(MemoryError, match="NVMe disk insufficient"):
        step(fp32_model, revolve_slots=6, nvme_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []
