"""bf16 gradient forensics on a tiny sandwich-norm, gated-attention decoder (4 layers: 3 sliding RoPE, 1 full NoPE).

    python benchmarks/bf16_parity.py --out benchmarks/bf16_parity.json

Needs a transformers build that ships MuseGlimmerForConditionalGeneration. Compares, per sequence length:
  truth  = stock autograd in float32 on the same (bf16-rounded) weights
  stock  = stock autograd in bf16
  osmose = osmose in bf16, tiled (512-row tiles, 2-head chunks) and untiled (one tile, whole GQA group)
and probes the cause of any gap: per-layer forward bit equality and GEMM row invariance across tile heights.
"""

from __future__ import annotations

import argparse
import copy
import json

import torch
import torch.nn.functional as F

import osmose
from osmose import tiled

TILE, Q_CHUNK = 512, 2


def build(dtype, qk_scale_factor=3.87):
    from peft import LoraConfig, get_peft_model
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    torch.manual_seed(77)
    cfg = MuseGlimmerConfig(
        text_config={
            "vocab_size": 4096, "hidden_size": 256, "intermediate_size": 768, "num_hidden_layers": 4,
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64, "sliding_window": 128,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"], "layer_rope_theta": [500000.0] * 3 + [0.0],
            "qk_scale_factor": qk_scale_factor, "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
            "tie_word_embeddings": False, "bos_token_id": None, "eos_token_id": None, "pad_token_id": None,
        },
        vision_config={"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
                       "layer_types": ["window_attention", "full_attention"]},
        out_hidden_size=256, projector_hidden_size=128,
    )
    base = MuseGlimmerForConditionalGeneration(cfg).to(device="cuda", dtype=dtype)
    base.config.text_config._attn_implementation = "sdpa"
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))")
    model = get_peft_model(base, lora)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.02)
    return model.eval()


def grads(model):
    return {n: p.grad.detach().double().cpu().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def compare(a: dict, b: dict) -> dict:
    keys = sorted(b)
    x, y = (torch.cat([d[k].reshape(-1) for k in keys]) for d in (a, b))
    return {"global_cos": F.cosine_similarity(x[None], y[None]).item(), "max_abs": (x - y).abs().max().item(),
            "rel_l2": ((x - y).norm() / y.norm()).item(), "num_tensors": len(keys)}


def stock(model, ids, labels):
    model.zero_grad(set_to_none=True)
    model(input_ids=ids, labels=labels, use_cache=False).loss.backward()
    return grads(model)


def engine(model, ids, labels, tile, q):
    model.zero_grad(set_to_none=True)
    tiled.run_tiled_streamed_fwd_bwd(model, ids, labels, tile_size=tile, head_tile_size=max(1, tile // 2), q_heads_per_chunk=q,
                                     checkpoint_stride=4, attn_backend="sdpa_flash" if next(model.parameters()).dtype == torch.bfloat16 else "sdpa_eager")
    return grads(model)


def batch(S):
    torch.manual_seed(200 + S)
    ids = torch.randint(10, 4000, (1, S), device="cuda")
    labels = ids.clone()
    labels[:, : S // 8] = -100
    return ids, labels


@torch.no_grad()
def layer_bit_equality(model, ids, tile, q) -> list[int]:
    """Per layer: elements of the layer output that differ from stock when the layer gets stock's own input."""
    ad = osmose.adapt_hf_model(model)
    io = {}
    hooks = [L.register_forward_hook(lambda m, a, kw, out, i=i: io.__setitem__(i, (kw.get("hidden_states", a[0] if a else None), out)), with_kwargs=True)
             for i, L in enumerate(model.base_model.model.model.language_model.layers)]
    model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    diffs = []
    for i, la in enumerate(ad.layers):
        x, ref = io[i]
        y = tiled.tiled_mlp_forward(la, tiled.tiled_attn_forward(la, ad.rotary_emb, x, tile, q, "sdpa_flash"), tile)
        diffs.append(int((y != ref).sum().item()))
    return diffs


@torch.no_grad()
def gemm_row_invariance(model, S) -> dict:
    """Rows [0, 256) of one bf16 GEMM computed inside an M-row call, for several M: are they bit-identical?"""
    ad = osmose.adapt_hf_model(model)
    la = ad.layers[0]
    ids, _ = batch(S)
    h = la.input_layernorm(ad.embed_tokens(ids))
    w = la.attn.q_proj.base_layer.weight
    ref = F.linear(h[:, :256], w)
    return {str(M): int((F.linear(h[:, :M], w)[:, :256] != ref).sum().item()) for M in (256, 512, 1024, 2048) if M <= S}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048])
    args = ap.parse_args()

    out = {"schema": "osmose_bf16_parity_v1", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "model": "tiny sandwich-norm gated-attention decoder, 4 layers (3 sliding RoPE + 1 full NoPE), LoRA r8 on 56 tensors",
           "osmose_tiled": {"tile_size": TILE, "q_heads_per_chunk": Q_CHUNK}, "lengths": {}}
    bf = build(torch.bfloat16)
    f32 = copy.deepcopy(bf).float()
    for S in args.lengths:
        ids, labels = batch(S)
        truth = stock(f32, ids, labels)
        ref = stock(bf, ids, labels)
        eng_f32 = engine(f32, ids, labels, TILE, Q_CHUNK)
        tiled_g = engine(bf, ids, labels, TILE, Q_CHUNK)
        untiled_g = engine(bf, ids, labels, S, 4)
        row = {
            "fp32_osmose_vs_stock": compare(eng_f32, truth),
            "bf16_stock_vs_fp32": compare(ref, truth),
            "bf16_osmose_tiled_vs_bf16_stock": compare(tiled_g, ref),
            "bf16_osmose_tiled_vs_fp32": compare(tiled_g, truth),
            "bf16_osmose_untiled_vs_bf16_stock": compare(untiled_g, ref),
            "bf16_osmose_untiled_vs_fp32": compare(untiled_g, truth),
            "layer_output_elements_differing_tiled": layer_bit_equality(bf, ids, TILE, Q_CHUNK),
            "layer_output_elements_differing_untiled": layer_bit_equality(bf, ids, S, 4),
            "layer_output_elements": S * 256,
            "gemm_rows_0_255_differing_by_call_height": gemm_row_invariance(bf, S),
        }
        e_stock = row["bf16_stock_vs_fp32"]["rel_l2"]
        row["gates"] = {
            "fp32_max_abs_below_1e-6": row["fp32_osmose_vs_stock"]["max_abs"] < 1e-6,
            "untiled_bf16_bit_identical_forward": not any(row["layer_output_elements_differing_untiled"]),
            "untiled_bf16_cos_vs_stock_above_0.9995": row["bf16_osmose_untiled_vs_bf16_stock"]["global_cos"] > 0.9995,
            # FlashAttention's test rule: the low-precision kernel's error against a float32 reference may be at most
            # twice the error of the stock low-precision implementation against that same reference.
            "tiled_bf16_error_within_2x_stock_error": row["bf16_osmose_tiled_vs_fp32"]["rel_l2"] <= 2 * e_stock,
        }
        out["lengths"][str(S)] = row
        print(S, json.dumps(row), flush=True)
        torch.cuda.empty_cache()

    # Control: the same model with qk_scale_factor 1.0 (softer attention) to show how much of the gap is the toy's conditioning.
    soft = build(torch.bfloat16, qk_scale_factor=1.0)
    soft32 = copy.deepcopy(soft).float()
    S = max(args.lengths)
    ids, labels = batch(S)
    t, r = stock(soft32, ids, labels), stock(soft, ids, labels)
    out["control_qk_scale_1"] = {"seq_len": S, "bf16_stock_vs_fp32": compare(r, t),
                                 "bf16_osmose_tiled_vs_bf16_stock": compare(engine(soft, ids, labels, TILE, Q_CHUNK), r)}
    out["passed"] = all(all(v["gates"].values()) for v in out["lengths"].values())
    print(json.dumps(out["control_qk_scale_1"]), "passed", out["passed"])
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
