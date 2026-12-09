"""Self-check for kimi_dspark on a tiny random Kimi K3.1: a rejected verify rolls back exactly.

Run with oMLX's interpreter: /opt/homebrew/opt/omlx/libexec/bin/python3.11 check_kimi_dspark.py [draft_dir]
"""
import json
import os
import sys

import mlx.core as mx

import kimi_dspark
from mlx_vlm.speculative.drafters.dspark.config import DSparkConfig
from omlx.patches.kimi_k31 import model as kimi_k31

TEXT = {
    "model_type": "kimi_linear", "vocab_size": 64, "hidden_size": 64, "num_hidden_layers": 4,
    "num_attention_heads": 4, "num_key_value_heads": 4, "intermediate_size": 128,
    "attn_res_block_size": 2, "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
    "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8,
    "v_head_dim": 16, "mla_use_output_gate": True,
    "linear_attn_config": {"kda_layers": [1, 2, 3], "full_attn_layers": [4], "head_dim": 16,
                           "num_heads": 4, "short_conv_kernel_size": 4, "use_full_rank_gate": True,
                           "gate_lower_bound": -5.0},
    "dsa_config": {"dsa_layers": [4], "index_topk": 8, "index_head_dim": 16, "index_num_heads": 2,
                   "index_rope_dim": 0, "index_k_norm_type": "layernorm", "index_topk_freq": 1,
                   "index_skip_topk_offset": 1},
}


def fresh_cache(model):
    cache = model.make_cache()
    for c in cache:
        if hasattr(c, "left_padding"):
            c.left_padding = mx.array([0])
    return cache


def check_rollback(model, accepted):
    prompt, verify, after = mx.array([[3, 9, 4, 1, 7]]), mx.array([[5, 2, 8, 6, 11, 12, 13, 14]]), mx.array([[21]])
    cache = fresh_cache(model)
    model(prompt, cache)
    out = model(verify, cache=cache, return_hidden=True, n_confirmed=1, capture_layer_ids=[0, 2])
    assert len(out.hidden_states) == 3 and out.hidden_states[0].shape == (1, 8, 64)
    assert model.language_model.mtp_partial_rollback(cache, accepted, 7)
    got = model(after, cache)
    ref_cache = fresh_cache(model)
    model(prompt, ref_cache)
    model(verify[:, : accepted + 1], ref_cache)
    want = model(after, ref_cache)
    assert mx.allclose(got, want, atol=1e-4).item(), f"accepted={accepted}: {mx.abs(got - want).max()}"


def check_layer_shift(draft_dir):
    with open(os.path.join(draft_dir, "config.json")) as f:
        config = DSparkConfig.from_dict(json.load(f))
    assert config.target_layer_ids == [75, 79, 83, 87, 91], config.target_layer_ids


def main():
    mx.random.seed(0)
    model = kimi_k31.Model(kimi_k31.ModelArgs.from_dict({"model_type": "kimi_k31", "text_config": TEXT}))
    for accepted in (0, 3, 6):
        check_rollback(model, accepted)
    if len(sys.argv) > 1:
        check_layer_shift(sys.argv[1])
    assert "kimi_k31" in kimi_dspark.model_loading._DFLASH_BATCHED_MODEL_TYPES["batched"]
    print("kimi_dspark: ok")


if __name__ == "__main__":
    main()
