#!/usr/bin/env python3
"""Convert Qwen4-35B-A3B to MLX with sensitive modules kept out of low-bit quantization.

Uniform 4-bit costs a third of the model's perplexity on this architecture. The
damage sits in small modules that save almost nothing when quantized: the
hyper-connection mixers (they blend the four residual streams), the delta-rule
gates, the shared-expert gate and the sparse-attention indexer. This keeps them in
bf16 and quantizes everything else. The big tensors (routed experts, projections)
get the requested bits.

    python convert_qwen4.py SRC OUT --bits 4 --protect core
    python convert_qwen4.py SRC OUT --bits 4 --protect core --high 8

  --protect none   uniform (what mlx_lm.convert does)
  --protect hc     hyper-connection mixers only
  --protect hcv    hc + the vision tower (use for VL builds at 4-bit)
  --protect core   hc + in_proj_a/b + shared_expert_gate + indexer
  --high N         give embeddings and lm_head N bits (--high-scope full adds the n-gram path)
"""
import argparse

PROTECT = {
    "none": (),
    "hc": ("hyper_connection",),
    "hcv": ("hyper_connection", "vision_tower"),
    "core": ("hyper_connection", "in_proj_a", "in_proj_b", "shared_expert_gate", "indexer"),
}
HIGH = {"lite": ("embed_tokens", "lm_head"),
        "full": ("embed_tokens", "lm_head", "ple.", "ngram_embedding")}


def build_predicate(bits, group, protect, high, scope):
    keep = PROTECT[protect]
    boost = HIGH[scope]

    def predicate(path, module):
        if any(k in path for k in keep):
            return False
        if high and any(k in path for k in boost):
            return {"group_size": group, "bits": high, "mode": "affine"}
        return {"group_size": group, "bits": bits, "mode": "affine"}

    return predicate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--protect", choices=list(PROTECT), default="core")
    ap.add_argument("--high", type=int, default=0)
    ap.add_argument("--high-scope", choices=list(HIGH), default="lite")
    a = ap.parse_args()
    from mlx_lm.convert import convert
    convert(a.src, a.out, quantize=True, q_bits=a.bits, q_group_size=a.group,
            quant_predicate=build_predicate(a.bits, a.group, a.protect, a.high, a.high_scope),
            trust_remote_code=True)


if __name__ == "__main__":
    main()
