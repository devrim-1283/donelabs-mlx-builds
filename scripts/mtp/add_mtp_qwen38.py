"""Add Qwen's MTP head to a converted Qwen3.8 (qwen3_5) MLX build.

mlx-lm's converter drops the `mtp.*` tensors. oMLX's Lightning MTP patch for qwen3_5 loads them from
`language_model.mtp.*` and, for an already converted checkpoint, takes every norm as stored, so the raw
zero-centred MTP norms are written as `1 + w` here, the MLX convention the backbone already uses.
Stock mlx-lm and mlx-vlm drop `mtp.*` in `sanitize`, so the build still loads there unchanged.

The output directory hard-links the build's files and adds one shard, `model-mtp.safetensors`; only that
shard and the index differ from the published build.

    add_mtp_qwen38.py BUILD MTP_SRC OUT [--quantize-mtp]

--quantize-mtp quantizes the head's linear layers with the build's bits and group size (`mtp.fc` stays
bf16, as oMLX's own quant predicate keeps it).
"""
import argparse
import json
import os
import shutil

import mlx.core as mx

NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight", ".q_norm.weight", ".k_norm.weight",
         ".pre_fc_norm_hidden.weight", ".pre_fc_norm_embedding.weight", "mtp.norm.weight")
SHARD = "model-mtp.safetensors"


def head_tensors(mtp_src):
    src_map = json.load(open(os.path.join(mtp_src, "model.safetensors.index.json")))["weight_map"]
    raw = {}
    for shard in sorted({f for k, f in src_map.items() if k.startswith("mtp.")}):
        raw.update({k: v for k, v in mx.load(os.path.join(mtp_src, shard)).items() if k.startswith("mtp.")})
    out = {}
    for key, value in raw.items():
        if value.ndim == 1 and key.endswith(NORMS):
            value = (value.astype(mx.float32) + 1.0).astype(value.dtype)
        out["language_model." + key] = value
    return out


def quantize_head(tensors, quantization):
    group, bits = quantization["group_size"], quantization["bits"]
    out = {}
    for key, value in tensors.items():
        linear = value.ndim == 2 and key.endswith(".weight") and not key.endswith("mtp.fc.weight")
        if not linear or value.shape[-1] % group:
            out[key] = value
            continue
        w, scales, biases = mx.quantize(value, group_size=group, bits=bits)
        stem = key[: -len("weight")]
        out.update({stem + "weight": w, stem + "scales": scales, stem + "biases": biases})
    return out


def link_build(build, out):
    os.makedirs(out)
    for name in os.listdir(build):
        if name.startswith(".") or name == "model.safetensors.index.json":
            continue
        src, dst = os.path.join(build, name), os.path.join(out, name)
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            os.link(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build")
    ap.add_argument("mtp_src")
    ap.add_argument("out")
    ap.add_argument("--quantize-mtp", action="store_true")
    a = ap.parse_args()
    mx.set_default_device(mx.cpu)
    build, mtp_src, out = (os.path.abspath(os.path.expanduser(p)) for p in (a.build, a.mtp_src, a.out))
    config = json.load(open(os.path.join(build, "config.json")))
    if not (config.get("text_config") or config).get("mtp_num_hidden_layers"):
        raise SystemExit("config declares no MTP layers")
    head = head_tensors(mtp_src)
    if a.quantize_mtp and config.get("quantization"):
        head = quantize_head(head, config["quantization"])
    link_build(build, out)
    mx.save_safetensors(os.path.join(out, SHARD), head, metadata={"format": "mlx"})
    index = json.load(open(os.path.join(build, "model.safetensors.index.json")))
    index["weight_map"].update({k: SHARD for k in head})
    index.setdefault("metadata", {})["total_size"] = index["metadata"].get("total_size", 0) + sum(
        v.nbytes for v in head.values())
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)
    print(f"{len(head)} MTP tensors, {sum(v.nbytes for v in head.values()) / 2**30:.2f} GiB -> {out}")


if __name__ == "__main__":
    main()
