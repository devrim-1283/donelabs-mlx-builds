"""Rewrite a Qwen4 MLX build (mlx-lm layout) into oMLX's runtime layout and add the MTP head.

oMLX binds the Qwen4 MTP head only for runtime-layout checkpoints (language_model.model.*,
n-gram tables as `split_ngram_parts` even shards). This uses oMLX's own _from_mlx_lm_layout,
so renames, inject-row splits and norm recentering match its loader exactly, then reshards the
n-gram tables (bf16 or quantized) and adds Qwen's MTP head.

The jundot mlx-lm Qwen4 port reads this layout too (it folds the norms back and drops `mtp.*`),
so one checkpoint serves both runtimes.

Run it with oMLX's Python (it imports omlx and its vendored mlx_vlm):

    to_runtime_layout_mtp.py BUILD MTP_SRC OUT [--quantize-mtp]

--quantize-mtp quantizes the MTP head with the build's own bits and group size, keeping the
same modules in bf16 as convert_qwen4.py --protect core. Without it the head stays bf16.
"""
import argparse
import glob
import json
import os
import re
import shutil

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

PROTECT = ("hyper_connection", "in_proj_a", "in_proj_b", "shared_expert_gate", "indexer")
NGRAM = re.compile(r"^(.*\.ngram_embedding)\.shards\.(\d+)\.(weight|scales|biases)$")
SHARD_BYTES = 5 * 2**30


def runtime_model(build, mtp_src):
    """oMLX's Qwen4 model object for this build, with the MTP module.

    oMLX builds the MTP module only when the checkpoint it inspects carries MTP tensors, so the
    MTP runtime is configured from the MTP source, not from the build.
    """
    configure_qwen4_exp_runtime(build)
    from mlx_vlm.models.qwen4_exp.language import configure_mtp_runtime
    from mlx_vlm.utils import get_model_and_args, load_config

    if not configure_mtp_runtime(mtp_src, enabled=True).enabled:
        raise SystemExit(f"no MTP tensors in {mtp_src}")

    cfg = load_config(build)
    mod, _ = get_model_and_args(cfg)
    mc = mod.ModelConfig.from_dict(cfg)
    mc.text_config = mod.TextConfig.from_dict(cfg["text_config"])
    mc.vision_config = mod.VisionConfig.from_dict(cfg["vision_config"]) if cfg.get("vision_config") else None
    return mod.Model(mc), cfg


def read_weights(build, model):
    from mlx_vlm.models.qwen4_exp.qwen4_exp import _from_mlx_lm_layout

    weights = {}
    for shard in sorted(glob.glob(os.path.join(build, "model-*.safetensors"))):
        weights.update(mx.load(shard))
    return _from_mlx_lm_layout(model, weights)


def split_rows(table, parts):
    base, extra = divmod(table.shape[0], parts)
    out, start = [], 0
    for i in range(parts):
        size = base + (1 if i < extra else 0)
        out.append(table[start:start + size])
        start += size
    return out


def reshard_ngram_tables(weights, text_cfg):
    """One table per head (mlx-lm) to the concatenated table, padded to the divisor and split into
    `split_ngram_parts` even shards. Scales and biases of a quantized table follow the same rows."""
    parts, divisor = text_cfg["split_ngram_parts"], text_cfg["make_ngram_vocab_size_divisible_by"]
    groups = {}
    for key in weights:
        match = NGRAM.match(key)
        if match:
            groups.setdefault((match[1], match[3]), []).append(int(match[2]))
    for (prefix, name), indices in groups.items():
        table = mx.concatenate([weights.pop(f"{prefix}.shards.{i}.{name}") for i in sorted(indices)])
        rows = -(-table.shape[0] // divisor) * divisor
        pad = mx.zeros((rows - table.shape[0], *table.shape[1:]), table.dtype)
        for i, shard in enumerate(split_rows(mx.concatenate([table, pad]), parts)):
            weights[f"{prefix}.shards.{i}.{name}"] = shard
    return len({prefix for prefix, _ in groups})


def raw_mtp(mtp_src):
    src_map = json.load(open(os.path.join(mtp_src, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for shard in sorted({f for k, f in src_map.items() if k.startswith("mtp.")}):
        out.update({k: v for k, v in mx.load(os.path.join(mtp_src, shard)).items() if k.startswith("mtp.")})
    return out


def quantized_mtp(model, raw, quantization):
    """Sanitize the raw head the way oMLX does, load it, quantize it, return runtime-named tensors."""
    clean = {k: v for k, v in model.sanitize(dict(raw)).items() if k.startswith("mtp.")}
    model.mtp.load_weights([(k[len("mtp."):], v) for k, v in clean.items()], strict=True)
    group = quantization["group_size"]

    def predicate(path, module):
        if any(p in path for p in PROTECT) or not hasattr(module, "to_quantized"):
            return False
        return module.weight.shape[-1] % group == 0

    nn.quantize(model.mtp, group_size=group, bits=quantization["bits"],
                mode=quantization.get("mode", "affine"), class_predicate=predicate)
    return {f"mtp.{k}": v for k, v in tree_flatten(model.mtp.parameters())}


def write_checkpoint(build, out, weights):
    os.makedirs(out)
    for name in os.listdir(build):
        if not name.startswith(".") and not name.endswith(".safetensors") and name != "model.safetensors.index.json":
            shutil.copy2(os.path.join(build, name), os.path.join(out, name))
    shards, cur, size = [], {}, 0
    for key in sorted(weights):
        cur[key] = weights[key]
        size += weights[key].nbytes
        if size >= SHARD_BYTES:
            shards.append(cur)
            cur, size = {}, 0
    shards.append(cur)
    weight_map = {}
    for i, shard in enumerate(shards, 1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(os.path.join(out, name), shard, metadata={"format": "mlx"})
        weight_map.update({k: name for k in shard})
    total = sum(v.nbytes for v in weights.values())
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
    return total, len(shards)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build")
    ap.add_argument("mtp_src")
    ap.add_argument("out")
    ap.add_argument("--quantize-mtp", action="store_true")
    a = ap.parse_args()
    # Conversion is copying and slicing; on the CPU it never competes with a model being served.
    mx.set_default_device(mx.cpu)
    build, mtp_src, out = (os.path.abspath(os.path.expanduser(p)) for p in (a.build, a.mtp_src, a.out))
    model, cfg = runtime_model(build, mtp_src)
    weights = read_weights(build, model)
    print("resharded", reshard_ngram_tables(weights, cfg["text_config"]), "n-gram tables", flush=True)
    head = raw_mtp(mtp_src)
    quantization = cfg.get("quantization")
    if a.quantize_mtp and quantization:
        head = quantized_mtp(model, head, quantization)
    weights.update(head)
    total, shards = write_checkpoint(build, out, weights)
    print(f"{len(weights)} tensors ({len(head)} MTP), {total / 2**30:.1f} GiB, {shards} shards")


if __name__ == "__main__":
    main()
