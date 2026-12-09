"""Add Thinking Machines' DSpark drafter (mtp.safetensors) to an Inkling 2 MLX build, for oMLX.

    python3 build/mtp/add_dspark_inkling.py BUILD DRAFTER_DIR OUT

oMLX drafts with `mtp.safetensors` when config.json carries the drafter's mtp_config (our builds do; the script
refuses a mismatch). Its Inkling 2 loader picks each layer's routed-expert carrier from runtime-named keys,
`model.layers.N.mlp.experts.w13` and `.w2`, and falls back to NVFP4 without them, so our 8-bit affine down
projections fail to load. The script writes those keys from the build's own tensors: w13 is NVFP4
where the release kept a global scale and MXFP8 elsewhere, w2 is whatever the build stores for down_proj.
Weight shards are hard links; the other files are copies, so the new config and card never touch BUILD.
"""
import json
import os
import shutil
import sys

NVFP4 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
MXFP8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
LAYER = "model.language_model.layers.{}.mlp.experts.{}"


def expert_specs(config, weight_map):
    """Runtime carrier specs for every layer's (w13, w2), from the tensors the build holds."""
    quant, specs = config["quantization"], {}
    default = {k: quant[k] for k in ("group_size", "bits", "mode")}
    for i in range(config["text_config"]["num_hidden_layers"]):
        nvfp4 = LAYER.format(i, "gate_up_proj.global_scale") in weight_map
        specs[f"model.layers.{i}.mlp.experts.w13"] = dict(NVFP4 if nvfp4 else MXFP8)
        specs[f"model.layers.{i}.mlp.experts.w2"] = dict(quant.get(LAYER.format(i, "down_proj"), default))
    return specs


def copy_build(build, out):
    os.makedirs(out)
    for name in os.listdir(build):
        src, dst = os.path.join(build, name), os.path.join(out, name)
        if name.startswith("."):
            continue
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        elif name.endswith(".safetensors"):
            os.link(src, dst)
        else:
            shutil.copy2(src, dst)


def main(build, drafter, out):
    with open(os.path.join(build, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(drafter, "config.json")) as f:
        if not config.get("mtp_config") or config["mtp_config"] != json.load(f).get("mtp_config"):
            sys.exit("mtp_config of the build does not match the drafter")
    with open(os.path.join(build, "model.safetensors.index.json")) as f:
        specs = expert_specs(config, json.load(f)["weight_map"])
    copy_build(build, out)
    for key in ("quantization", "quantization_config"):
        config[key].update(specs)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    shutil.copy2(os.path.join(drafter, "mtp.safetensors"), os.path.join(out, "mtp.safetensors"))
    print(f"drafter added: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
