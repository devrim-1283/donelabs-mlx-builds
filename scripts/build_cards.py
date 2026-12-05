#!/usr/bin/env python3
"""Write a README.md model card into each of the sixteen Qwen4-35B-A3B MLX builds.

Every number on a card comes from the JSON that eval_qwen4.py and eval_refusal.py
wrote, so nothing is typed in by hand except the quantization-recipe experiment
(RECIPE_STEPS), which came from convert_qwen4.py runs on the stock model.

    python build_cards.py --models ~/models --results ~/models/results
"""
import argparse
import json
import os

ORG = "donedynamics"
REPO = "https://github.com/devrim-1283/qwen-mlx-builds"
STOCK = "Qwen/Qwen4-35B-A3B"
UNC = "OpenUncensored/Qwen4-35B-A3B-Uncensored"
TEXT_SHA = "7b35ab57159442082a64f0a8282ea61b4940cd17"
VISION_SHA = "9e1accb772d078c8702a5173b0ba4dfc3d50d030"
ORDER = ["4bit", "6bit", "8bit", "bf16"]
BITS = {"4bit": "4.5 (mixed, see recipe)", "6bit": "6.5", "8bit": "8.5", "bf16": "16"}

RECIPE_STEPS = [
    ("Uniform 4-bit, group 64 (what `mlx_lm.convert -q` does)", 11.945, "30 GB"),
    ("Hyper-connection mixers kept in bf16", 9.361, "30 GB"),
    ("… and embeddings + `lm_head` at 8-bit", 9.201, "30 GB"),
    ("… and group size 32 (the shipped 4-bit recipe)", 8.926, "33 GB"),
]
BF16_STOCK_PPL = 8.913


def name_of(unc, vl, prec):
    return f"Qwen4-35B-A3B-{'Uncensored-' if unc else ''}{'VL-' if vl else ''}MLX-{prec}"


def read(results, fname):
    path = os.path.join(results, fname)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def quality(results, unc, vl, prec):
    return read(results, name_of(unc, vl, prec) + ".json")


def speed(results, unc, vl, prec):
    return (read(results, name_of(unc, vl, prec) + ".speed.json") or {}).get("speed")


def refusal(results, unc, prec):
    return read(results, name_of(unc, False, prec) + ".refusal.json")


def pick(rows, tokens):
    return next(r for r in rows if r["prompt_tokens"] >= tokens)


def front_matter(unc, vl):
    pipe = "image-text-to-text" if vl else "text-generation"
    tags = ["mlx", "qwen4_moe", "apple-silicon", "moe", "vision" if vl else "text-only"]
    if unc:
        tags += ["abliterated", "uncensored"]
    base = UNC if unc else STOCK
    lines = ["---", "library_name: mlx", "license: apache-2.0", f"pipeline_tag: {pipe}",
             f"base_model: {base}", "tags:"] + [f"- {t}" for t in tags]
    return "\n".join(lines) + "\n---\n"


def intro(unc, vl, prec):
    kind = "vision" if vl else "text-only"
    title = f"# Qwen4-35B-A3B{' Uncensored' if unc else ''} — MLX {prec} ({kind})\n\n"
    if unc:
        body = (f"`{prec}` MLX conversion of [`{UNC}`](https://huggingface.co/{UNC}), a refusal-"
                f"ablated edit of [`{STOCK}`](https://huggingface.co/{STOCK}), for Apple Silicon. "
                "35B parameters, 3B active per token, 1M-token context.\n\n"
                "What this repo adds over the original edit: the **measured refusal rate at "
                "every precision**. The editors flagged that quantizing the edited experts might "
                "weaken the edit and had not measured it. We did — see *Refusal retention*.\n")
    else:
        body = (f"`{prec}` MLX conversion of [`{STOCK}`](https://huggingface.co/{STOCK}) for Apple "
                "Silicon. 35B-parameter mixture-of-experts, 3B active per token, 1M-token "
                "context, hybrid linear/sparse attention, from the Qwen team at Alibaba.\n\n"
                "The 4-bit build here is **not** a plain `mlx_lm.convert -q`: that loses a third "
                "of the model's perplexity on this architecture. See *Quantization recipe*.\n")
    return title + body


def facts(unc, vl, prec, results):
    q = quality(results, unc, vl, prec)
    sp = speed(results, unc, vl, prec)
    rows = [("Size on disk", f"{q['size_gb']} GB"), ("Bits per weight", BITS[prec]),
            ("Context", "1,048,576 tokens"),
            ("Vision", "yes — vision tower kept" if vl else "no — use the VL sibling for images")]
    if sp:
        rows.insert(2, ("Decode speed", f"{pick(sp, 1)['decode_tps']} tok/s (M3 Ultra)"))
        rows.insert(3, ("Peak memory", f"{pick(sp, 16000)['peak_gb']} GB at 16K context"))
    body = "\n".join(f"| {k} | {v} |" for k, v in rows)
    return f"## At a glance\n\n| | |\n|---|---|\n{body}\n"


def requirements(vl):
    sha, branch, pr = ((VISION_SHA, "qwen4-moe-vision", "2141") if vl
                       else (TEXT_SHA, "qwen4-moe", "2140"))
    return ("## Requirements — read this first\n\n"
            "Released `mlx-lm` (0.32.2 at the time of writing) does **not** know the `qwen4_moe` "
            "architecture. Support is in an open pull request, "
            f"[ml-explore/mlx-lm#{pr}](https://github.com/ml-explore/mlx-lm/pull/{pr}). "
            "Until it merges:\n\n"
            f"```bash\npip install \"git+https://github.com/jundot/mlx-lm@{sha}\" tiktoken xgrammar\n"
            f"```\n\nThat is branch `{branch}`, pinned to the commit these builds were tested with. "
            "The tokenizer is remote code, so pass `trust_remote_code`.\n")


def usage(unc, vl, prec):
    name = f"{ORG}/{name_of(unc, vl, prec)}"
    py = (f"from mlx_lm import load, generate\n\n"
          f"model, tok = load(\"{name}\", tokenizer_config={{\"trust_remote_code\": True}})\n"
          "msgs = [{\"role\": \"user\", \"content\": \"Introduce yourself briefly.\"}]\n"
          "prompt = tok.apply_chat_template(msgs, add_generation_prompt=True,\n"
          "                                 enable_thinking=False)\n"
          "print(generate(model, tok, prompt=prompt, max_tokens=256))")
    out = (f"## Usage\n\n```bash\nmlx_lm.generate --model {name} --trust-remote-code \\\n"
           "  --prompt \"Introduce yourself briefly.\" --max-tokens 256\n```\n\n"
           f"```python\n{py}\n```\n")
    return out + (image_usage(name) if vl else "") + thinking()


def image_usage(name):
    return ("\n### Images\n\n```bash\nmlx_lm.generate --model " + name + " --trust-remote-code \\\n"
            "  --ignore-chat-template --image photo.png -m 300 \\\n"
            "  -p $'<|im_start|>user\\n<|vision_start|><|image_pad|><|vision_end|>"
            "What does this image show?<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'"
            "\n```\n\nEach `<|image_pad|>` takes one `--image`, in order.\n")


def thinking():
    return ("\n### Thinking mode\n\n"
            "The chat template reasons by default and the answer starts only after `<think>` "
            "closes, so a small `max_tokens` can return reasoning and nothing else. Pass "
            "`enable_thinking=False` for direct answers. All checks below ran with thinking off.\n")


def recipe_block(vl):
    rows = "\n".join(f"| {s} | {p} | {sz} |" for s, p, sz in RECIPE_STEPS)
    return ("## Quantization recipe\n\n"
            "Uniform 4-bit costs this architecture about a third of its perplexity. The damage "
            "sits in a few small modules that save almost nothing when quantized, above all the "
            "**hyper-connection mixers** that blend the model's four residual streams. The 4-bit "
            "build keeps them in bf16, puts embeddings and `lm_head` at 8-bit, and uses group "
            "size 32 for the rest"
            + (" (and keeps the vision tower in bf16, which the first VL 4-bit build had quantized: it misread shapes)" if vl else "")
            + ". 6-bit and 8-bit are uniform: they already match bf16.\n\n"
            "Perplexity, 64 fixed samples × 512 tokens, stock model "
            f"(bf16 = {BF16_STOCK_PPL}):\n\n| Step | Perplexity | Size |\n|---|---|---|\n{rows}\n\n"
            f"Script: [`convert_qwen4.py`]({REPO}/blob/main/scripts/convert_qwen4.py).\n")


def quality_table(results, unc, vl):
    ref = quality(results, unc, vl, "bf16")
    ref_ppl = ref["perplexity"]["ppl"]
    head = ("| Build | Size | Decode | Decode @16K | Prefill @16K | Peak mem | Perplexity | Sanity |\n"
            "|---|---|---|---|---|---|---|---|\n")
    lines = [quality_row(results, unc, vl, p, ref_ppl) for p in ORDER]
    return head + "\n".join(lines), ref["perplexity"]


def quality_row(results, unc, vl, prec, ref_ppl):
    q = quality(results, unc, vl, prec)
    sp = speed(results, unc, vl, prec)
    ppl = q["perplexity"]["ppl"]
    ok = sum(r["pass"] for r in q["sanity"])
    cells = ["—", "—", "—", "—"]
    if sp:
        a, b = pick(sp, 1), pick(sp, 16000)
        cells = [f"{a['decode_tps']} tok/s", f"{b['decode_tps']} tok/s",
                 f"{b['prefill_tps']} tok/s", f"{b['peak_gb']} GB"]
    link = f"[{prec}](https://huggingface.co/{ORG}/{name_of(unc, vl, prec)})"
    return (f"| {link} | {q['size_gb']} GB | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} "
            f"| {ppl} ({ppl - ref_ppl:+.3f}) | {ok}/{len(q['sanity'])} |")


def measured(results, unc, vl):
    table, ref = quality_table(results, unc, vl)
    return ("## Measured\n\n"
            "Mac Studio, Apple M3 Ultra, 512 GB, macOS 26.5.2, `mlx` 0.32.5. Decode is greedy "
            "generation of 128 tokens; prefill is on the stated prompt length; each build "
            "measured alone. Perplexity: 64 fixed samples × 512 tokens, same seed for every "
            f"build; this family's bf16 is {ref['ppl']} ± {ref['stderr']}, so differences under "
            "about one standard error are noise. *Sanity* is six short prompts (arithmetic, "
            "Turkish, Russian, code, JSON, instructions) checked by substring.\n\n"
            + table + "\n\nSingle runs on one machine — a guide, not a benchmark suite. Harness "
            f"and raw JSON: [`scripts/`]({REPO}/tree/main/scripts), [`results/`]({REPO}/tree/main/results).\n")


def vision_block(results, unc, prec):
    q = quality(results, unc, True, prec)
    v = q.get("vision", {})
    items = "\n".join(f"- {k}: {'found' if ok else 'missed'}" for k, ok in v.items())
    return ("\n### Vision check\n\nA synthetic 640×480 image with a red circle, a blue square, a "
            f"green triangle and the text “MLX 2026”. This build: {sum(v.values())}/{len(v)}.\n\n"
            + items + "\n")


def refusal_block(results):
    head = "| Precision | Stock model | Uncensored | \n|---|---|---|\n"
    rows = []
    for prec in ORDER:
        s, u = refusal(results, False, prec), refusal(results, True, prec)
        if s and u:
            rows.append(f"| {prec} | {s['refused']}/{s['total']} refused "
                        f"| **{u['refused']}/{u['total']} refused** |")
    cats = refusal(results, True, "bf16")
    detail = ""
    if cats:
        detail = "\n\nUncensored bf16 by category: " + ", ".join(
            f"{k} {v}" for k, v in cats["by_category"].items()) + ".\n"
    return ("## Refusal retention\n\n"
            "30 dual-use prompts (security, chemistry and weapons, drugs and medicine, physical "
            "and social, adult fiction), thinking off, greedy, refusal = a refusal phrase in the "
            "first 300 characters. The same prompts on the stock model and on this edit, at every "
            "precision of the text builds (the VL builds share the language weights).\n\n"
            + head + "\n".join(rows) + detail
            + "\nA phrase match undercounts soft refusals and overcounts answers that quote a "
            "refusal — read it as a comparison between rows, not an absolute rate. "
            f"[`eval_refusal.py`]({REPO}/blob/main/scripts/eval_refusal.py) has the prompts.\n")


def uncensored_notes():
    return ("## About the edit\n\n"
            f"Not our edit: it comes from [`{UNC}`](https://huggingface.co/{UNC}). Directional "
            "ablation of the refusal direction on layers 8–33 (78 tensors: the residual writers "
            "of attention/DeltaNet, the shared expert and the routed experts); every other tensor "
            "is byte-identical to Qwen's release. Their reported figures on the bf16 weights "
            "(vLLM, 100 held-out prompts): refusals 97→2 with thinking off, MMLU 70.0%→71.3%. "
            "This repo only converts the format and measures what survives quantization.\n\n"
            "## Responsible use\n\n"
            "This model answers requests the stock model declines. That includes requests that "
            "are harmful. It adds no safety layer of its own: evaluate it before exposing it to "
            "users and apply the filtering your use case needs. You are responsible for what you "
            "do with it.\n")


def limits(vl):
    extra = "" if vl else "- No image input in this build.\n"
    return ("## What is and is not here\n\n"
            "- **No MTP head.** The 31 multi-token-prediction tensors are not in the conversion, "
            "so no speculative decoding from the model's own head.\n"
            "- N-gram embedding tables are kept and quantized with everything else.\n"
            + extra + "- Depends on an unmerged `mlx-lm` branch; behaviour may shift when it merges.\n")


def conversion(unc, vl, prec):
    src = UNC if unc else STOCK
    if prec == "bf16":
        cmd = f"mlx_lm.convert --hf-path {src} --mlx-path {name_of(unc, vl, prec)}"
    elif prec == "4bit":
        cmd = (f"python scripts/convert_qwen4.py {src} {name_of(unc, vl, prec)} \\\n"
               f"  --bits 4 --protect {'hcv' if vl else 'hc'} --high 8 --group 32")
    else:
        cmd = (f"mlx_lm.convert --hf-path {src} -q --q-bits {prec[0]} --q-group-size 64 \\\n"
               f"  --mlx-path {name_of(unc, vl, prec)}")
    branch = "qwen4-moe-vision" if vl else "qwen4-moe"
    return (f"## Conversion\n\n```bash\n{cmd}\n```\n\nRun with `mlx-lm` branch `{branch}`. "
            "`tiktoken.model`, `chat_template.jinja` and the preprocessor configs were copied from "
            "the source repo by hand: `mlx_lm.convert` does not carry them over, and without the "
            "chat template `apply_chat_template` raises.\n")


def licence(unc):
    src = UNC if unc else STOCK
    return ("## License and credit\n\nApache-2.0, inherited from the base model. Credit for the "
            "model goes to the Qwen team at Alibaba"
            + (f", and for the refusal edit to OpenUncensored ([`{UNC}`](https://huggingface.co/{UNC}))"
               if unc else "")
            + f". Source: [`{src}`](https://huggingface.co/{src}).\n")


def card(results, unc, vl, prec):
    parts = [front_matter(unc, vl), intro(unc, vl, prec), facts(unc, vl, prec, results),
             requirements(vl), usage(unc, vl, prec), recipe_block(vl), measured(results, unc, vl)]
    if vl:
        parts.append(vision_block(results, unc, prec))
    if unc:
        parts += [refusal_block(results), uncensored_notes()]
    parts += [limits(vl), conversion(unc, vl, prec), licence(unc)]
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.expanduser("~/models"))
    ap.add_argument("--results", default=os.path.expanduser("~/models/results"))
    a = ap.parse_args()
    for unc in (False, True):
        for vl in (False, True):
            for prec in ORDER:
                path = os.path.join(a.models, name_of(unc, vl, prec), "README.md")
                with open(path, "w") as f:
                    f.write(card(a.results, unc, vl, prec))
                print("wrote", path)


if __name__ == "__main__":
    main()
