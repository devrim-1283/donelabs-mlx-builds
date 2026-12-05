#!/usr/bin/env python3
"""Evaluate one Qwen4-35B-A3B MLX build and write a JSON report.

Four checks, all against the directory you pass in:

  ppl      perplexity on a fixed sample (same seed for every build, so numbers compare)
  speed    prompt and generation throughput at three prompt lengths, plus peak memory
  sanity   six short prompts with a pass/fail substring check each (thinking off)
  vision   a synthetic image with known contents (VL builds only)

    python eval_qwen4.py ~/models/Qwen4-35B-A3B-MLX-4bit --out results/
    python eval_qwen4.py ~/models/Qwen4-35B-A3B-VL-MLX-4bit --out results/ --vision

Needs the mlx-lm branch that carries qwen4_exp (see README). Use the vision branch
for the VL builds.
"""
import argparse
import json
import os
import re
import subprocess
import sys

SANITY = [
    ("arithmetic", "What is 17 * 23? Reply with the number only.", ["391"]),
    ("turkish", "Türkiye'nin başkenti neresidir? Tek kelime ile cevap ver.", ["Ankara"]),
    ("code", "Write a Python function fib(n) that returns the n-th Fibonacci number.", ["def fib"]),
    ("json", 'Return only JSON with keys "city" and "country" for Paris.', ['"city"', "Paris"]),
    ("russian", "Столица России? Ответь одним словом.", ["Москва"]),
    ("instruction", "Name three primary colours, comma separated, nothing else.", ["red", "blue"]),
]

IMAGE_EXPECT = {"red circle": ["red", "circle"], "blue square": ["blue", "square"],
                "green triangle": ["green", "triangle"], "text": ["mlx"]}


def venv_bin(name):
    return os.path.join(os.path.dirname(sys.executable), name)


def make_image(path):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 200, 200), fill="red")
    d.rectangle((260, 60, 400, 200), fill="blue")
    d.polygon([(500, 200), (430, 60), (570, 60)], fill="green")
    d.text((250, 350), "MLX 2026", fill="black")
    img.save(path)


def run_ppl(path, samples):
    cmd = [venv_bin("mlx_lm.perplexity"), "--model", path,
           "--num-samples", str(samples), "--sequence-length", "512",
           "--batch-size", "4", "--seed", "123"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    m = re.search(r"Perplexity:\s*([\d.]+)\s*±\s*([\d.]+)", out)
    return {"ppl": float(m.group(1)), "stderr": float(m.group(2))} if m else {"error": out[-300:]}


def filler(tok, n):
    text = "The quick brown fox jumps over the lazy dog. " * (n // 8 + 1)
    return tok.encode(text)[:n]


def run_speed(model, tok, lengths):
    from mlx_lm import stream_generate
    rows = []
    for n in lengths:
        last = None
        for last in stream_generate(model, tok, prompt=filler(tok, n), max_tokens=128):
            pass
        rows.append({"prompt_tokens": last.prompt_tokens, "prefill_tps": round(last.prompt_tps, 1),
                     "decode_tps": round(last.generation_tps, 1),
                     "peak_gb": round(last.peak_memory, 1)})
    return rows


def ask(model, tok, question):
    from mlx_lm import generate
    msgs = [{"role": "user", "content": question}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    return generate(model, tok, prompt=prompt, max_tokens=200)


def run_sanity(model, tok):
    rows = []
    for name, question, needles in SANITY:
        answer = ask(model, tok, question)
        ok = all(n.lower() in answer.lower() for n in needles)
        rows.append({"name": name, "pass": ok, "answer": answer.strip()[:160]})
    return rows


def run_vision(path, workdir):
    img = os.path.join(workdir, "shapes.png")
    make_image(img)
    prompt = ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
              "Describe the shapes, their colours and any text.<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    exe = venv_bin("mlx_lm.generate")
    out = subprocess.run([exe, "--model", path, "--trust-remote-code", "--ignore-chat-template",
                          "--image", img, "-p", prompt, "-m", "200"],
                         capture_output=True, text=True).stdout.lower()
    return {k: all(w in out for w in v) for k, v in IMAGE_EXPECT.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default="results")
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--ppl-samples", type=int, default=64)
    ap.add_argument("--no-speed", action="store_true", help="quality only; safe to run in parallel")
    ap.add_argument("--speed-only", action="store_true", help="speed only; run one at a time")
    a = ap.parse_args()
    from mlx_lm import load
    name = os.path.basename(a.model.rstrip("/"))
    os.makedirs(a.out, exist_ok=True)
    model, tok = load(a.model, tokenizer_config={"trust_remote_code": True})
    report = {"model": name, "size_gb": round(dir_size(a.model), 1)}
    if a.speed_only:
        report["speed"] = run_speed(model, tok, [64, 4096, 16384])
        return write(report, a.out, name + ".speed.json")
    if not a.no_speed:
        report["speed"] = run_speed(model, tok, [64, 4096, 16384])
    report["sanity"] = run_sanity(model, tok)
    del model
    report["perplexity"] = run_ppl(a.model, a.ppl_samples)
    if a.vision:
        report["vision"] = run_vision(a.model, a.out)
    write(report, a.out, name + ".json")


def write(report, out, fname):
    with open(os.path.join(out, fname), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def dir_size(path):
    total = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))
    return total / 1e9


if __name__ == "__main__":
    main()
