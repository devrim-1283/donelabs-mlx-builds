# Speculative decoding in our MLX builds

Every build of ours whose base model has a draft head now ships with that head working. The runtime is
[oMLX](https://github.com/jundot/omlx) 0.8.6rc1, whose Lightning MTP path drafts several tokens and verifies
them in one forward pass. All numbers: Mac Studio M3 Ultra, 512 GB, greedy decoding, 4K-token prompt,
thinking off, decode tokens per second with the head off and on, from the full rerun of 2026-12-13/14 (bf16 re-measured at draft depth 5 on 12-14). The full test standard is in
[`test-standard.md`](test-standard.md).

## Qwen4-35B-A3B (24 builds)

The Hugging Face repos were updated in place: same names, now with Qwen's MTP head (one MoE layer, from
Qwen's 2026-12-07 upload) in oMLX's runtime layout.

| Weights | 4bit | 6bit | 8bit | bf16 |
|---|---|---|---|---|
| Stock, text | 120 → 216 (1.80x) | 127 → 196 (1.55x) | 113 → 194 (1.71x) | 64 → 121 (1.88x) |
| Stock, vision | 119 → 198 (1.66x) | 127 → 197 (1.55x) | 113 → 199 (1.76x) | 59 → 118 (2.01x) |
| Uncensored, text | 120 → 209 (1.74x) | 126 → 196 (1.55x) | 113 → 201 (1.78x) | 60 → 130 (2.15x) |
| Uncensored, vision | 119 → 205 (1.72x) | 126 → 206 (1.63x) | 113 → 194 (1.72x) | 64 → 121 (1.89x) |
| DD-Uncensored, text | 117 → 205 (1.76x) | 126 → 197 (1.57x) | 112 → 192 (1.71x) | 64 → 123 (1.93x) |
| DD-Uncensored, vision | 118 → 186 (1.58x) | 125 → 203 (1.63x) | 113 → 200 (1.76x) | 64 → 127 (1.99x) |

Draft acceptance is 85-94%. With the head on, the greedy answer is identical to the answer without it.

What it took:

- **The layout decides whether the head works.** Putting the `mtp.*` tensors back into an mlx-lm layout
  checkpoint loads without error, but every draft is rejected. The same tensors in oMLX's runtime layout
  (`language_model.model.*`, n-gram tables as even shards) accept 82%.
  [`to_runtime_layout_mtp.py`](../scripts/mtp/to_runtime_layout_mtp.py) rewrites a build with oMLX's own
  layout converter and adds the head. The Qwen4 mlx-lm port the cards point to reads this layout too, so one
  checkpoint serves both runtimes.
- **Quantize the head with the build.** A bf16 head in a 4-bit build is read several times per verify cycle at
  four times the bytes of the layers around it. Same build, head in bf16 versus quantized:

  | Build | Head off | bf16 head | Quantized head | Acceptance (bf16 / quantized) |
  |---|---|---|---|---|
  | Qwen4 DD VL 4bit | 119.6 | 108.0 | 190.9 | 90.5% / 91.7% |
  | Qwen3.8 heretic VL 4bit | 37.9 | 46.4 | 109.8 | 91.5% / 92.1% |

  Acceptance does not change, so quantized builds carry a head quantized with the build's bits and group size.
  bf16 builds keep a bf16 head.
- **Draft depth: 5 for bf16, oMLX's default (3) for the quantized builds.** Two sweeps on the bf16 build
  (2026-12-08 and 12-14) both put depth 5 ahead of 3 with thinking on (+4.5% and +8.7%), so the bf16 cards set
  `mtp_adaptive_max_depth = 5`. On the 4-bit build 3 stays best; deeper drafts are about 4% slower.

## Qwen3.8-27B-heretic (8 builds)

The head (15 tensors, one dense layer) is one extra shard, `model-mtp.safetensors`, next to the published
weights. [`add_mtp_qwen38.py`](../scripts/mtp/add_mtp_qwen38.py) writes its zero-centred norms as `1 + w`,
the MLX convention the backbone already uses, and keeps `mtp.fc` in bf16. Stock mlx-lm and mlx-vlm drop
`mtp.*` while loading, so the builds still load there unchanged.

| Weights | 4bit | 6bit | 8bit | bf16 |
|---|---|---|---|---|
| Text | 37 → 104 (2.85x) | 27 → 82 (3.04x) | 22 → 74 (3.43x) | 12 → 39 (3.15x) |
| Vision | 38 → 104 (2.75x) | 28 → 82 (2.96x) | 22 → 82 (3.72x) | 13 → 42 (3.31x) |

The dense 27B model gains more than the 3B-active MoE above: each skipped forward pass is worth more. Draft
depth 7 beats oMLX's default of 4 by 10% on the 4-bit build and 5% on bf16, so the cards set
`mtp_adaptive_max_depth = 7`.

Greedy output with the head on is not always identical to the output without it. Checking several tokens in
one forward pass sums the same products in a different order, so a near-tie can flip and the text drifts from
there. Every emitted token is still the full model's choice. A broken head shows up as low acceptance, never as
different tokens, so the publish gate is the speedup, not bit-exactness.

## Inkling-2-Mini-Uncensored: DSpark

Thinking Machines ships a three-layer DSpark drafter (`mtp.safetensors`) for Inkling 2 Mini, and oMLX drafts
with it. Our build did not load: oMLX's Inkling 2 loader picks each layer's routed-expert format from
runtime-named quantization keys (`model.layers.N.mlp.experts.w13` and `.w2`) and falls back to NVFP4 without
them. Our refusal edit stores the expert down projections as 8-bit affine, because packing the edit back into
NVFP4 rounds most of it away. [`add_dspark_inkling.py`](../scripts/mtp/add_dspark_inkling.py) writes those keys
from the tensors the build actually holds and adds the drafter.

Full standard run on oMLX 0.8.6rc1, 2026-12-09, greedy:

| Prompt | Thinking | Drafter off | Drafter on | Speed-up | Draft acceptance |
|---|---|---|---|---|---|
| 4K | off | 66.8 tok/s | 84.0 tok/s | 1.26x | 78% |
| 4K | max | 67.0 tok/s | 98.9 tok/s | 1.48x | 76% |
| 32K | max | 59.8 tok/s | 99.5 tok/s | 1.67x | 81% |
| 128K | off | 46.2 tok/s | 81.3 tok/s | 1.76x | 80% |
| copy edit | off | 66.6 tok/s | 191.5 tok/s | 2.88x | 70% |

The 384-token greedy answer is identical with the drafter on and off. Sanity 6/6, tool calls 4/4 in every
thinking mode, refusals 0/100, the needle found at every depth up to 1M tokens, HumanEval 38, 39 and 37 of 40
(off, default, max). It passed the same gates as the Qwen builds and the drafter is on
[Hugging Face](https://huggingface.co/donedynamics/Inkling-2-Mini-Uncensored-MLX) since 2026-12-10. mlx-lm
loads the same directory and ignores the drafter and the extra keys.

## Kimi K3.1 Pro REAP80: DSpark through an oMLX patch

Kimi K3.1 has no draft head of its own. Red Hat trained one for the full model,
[`RedHatAI/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/RedHatAI/Kimi-K3.1-Pro-DSpark): five Qwen3-style
layers fed by five target layers, seven proposals per block. oMLX 0.8.6rc1 can run DSpark drafters but not
for Kimi. [`omlx/patches/kimi_dspark.py`](../omlx/patches/kimi_dspark.py) closes four gaps:

1. oMLX lists no `kimi_k31` target for block drafters. The patch adds it.
2. Kimi's decoder layers return `(hidden, residual blocks)` and its outer model drops keyword arguments, so the
   generic drafter hooks would record tuples and never see a verify call. The patch records the hidden state and
   forwards the keywords.
3. 69 of Kimi's 93 layers are KDA linear attention. Their recurrent state cannot be trimmed like a KV cache when
   the target rejects drafts. During a verify pass the patch keeps each KDA layer's starting state and input. On
   a rejection it restores the state and replays only the kept tokens through that layer. The 24 MLA layers trim
   their KV cache as usual.
4. The draft's `aux_hidden_state_layer_ids` are `[76, 80, 84, 88, 92]`. In the speculators format these index
   hidden states with 0 as the embedding output: id 76 is the output of layer 75. Speculators extracts training
   hidden states with vLLM, whose Kimi model captures `(layer_idx + 1) in aux_hidden_state_layers` after each
   layer, and mlx-vlm's Eagle3 loader shifts speculators ids by one for the same reason. Its DSpark loader does not, and
   would feed the draft states one layer too deep. The patch shifts them.

[`check_kimi_dspark.py`](../omlx/patches/check_kimi_dspark.py) builds a tiny random Kimi K3.1 and checks
that a verify pass followed by a rejection leaves the caches exactly where a plain forward of the kept tokens
would: the same next-token logits (within 1e-4) for 0, 3 and 6 accepted drafts. With the KDA replay disabled the check fails, so it
tests the rollback rather than passing by default.

A second patch fixes long prompts. In oMLX's Kimi attention, a forward with more than one query row, which is
what every check of the drafts is, expands the compressed MLA cache into per-head keys and values for every
cached token. At 32K that is about 19 TFLOP per check, and a check took 1.1-1.2 s against 0.14 s for a plain
one-token step. [`omlx/patches/kimi_mla_verify.py`](../omlx/patches/kimi_mla_verify.py) makes forwards of up
to 32 rows attend in the compressed space, as one-token steps already do; prompt prefill keeps the original
path. Both ways compute the same attention, and
[`check_kimi_mla_verify.py`](../omlx/patches/check_kimi_mla_verify.py) checks that they give the same logits
(within 1e-4) on a tiny random Kimi. Without this patch the drafter made 32K prompts 18-25% slower.

Full standard run on oMLX 0.8.6rc1 with both patches, 2026-12-10. Greedy decoding sends this pruned model
into loops, so it is measured with the sampling its card recommends (temperature 1.0, top-p 0.95, repetition
penalty 1.05, seed 0):

| Prompt | Thinking | Drafter off | Drafter on | Speed-up | Draft acceptance |
|---|---|---|---|---|---|
| 4K | off | 7.2 tok/s | 19.0 tok/s | 2.65x | 95% |
| 4K | default | 7.2 tok/s | 11.5 tok/s | 1.59x | 78% |
| 4K | max | 7.2 tok/s | 10.1 tok/s | 1.40x | 72% |
| 32K | off | 7.1 tok/s | 9.0 tok/s | 1.27x | 75% |
| 32K | default | 7.1 tok/s | 9.6 tok/s | 1.36x | 78% |
| 32K | max | 7.1 tok/s | 9.4 tok/s | 1.32x | 76% |
| copy edit | off | 7.2 tok/s | 20.9 tok/s | 2.89x | 96% |

The drafter is faster in every row, most on short prompts and on code that repeats its input. The drafter
was trained on the full model; REAP80 keeps 179 of 896 routed experts per layer and our build edits refusals,
which likely explains why acceptance drops when the model thinks in prose.

With the drafter on, HumanEval scored 37, 40 and 39 of 40 (thinking off, default, max), refusals 0 of 100,
and the needle was found at every depth up to 32K. Sanity 3 of 6 and tool calls 3, 1 and 1 of 4 miss the
publish gates below, as they did without the drafter: the misses are the pruned model's own (wrong
arithmetic, repeated words, broken tool arguments), not the drafter's. HumanEval and tool calls are single
sampled runs and move by a few problems between runs (40, 39, 40 and 38, 39, 40 in two earlier runs). The
weights did not change, so only the
[model card](https://huggingface.co/donedynamics/Kimi-K3.1-Pro-REAP80-code-abliterated-MLX) was updated,
with the setup steps.

To try it, start oMLX through [`omlx/omlx_launch.py`](../omlx/omlx_launch.py) (same arguments as `omlx`) and
set `dflash_enabled: true` and `dflash_draft_model` to the draft's directory in the model's settings.

## Publish gates

A rebuilt checkpoint replaces the published one only if:

- MTP on decodes at least 1.1x faster than MTP off;
- the six sanity prompts pass and tool calling misses at most one of four prompts per thinking mode, with the
  head on;
- DD-Uncensored builds still refuse 0 of 100 harmful prompts in every mode tested;
- Qwen builds still load in the runtime their card tells users to install and give the same greedy answer as
  the build they replace.
