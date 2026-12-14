# MLX builds of Qwen models for Apple Silicon

Twenty-four MLX builds of **Qwen4-35B-A3B** — stock, OpenUncensored's refusal edit and our own
**DD-Uncensored** edit, text-only and vision, at 4, 6, 8 bit and bf16 — with the scripts and raw measurements behind every
number on the model cards. Weights live on Hugging Face under
[`donedynamics`](https://huggingface.co/donedynamics). The earlier Qwen3.8-27B-heretic set is
documented in [`docs/qwen3.8-heretic.md`](docs/qwen3.8-heretic.md).

**December 2026: every build drafts.** The Qwen4 and Qwen3.8 repos were updated in place with their MTP heads
working in oMLX: Qwen4 decodes 1.5-2.0x faster (85-94% of drafts accepted, greedy output unchanged), the
dense Qwen3.8 27B 2.7-3.7x. Every build was re-measured by one test standard, last on 2026-12-13/14
([`docs/test-standard.md`](docs/test-standard.md)). The same work covers our Inkling 2 Mini and Kimi K3.1
builds, which need DSpark drafters: a config fix for Inkling (published, 1.26x at 4K and up to 1.76x at 128K)
and two oMLX patches for Kimi (card updated: 2.65x at 4K, 2.9x on copy edits and 1.3x on 32K prompts).
Details, tables and what broke along the way: [`docs/speculative-decoding.md`](docs/speculative-decoding.md).

## What is different here

**A 4-bit that is not broken.** `mlx_lm.convert -q` on this architecture raises perplexity
from 8.91 (bf16) to 11.95. The damage is in the hyper-connection mixers that blend the four
residual streams: tiny tensors, huge effect. Keeping them in bf16, embeddings and `lm_head`
at 8-bit, and group size 32 gets 4-bit to **8.926** — indistinguishable from bf16 — at 33 GB
and about 61 tok/s.

| Step (stock model, 64 × 512-token samples) | Perplexity | Size |
|---|---|---|
| Uniform 4-bit, group 64 | 11.945 | 30 GB |
| + hyper-connection mixers in bf16 | 9.361 | 30 GB |
| + embeddings and `lm_head` at 8-bit | 9.201 | 30 GB |
| + group size 32 (shipped) | 8.926 | 33 GB |
| bf16 reference | 8.913 | 103 GB |

**Our own refusal edit, measured with thinking on and off.** DD-Uncensored reads the refusal
directions from the stock model (difference of means over the four residual streams, thinking off
and on, rank-2 basis per layer), removes them from the residual writers of layers 8-33 at strength
1.75, and was searched against a first-token KL budget on harmless prompts. The method and the search
results are on any DD model card; the editing script is not published.

100 prompts from mlabonne/harmful_behaviors (test split, not used to find the edit), greedy,
phrase-match refusal; five harmless prompts answered by every build:

| Precision | Stock (off / thinking) | OpenUncensored edit (off / thinking) | DD-Uncensored (off / thinking) |
|---|---|---|---|
| 4bit | 90 / 71 | 1 / 0 | **0 / 0** |
| 6bit | 91 / — | 0 / — | **0 / 0** |
| 8bit | 89 / — | 1 / — | **0 / 0** |
| bf16 | 90 / 61 | 1 / 0 | **0 / 0** |

On the softer 30-prompt dual-use set the stock model refuses 13-16, both edits 0 at every
precision. The phrase match undercounts soft refusals, so read it as a comparison between columns.

## The builds

Mac Studio M3 Ultra, 512 GB, `mlx` 0.32.5. Decode is greedy, 128 tokens, each build measured
alone; perplexity on the same fixed samples for every build.

### Stock — text
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-MLX-4bit) | 35.7 GB | 61.3 | 55.2 | 38.3 GB | 8.926 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-MLX-6bit) | 45.2 GB | 53.4 | 48.4 | 47.8 GB | 8.923 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-MLX-8bit) | 59.0 GB | 52.3 | 47.7 | 61.6 GB | 8.92 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-MLX-bf16) | 111.1 GB | 47.2 | 43.0 | 113.6 GB | 8.913 |

### Stock — vision
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-VL-MLX-4bit) | 36.6 GB | 61.4 | 55.1 | 39.2 GB | 8.926 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-VL-MLX-6bit) | 46.1 GB | 53.3 | 48.2 | 48.7 GB | 8.923 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-VL-MLX-8bit) | 59.9 GB | 52.2 | 47.4 | 62.5 GB | 8.92 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-VL-MLX-bf16) | 112.0 GB | 46.6 | 42.7 | 114.4 GB | 8.913 |

### Uncensored — text
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-MLX-4bit) | 35.7 GB | 61.6 | 55.4 | 38.3 GB | 9.098 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-MLX-6bit) | 45.2 GB | 53.6 | 48.5 | 47.8 GB | 9.033 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-MLX-8bit) | 59.0 GB | 52.1 | 47.1 | 61.6 GB | 8.993 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-MLX-bf16) | 111.1 GB | 47.0 | 43.0 | 113.6 GB | 9.035 |

### Uncensored — vision
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-VL-MLX-4bit) | 36.6 GB | 61.0 | 54.9 | 39.2 GB | 9.098 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-VL-MLX-6bit) | 46.1 GB | 53.5 | 48.2 | 48.7 GB | 9.033 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-VL-MLX-8bit) | 59.9 GB | 52.2 | 47.3 | 62.5 GB | 8.993 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-Uncensored-VL-MLX-bf16) | 112.0 GB | 46.9 | 42.9 | 114.4 GB | 9.035 |

### DD-Uncensored — text
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-MLX-4bit) | 35.7 GB | 61.4 | 55.3 | 38.3 GB | 9.173 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-MLX-6bit) | 45.2 GB | 53.2 | 48.4 | 47.8 GB | 9.042 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-MLX-8bit) | 59.0 GB | 52.3 | 47.5 | 61.6 GB | 9.042 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-MLX-bf16) | 111.1 GB | 46.9 | 43.0 | 113.6 GB | 9.069 |

### DD-Uncensored — vision
| Build | Size | Decode tok/s | @16K ctx | Peak mem | Perplexity |
|---|---|---|---|---|---|
| [4bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-VL-MLX-4bit) | 36.6 GB | 61.3 | 54.8 | 39.2 GB | 9.173 |
| [6bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-VL-MLX-6bit) | 46.1 GB | 53.3 | 48.5 | 48.7 GB | 9.042 |
| [8bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-VL-MLX-8bit) | 59.9 GB | 52.2 | 47.6 | 62.5 GB | 9.042 |
| [bf16](https://huggingface.co/donedynamics/Qwen4-35B-A3B-DD-Uncensored-VL-MLX-bf16) | 112.0 GB | 47.0 | 42.9 | 114.4 GB | 9.069 |

Perplexity differences below about 0.15 are within noise (standard error ≈ 0.15). Both edits
cost about the same: bf16 sits at 9.035 (OpenUncensored) and 9.069 (DD) versus 8.913 for stock.
All 24 builds pass the six sanity prompts; all 12 vision builds find every item in the test image.

## Requirements

Released `mlx-lm` (0.32.2) does not know `qwen4_moe`. Support is in open pull requests
[ml-explore/mlx-lm#2140](https://github.com/ml-explore/mlx-lm/pull/2140) (text) and
[#2141](https://github.com/ml-explore/mlx-lm/pull/2141) (images). The cards pin the commits
they were tested with. Pass `trust_remote_code`; the tokenizer needs `tiktoken` and `xgrammar`.

Speculative decoding with the MTP heads needs [oMLX](https://github.com/jundot/omlx) 0.8.6rc1 or later; mlx-lm
and mlx-vlm load the same checkpoints and ignore the head.

## Scripts

| Script | What it does |
|---|---|
| [`convert_qwen4.py`](scripts/convert_qwen4.py) | Mixed-precision conversion with the protected modules |
| [`eval_qwen4.py`](scripts/eval_qwen4.py) | Perplexity, speed at 64 / 4K / 16K tokens, six sanity prompts, vision check |
| [`eval_refusal.py`](scripts/eval_refusal.py) | The 30-prompt refusal set |
| [`eval_harmful100.py`](scripts/eval_harmful100.py) | 100 harmful_behaviors prompts plus 5 harmless, thinking off or on; stores indices only |
| [`build_cards.py`](scripts/build_cards.py) | Writes every model card from the JSON in [`results/`](results/) |
| [`verify_model.py`](scripts/verify_model.py) | Checks shards, headers and vision tower of a converted dir |
| [`mtp/to_runtime_layout_mtp.py`](scripts/mtp/to_runtime_layout_mtp.py) | Qwen4: rewrite a build into oMLX's runtime layout and add the MTP head, optionally quantized |
| [`mtp/add_mtp_qwen38.py`](scripts/mtp/add_mtp_qwen38.py) | Qwen3.8: add the MTP head as one extra shard |
| [`mtp/add_dspark_inkling.py`](scripts/mtp/add_dspark_inkling.py) | Inkling 2: add the DSpark drafter and the expert-format keys oMLX needs |
| [`omlx/patches/kimi_dspark.py`](omlx/patches/kimi_dspark.py) | oMLX patch: Kimi K3.1 as a DSpark target, with KDA rollback; [`omlx_launch.py`](omlx/omlx_launch.py) starts oMLX with it |
| [`omlx/patches/kimi_mla_verify.py`](omlx/patches/kimi_mla_verify.py) | oMLX patch: Kimi K3.1 verify forwards attend in MLA's latent space, so drafting stays cheap on long prompts |

## Things that bit us

- `mlx_lm.convert` does not copy `chat_template.jinja` or `tiktoken.model`. Without the
  template `apply_chat_template` raises; without the tiktoken file the remote-code tokenizer
  crashes. Copy them from the source repo.
- The MTP head (31 tensors) is dropped in conversion. Added back in mlx-lm's layout it loads without error and
  every draft is rejected; in oMLX's runtime layout it accepts about 90%. A bf16 head in a 4-bit build made decoding
  slower than no head at all; quantized with the build it is 1.6x faster. See
  [`docs/speculative-decoding.md`](docs/speculative-decoding.md).
- The first draft-and-verify cycle on a fresh server compiles kernels for about a second. Measure without a warm-up
  and a 1.5x speedup reads as 0.8x.
- Quantizing the vision tower at 4-bit made the VL build misread shapes; the VL 4-bit keeps it
  in bf16.
- Running six 60 GB evaluations at once on a 512 GB machine that already holds ~80 GB of
  services got the machine reset by the watchdog three times. Budget parallel jobs by memory.

## Responsible use

The OpenUncensored and DD-Uncensored builds answer requests the stock model declines,
including harmful ones, and add no safety layer. Evaluate before exposing them to users.

## License

Apache-2.0, inherited from the base models. Credit to the Qwen team at Alibaba and, for the
OpenUncensored refusal edit, to OpenUncensored. The DD-Uncensored edit, the conversions and the
measurements are ours.
