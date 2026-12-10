"""Self-check for kimi_mla_verify on a tiny random Kimi K3.1: the latent path gives the expanded path's logits.

Run with oMLX's interpreter: /opt/homebrew/opt/omlx/libexec/bin/python3.11 check_kimi_mla_verify.py
"""
import mlx.core as mx

import kimi_mla_verify
from check_kimi_dspark import TEXT, fresh_cache
from omlx.patches.kimi_k31 import model as kimi_k31


def logits(model, prefix, rows, absorb_max_rows):
    """Prefill `prefix` on the expanded path, then forward `rows` with the given latent-path limit."""
    kimi_mla_verify.ABSORB_MAX_ROWS = 0
    cache = fresh_cache(model)
    model(prefix, cache)
    kimi_mla_verify.ABSORB_MAX_ROWS = absorb_max_rows
    return model(rows, cache)


def main():
    mx.random.seed(0)
    model = kimi_k31.Model(kimi_k31.ModelArgs.from_dict({"model_type": "kimi_k31", "text_config": TEXT}))
    rows = mx.array([[5, 2, 8, 6, 11, 12]])
    # index_topk is 8: the short prefix attends to every key, the long one through the indexer's top keys.
    for length in (3, 40):
        prefix = mx.random.randint(0, 64, (1, length))
        want = logits(model, prefix, rows, 1)
        got = logits(model, prefix, rows, 32)
        assert mx.allclose(got, want, atol=1e-4).item(), f"prefix {length}: {mx.abs(got - want).max()}"
    kimi_mla_verify.ABSORB_MAX_ROWS = 32
    print("kimi_mla_verify: ok")


if __name__ == "__main__":
    main()
