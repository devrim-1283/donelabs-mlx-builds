"""Let short Kimi K3.1 forwards attend in MLA's latent space, as single-token decode already does.

oMLX's Kimi K3.1 attention (omlx/patches/kimi_k31/model.py, oMLX 0.8.6rc1) expands the whole latent cache
into per-head keys and values whenever a forward holds more than one token. That suits prefill. A draft
verify forward holds at most eight tokens, and at a 32K context the expansion made each verify cycle cost
about 1.1 s against 0.14 s for a plain decode step, so oMLX's controller stopped drafting on long prompts.

Attending in latent space gives the same result: the key projection folds into the query (`embed_q`) and
the value projection into the output (`unembed_out`). Per key it costs heads x 2 x kv_lora_rank per row,
against heads x kv_lora_rank x (nope + value head dims) once for the expansion, so it is cheaper up to
about 128 rows for Kimi's sizes. Forwards up to ABSORB_MAX_ROWS rows take it; prefill keeps the expansion.
check_kimi_mla_verify.py compares both paths on a tiny random Kimi.
"""
import mlx.core as mx
from mlx_lm.models.base import scaled_dot_product_attention
from omlx.patches.kimi_k31 import model as kimi_k31

ABSORB_MAX_ROWS = 32


def _select_topk(kv_latent, k_pe, mask, topk, length):
    """Keep the indexer's top keys: gathered for one row, masked for several (each row has its own)."""
    if length == 1:
        idx = topk[:, :, 0, :, None]
        kv_latent = mx.take_along_axis(
            kv_latent, mx.broadcast_to(idx, idx.shape[:-1] + (kv_latent.shape[-1],)), axis=2
        )
        k_pe = mx.take_along_axis(k_pe, mx.broadcast_to(idx, idx.shape[:-1] + (k_pe.shape[-1],)), axis=2)
        if mask is not None:
            mask = mx.take_along_axis(mask, topk, axis=-1)
        return kv_latent, k_pe, mask
    shape = list(topk.shape)
    shape[-1] = kv_latent.shape[2]
    selected = mx.put_along_axis(mx.zeros(shape, dtype=mx.bool_), topk, mx.array(True), axis=-1)
    return kv_latent, k_pe, selected if mask is None else selected & mask


def __call__(self, x, mask=None, cache=None):
    """kimi_k31.KimiK31MLAAttention.__call__ with the latent path taken up to ABSORB_MAX_ROWS rows."""
    batch, length, _ = x.shape
    qr = self.q_a_layernorm(self.q_a_proj(x))
    q = self.q_b_proj(qr).reshape(batch, length, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
    q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)

    compressed_kv, k_pe = mx.split(self.kv_a_proj_with_mqa(x), [self.kv_lora_rank], axis=-1)
    k_pe = k_pe.reshape(batch, length, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
    kv_latent = mx.expand_dims(self.kv_a_layernorm(compressed_kv), axis=1)
    if cache is not None:
        kv_latent, k_pe = cache[0].update_and_fetch(kv_latent, k_pe)
    else:
        cache = [None] * 2

    topk = self.indexer(x, qr, mask, cache=cache[1])
    if cache[0] is not None:
        cache[0].keys = mx.depends(cache[0].keys, cache[1].keys)
    if topk is not None:
        kv_latent, k_pe, mask = _select_topk(kv_latent, k_pe, mask, mx.stop_gradient(topk), length)

    pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
    if mask is not None:
        pe_scores = mx.where(mask, pe_scores, mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype))

    latent = length <= ABSORB_MAX_ROWS
    if latent:
        q_nope, k, v = self.embed_q(q_nope), kv_latent, kv_latent
    else:
        k, v = self.embed_q(kv_latent, transpose=False), self.unembed_out(kv_latent)
    output = scaled_dot_product_attention(q_nope, k, v, cache=cache[0], scale=self.scale, mask=pe_scores)
    if latent:
        output = self.unembed_out(output)
    output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    if self.use_gate:
        output = output * mx.sigmoid(self.g_proj(x))
    return self.o_proj(output)


ORIGINAL = kimi_k31.KimiK31MLAAttention.__call__
kimi_k31.KimiK31MLAAttention.__call__ = __call__
