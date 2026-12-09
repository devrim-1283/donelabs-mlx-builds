"""Let oMLX draft Kimi K3.1 with a DSpark block drafter (RedHatAI/Kimi-K3.1-Pro-DSpark).

Importing this module closes four gaps; omlx_launch.py imports it before oMLX starts.

1. oMLX lists no kimi_k31 DFlash target, so the batched engine never loads a drafter for it.
2. Kimi's decoder layers return (hidden, residual blocks) and its outer model drops keyword
   arguments, so the generic drafter hooks would record tuples and never see a verify call.
3. 69 of the 93 layers are KDA linear attention, whose recurrent state cannot be trimmed. A verify
   forward keeps each KDA layer's starting state and input; a rejection restores the state and
   replays the kept prefix through that layer only. MLA layers trim their KV cache.
4. Speculators checkpoints count aux layers as hidden-state indices (0 is the embedding output),
   which mlx-vlm's Eagle3 loader already shifts by one. Its DSpark loader reads them as layer
   indices and would capture one layer too deep.
"""
import threading

from mlx_lm.models import kimi_k3
from mlx_vlm.speculative.drafters.dspark.config import DSparkConfig
from omlx.patches.kimi_k31 import model as kimi_k31
from omlx.patches.mlx_lm_mtp import drafter_target
from omlx.utils import model_loading

_VERIFY = threading.local()


def _copy(array):
    return None if array is None else array + 0


def _wrap_delta_attention(cls):
    original = cls.__call__

    def __call__(self, x, mask=None, cache=None):
        if cache is not None and getattr(_VERIFY, "on", False):
            cache.rollback_state = (cache[0], cache[1])
            cache._mtp_draft_stash = (x, mask, _copy(cache.left_padding), _copy(cache.lengths))
        return original(self, x, mask, cache)

    cls.__call__ = __call__


def _wrap_decoder_layer(cls):
    original = cls.__call__

    def __call__(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        drafter_target.record(out[0])
        return out

    cls.__call__ = __call__
    cls._omlx_drafter_capture_wrapped = True


def _forward_keywords(cls):
    def __call__(self, inputs, cache=None, **kwargs):
        return self.language_model(inputs, cache, **kwargs)

    cls.__call__ = __call__


def _can_roll_back(layer, cache):
    if layer.is_linear:
        return getattr(cache, "_mtp_draft_stash", None) is not None
    return cache.is_trimmable()


def _replay(attention, cache, keep):
    x, mask, left_padding, lengths = cache._mtp_draft_stash
    cache[0], cache[1] = cache.rollback_state
    cache.left_padding, cache.lengths = left_padding, lengths
    cache.rollback_state = cache._mtp_draft_stash = None
    attention(x[:, :keep], None if mask is None else mask[:, :keep], cache)


def mtp_partial_rollback(self, cache, accepted, num_drafts):
    """Keep the confirmed token and `accepted` drafts of a verify forward."""
    rejected = int(num_drafts) - int(accepted)
    if rejected <= 0:
        return True
    pairs = list(zip(self.model.layers, cache))
    if len(pairs) != len(cache) or not all(_can_roll_back(layer, c) for layer, c in pairs):
        return False
    for layer, c in pairs:
        if layer.is_linear:
            _replay(layer.self_attn, c, 1 + int(accepted))
        else:
            c.trim(rejected)
    return True


def _arm_verify(cls):
    original = cls.__call__

    def __call__(self, inputs=None, cache=None, *args, n_confirmed=0, **kwargs):
        _VERIFY.on = n_confirmed > 0
        try:
            return original(self, inputs, cache, *args, n_confirmed=n_confirmed, **kwargs)
        finally:
            _VERIFY.on = False

    cls.__call__ = __call__


def _shift_speculators_layers():
    original = DSparkConfig.from_dict.__func__

    def from_dict(cls, params):
        config = original(cls, params)
        speculators = params.get("speculators_model_type") == "dspark"
        if speculators and "aux_hidden_state_layer_ids" in params and not params.get("dflash_config"):
            config.target_layer_ids = [i - 1 for i in config.target_layer_ids]
            config.validate()
        return config

    DSparkConfig.from_dict = classmethod(from_dict)
    DSparkConfig.from_hf_dict = DSparkConfig.from_dict


def apply():
    """Install the hooks once; later calls do nothing."""
    language_model = kimi_k31.LanguageModel
    if getattr(language_model, "_kimi_dspark_applied", False):
        return
    targets = model_loading._DFLASH_BATCHED_MODEL_TYPES
    targets["batched"] = (*targets["batched"], "kimi_k31")
    _wrap_delta_attention(kimi_k3.KimiK3DeltaAttention)
    _wrap_decoder_layer(kimi_k3.KimiK3DecoderLayer)
    _forward_keywords(kimi_k31.Model)
    language_model.mtp_partial_rollback = mtp_partial_rollback
    drafter_target._patch_model(language_model)
    _arm_verify(language_model)
    _shift_speculators_layers()
    language_model._kimi_dspark_applied = True


apply()
