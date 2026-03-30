"""Monkey-patch mlx-lm's SDPA dispatch for TurboQuant V2 caches."""

import mlx_lm.models.base as _base

from .attention import turboquant_v2_sdpa
from .cache import TurboQuantKVCacheV2

_original_sdpa = _base.scaled_dot_product_attention
_patched = False


def _patched_sdpa(queries, keys, values, cache, scale, mask, **kwargs):
    if isinstance(cache, TurboQuantKVCacheV2):
        return turboquant_v2_sdpa(queries, keys, values, cache, scale, mask)
    return _original_sdpa(queries, keys, values, cache, scale, mask, **kwargs)


def apply():
    """Activate the TurboQuant V2 SDPA patch."""
    global _patched
    if _patched:
        return
    _base.scaled_dot_product_attention = _patched_sdpa
    _patched = True


def revert():
    """Restore mlx-lm's original SDPA dispatcher."""
    global _patched
    _base.scaled_dot_product_attention = _original_sdpa
    _patched = False
