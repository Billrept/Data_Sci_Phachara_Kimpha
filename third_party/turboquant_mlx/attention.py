"""TurboQuant V2 attention vendored from turboquant-mlx.

Upstream reference:
- https://github.com/sharpner/turboquant-mlx
- pinned commit: aca1ceb734f75d2646b3d0178f4bd11eac185445
"""

import mlx.core as mx
from mlx.utils import tree_map


def turboquant_v2_sdpa(
    queries: mx.array,
    quantized_keys: tuple,
    quantized_values: tuple,
    cache,
    scale: float,
    mask=None,
) -> mx.array:
    """Use MLX quantized matmul over TurboQuant's rotated cache."""
    batch_size, num_query_heads, query_tokens, head_dim = queries.shape
    num_kv_heads = quantized_keys[0].shape[1]
    repeats = num_query_heads // num_kv_heads

    rotated_queries = queries * scale
    if cache.use_rotation:
        rotated_queries = rotated_queries @ cache.rotation_matrix.T

    if repeats > 1:
        rotated_queries = rotated_queries.reshape(batch_size, num_kv_heads, repeats, query_tokens, head_dim)
    else:
        rotated_queries = rotated_queries[:, :, None, :, :]

    expanded_keys = tree_map(lambda x: mx.expand_dims(x, axis=-3), quantized_keys)
    expanded_values = tree_map(lambda x: mx.expand_dims(x, axis=-3), quantized_values)

    scores = mx.quantized_matmul(
        rotated_queries,
        *expanded_keys,
        transpose=True,
        group_size=cache.group_size,
        bits=cache.bits,
    )

    if mask is not None:
        if isinstance(mask, str):
            query_length, key_length = scores.shape[-2:]
            query_indices = mx.arange(key_length - query_length, key_length)
            key_indices = mx.arange(key_length)
            mask = query_indices[:, None] >= key_indices[None]
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores = scores + mask

    weights = mx.softmax(scores, axis=-1, precise=True)
    output = mx.quantized_matmul(
        weights,
        *expanded_values,
        transpose=False,
        group_size=cache.group_size,
        bits=cache.bits,
    )

    if cache.use_rotation:
        output = output @ cache.rotation_matrix

    return output.reshape(batch_size, num_query_heads, query_tokens, head_dim)
