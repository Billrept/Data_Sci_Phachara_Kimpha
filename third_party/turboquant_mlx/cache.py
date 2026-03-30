"""TurboQuant V2 KV cache vendored from turboquant-mlx.

This repository uses only the rotated V2 path. QJL and V1/V3 variants are
intentionally omitted to keep the integration minimal and deterministic.

Upstream reference:
- https://github.com/sharpner/turboquant-mlx
- pinned commit: aca1ceb734f75d2646b3d0178f4bd11eac185445
"""

from __future__ import annotations

import mlx.core as mx
from mlx.utils import tree_map

from .rotation import generate_rotation_matrix, safe_normalize


def make_causal_mask(offset: int, num_tokens: int, return_array: bool = False, window_size=None):
    """Create a causal mask compatible with mlx-lm."""
    if num_tokens == 1:
        return None
    if return_array or (window_size and num_tokens > window_size):
        from mlx_lm.models.base import create_causal_mask

        return create_causal_mask(num_tokens, offset=offset - num_tokens, window_size=window_size)
    return "causal"


class TurboQuantKVCacheV2:
    """TurboQuant V2 cache using rotated MLX-native quantization."""

    step = 256

    def __init__(
        self,
        head_dim: int = 128,
        bits: int = 4,
        group_size: int = 64,
        use_qjl: bool = False,
        use_rotation: bool = True,
        use_normalization: bool = True,
        seed: int = 42,
    ):
        if use_qjl:
            raise ValueError("The vendored TurboQuant V2 cache does not enable QJL.")

        self.head_dim = head_dim
        self.bits = bits
        self.group_size = group_size
        self.use_qjl = False
        self.use_rotation = use_rotation
        self.use_normalization = use_normalization
        self.offset = 0

        self.rotation_matrix = None
        if use_rotation:
            self.rotation_matrix = generate_rotation_matrix(head_dim, seed=seed)
            mx.eval(self.rotation_matrix)

        self.keys = None
        self.values = None
        self.key_norms = None
        self.value_norms = None

    def _ensure_capacity(self, batch_size, num_kv_heads, num_steps, key_head_dim, value_head_dim, dtype):
        """Pre-allocate or expand storage following the MLX cache growth pattern."""
        previous_offset = self.offset
        if self.keys is not None and (previous_offset + num_steps) <= self.keys[0].shape[-2]:
            return

        new_steps = (self.step + num_steps - 1) // self.step * self.step
        shape = (batch_size, num_kv_heads, new_steps)

        def init_quant(dim):
            packed_dim = dim * self.bits // 32
            return (
                mx.zeros((*shape, packed_dim), dtype=mx.uint32),
                mx.zeros((*shape, dim // self.group_size), dtype=dtype),
                mx.zeros((*shape, dim // self.group_size), dtype=dtype),
            )

        def expand_quant(x):
            new_x = mx.zeros((*shape, x.shape[-1]), dtype=x.dtype)
            return mx.concatenate([x, new_x], axis=-2)

        if self.keys is not None:
            if previous_offset % self.step != 0:
                self.keys, self.values = tree_map(
                    lambda x: x[..., :previous_offset, :],
                    (self.keys, self.values),
                )

            self.keys, self.values = tree_map(expand_quant, (self.keys, self.values))

            if self.use_normalization and self.key_norms is not None:
                key_expansion = mx.zeros((batch_size, num_kv_heads, new_steps), dtype=dtype)
                value_expansion = mx.zeros((batch_size, num_kv_heads, new_steps), dtype=dtype)
                key_norms = (
                    self.key_norms
                    if previous_offset % self.step == 0
                    else self.key_norms[:, :, :previous_offset]
                )
                value_norms = (
                    self.value_norms
                    if previous_offset % self.step == 0
                    else self.value_norms[:, :, :previous_offset]
                )
                self.key_norms = mx.concatenate([key_norms, key_expansion], axis=-1)
                self.value_norms = mx.concatenate([value_norms, value_expansion], axis=-1)
        else:
            self.keys = init_quant(key_head_dim)
            self.values = init_quant(value_head_dim)
            if self.use_normalization:
                self.key_norms = mx.zeros((batch_size, num_kv_heads, new_steps), dtype=dtype)
                self.value_norms = mx.zeros((batch_size, num_kv_heads, new_steps), dtype=dtype)

    def _normed_quant(self, quant_tuple, norms):
        """Bake norms into quantized scales and biases."""
        data, scales, biases = quant_tuple
        time_steps = self.offset
        baked_norms = norms[:, :, :time_steps, None]
        return (
            data[:, :, :time_steps, :],
            scales[:, :, :time_steps, :] * baked_norms,
            biases[:, :, :time_steps, :] * baked_norms,
        )

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        """Quantize new KV pairs, append them, and return the populated cache."""
        batch_size, num_kv_heads, num_steps, key_head_dim = keys.shape
        value_head_dim = values.shape[-1]
        previous_offset = self.offset

        self._ensure_capacity(
            batch_size,
            num_kv_heads,
            num_steps,
            key_head_dim,
            value_head_dim,
            keys.dtype,
        )

        if not self.use_normalization:
            keys_to_quantize = keys @ self.rotation_matrix.T if self.use_rotation else keys
            values_to_quantize = values @ self.rotation_matrix.T if self.use_rotation else values

            key_quant = mx.quantize(keys_to_quantize, group_size=self.group_size, bits=self.bits)
            value_quant = mx.quantize(values_to_quantize, group_size=self.group_size, bits=self.bits)

            self.offset += num_steps
            for index in range(len(self.keys)):
                self.keys[index][..., previous_offset:self.offset, :] = key_quant[index]
                self.values[index][..., previous_offset:self.offset, :] = value_quant[index]

            return (
                tree_map(lambda x: x[..., :self.offset, :], self.keys),
                tree_map(lambda x: x[..., :self.offset, :], self.values),
            )

        normalized_keys, key_norms = safe_normalize(keys)
        normalized_values, value_norms = safe_normalize(values)

        keys_to_quantize = normalized_keys @ self.rotation_matrix.T if self.use_rotation else normalized_keys
        values_to_quantize = normalized_values @ self.rotation_matrix.T if self.use_rotation else normalized_values

        key_quant = mx.quantize(keys_to_quantize, group_size=self.group_size, bits=self.bits)
        value_quant = mx.quantize(values_to_quantize, group_size=self.group_size, bits=self.bits)

        self.offset += num_steps
        for index in range(len(self.keys)):
            self.keys[index][..., previous_offset:self.offset, :] = key_quant[index]
            self.values[index][..., previous_offset:self.offset, :] = value_quant[index]

        self.key_norms[:, :, previous_offset:self.offset] = key_norms.squeeze(-1)
        self.value_norms[:, :, previous_offset:self.offset] = value_norms.squeeze(-1)

        return (
            self._normed_quant(self.keys, self.key_norms),
            self._normed_quant(self.values, self.value_norms),
        )

    def make_mask(self, num_tokens, return_array=False, window_size=None, **kwargs):
        return make_causal_mask(self.offset, num_tokens, return_array, window_size)

    @property
    def state(self):
        if self.keys is None:
            return []
        parts = list(tree_map(lambda x: x[..., :self.offset, :], self.keys))
        parts += list(tree_map(lambda x: x[..., :self.offset, :], self.values))
        if self.use_normalization and self.key_norms is not None:
            parts += [self.key_norms[:, :, :self.offset], self.value_norms[:, :, :self.offset]]
        return parts

    @state.setter
    def state(self, value):
        pass

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, value):
        pass

    def is_trimmable(self):
        return True

    def trim(self, amount):
        amount = min(self.offset, amount)
        self.offset -= amount
        return amount

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0

        time_steps = self.offset
        total = 0
        for item in self.keys:
            per_step = item.nbytes / max(item.shape[-2], 1)
            total += int(per_step * time_steps)
        for item in self.values:
            per_step = item.nbytes / max(item.shape[-2], 1)
            total += int(per_step * time_steps)
        if self.use_normalization and self.key_norms is not None:
            total += time_steps * self.key_norms[:, :, :1].nbytes
            total += time_steps * self.value_norms[:, :, :1].nbytes
        return total
