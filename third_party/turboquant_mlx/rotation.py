"""Rotation helpers vendored from turboquant-mlx.

Upstream reference:
- https://github.com/sharpner/turboquant-mlx
- pinned commit: aca1ceb734f75d2646b3d0178f4bd11eac185445
"""

import mlx.core as mx


def generate_rotation_matrix(head_dim: int, seed: int = 42) -> mx.array:
    """Generate an orthogonal rotation matrix using QR decomposition."""
    mx.random.seed(seed)
    gaussian = mx.random.normal((head_dim, head_dim))
    mx.eval(gaussian)

    qr_q, qr_r = mx.linalg.qr(gaussian, stream=mx.cpu)
    mx.eval(qr_q)

    diag_sign = mx.sign(mx.diag(qr_r))
    rotation = qr_q * diag_sign[None, :]
    mx.eval(rotation)
    return rotation


def safe_normalize(x: mx.array, axis: int = -1, eps: float = 1e-8) -> tuple[mx.array, mx.array]:
    """Normalize vectors while preserving zero vectors safely."""
    norms = mx.linalg.norm(x, axis=axis, keepdims=True)
    safe_norms = mx.where(norms < eps, mx.ones_like(norms), norms)
    return x / safe_norms, norms
