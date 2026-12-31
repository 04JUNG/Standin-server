"""Optional CPU acceleration for the exhaustive projection search.

The serving image builds a local shared object. Keep NumPy as the reference
path on other architectures, different BLAS reductions, and small galleries.
"""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _load():
    path = Path(__file__).with_name('libpose_views.so')
    if not path.is_file():
        return None
    try:
        flags = Path('/proc/cpuinfo').read_text().split('\n\n', 1)[0].split()
        if not {'avx2', 'fma'}.issubset(flags):
            return None
        lib = ctypes.CDLL(str(path))
        for fn, pointers in ((lib.align_views, 5), (lib.score_views, 6), (lib.stretch_views, 6)):
            fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * pointers
            fn.restype = None
        return lib
    except (OSError, AttributeError):
        return None


@lru_cache(maxsize=16)
def _same_reduction(joints, poses, stretch):
    # Check the actual row reduction used on this machine. Some BLAS builds
    # group float32 accumulators differently even for equally sized vectors.
    if stretch and joints not in (6, 12):
        return False
    if stretch:
        # BLAS uses a distinct scalar loop for the tail. The caller scores
        # that slice through the original NumPy implementation.
        poses -= poses % 16
        if poses < 32:
            return False
    rng = np.random.default_rng(6391)
    rows = rng.standard_normal((poses, joints), dtype=np.float32)
    w = rng.random(joints, dtype=np.float32)
    products = (rows * w).T
    if stretch:
        expected = rows @ w
        if joints == 6:
            a, b, c, d, e, f = products
            reference = ((a + b) + (c + d)) + (e + f)
        else:
            fused = rows[:, 4:8].astype(np.float64) * w[4:8] + products[:4].T
            a, b, c, d = fused.astype(np.float32).T + products[8:]
            reference = (a + b) + (c + d)
    else:
        expected = np.einsum('ij,j->i', rows, w)
        a, b, c, d = (sum(products[k::4]) for k in range(4))
        reference = (a + b) + (c + d)
    return np.array_equal(reference, expected)


def score(axes, selected, weights, query, shape, *, max_roll, roll_penalty, stretch=False):
    """Return all costs and validity flags, or None for NumPy fallback."""
    lib = _load()
    views, poses = shape
    n = views * poses
    joints = len(selected)
    if (lib is None or n < 4096 or not 4 <= joints <= 13
            or axes.shape != (2, 17, n) or axes.dtype != np.float32
            or not axes.flags.c_contiguous or axes.size >= 2**31
            or weights.shape != (joints,) or query.shape != (joints, 2)
            or weights.dtype != np.float32 or query.dtype != np.float32
            or not np.isfinite(query).all() or not np.isfinite(weights).all()
            or not _same_reduction(joints, poses, stretch)):
        return None
    indices = np.ascontiguousarray(selected, dtype=np.int32)
    if indices.shape != (joints,) or indices.min() < 0 or indices.max() >= 17:
        return None
    x, y = axes
    qx, qy = query.T
    factors = np.ascontiguousarray([weights, qx * weights, qy * weights, qx, qy])
    costs = np.empty(n, dtype=np.float32)
    valid = np.empty(n, dtype=bool)
    block = 32768
    scratch = np.empty(5 * block, dtype=np.float32)
    for i in range(0, n, block):
        count = min(n - i, block)
        offset = i * costs.itemsize
        args = (count, n, joints, indices.ctypes.data, factors.ctypes.data,
                x.ctypes.data + offset, y.ctypes.data + offset, scratch.ctypes.data)
        lib.align_views(*args)
        _, _, dot, cross, norm = scratch[:5 * count].reshape(5, count)
        valid[i:i + count] = norm > 1e-6
        # Keep the exact NumPy trigonometric functions and clipping rules.
        angle = np.clip(np.arctan2(cross, dot), -max_roll, max_roll)
        sn, cs = np.sin(angle), np.cos(angle)
        if not stretch:
            norm[:] = np.maximum(dot * cs + cross * sn, 0.) / np.maximum(norm, 1e-6)
        dot[:], cross[:] = cs, sn
        target = costs.ctypes.data + offset
        if stretch:
            lib.stretch_views(*args, target)
            # The stretch kernel returns the horizontal scale in the norm row.
            costs[i:i + count] += .040 * np.abs(angle) + .055 * np.abs(np.log(norm))
        else:
            lib.score_views(*args, target)
            costs[i:i + count] += roll_penalty * np.abs(angle)
    return costs.reshape(shape), valid.reshape(shape)
