"""Regression checks for exact search scores and request-local reuse."""
from types import SimpleNamespace
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from src.experimental.search_recall import fitted_geometry
from src.experimental.search_recall import view_kernel
from src.experimental.search_recall.relational_projection_probe import RelationalProjection
from src.experimental.search_recall.outline_ranking import OutlineRanking
from src.search_computation import share_search_computation


def reference_fit(gallery, query, weights):
    """Original dense calculation, including the strided dot products."""
    gallery -= np.einsum('cpjd,j->cpd', gallery, weights)[..., None, :]
    gx, gy = gallery[..., 0], gallery[..., 1]
    qx, qy = query.T
    dot = gx @ (qx * weights) + gy @ (qy * weights)
    cross = gx @ (qy * weights) - gy @ (qx * weights)
    angle = np.clip(np.arctan2(cross, dot), -1.57, 1.57)
    sin, cos = np.sin(angle), np.cos(angle)
    norm = np.einsum('cpj,j->cp', gx * gx + gy * gy, weights)
    scale = np.maximum(dot * cos + cross * sin, 0.) / np.maximum(norm, 1e-6)
    fx = (gx * cos[..., None] - gy * sin[..., None]) * scale[..., None]
    fy = (gx * sin[..., None] + gy * cos[..., None]) * scale[..., None]
    residual = np.hypot(fx - qx, fy - qy)
    loss = np.minimum(residual, .7) + .45 * np.maximum(residual - .7, 0.)
    return np.einsum('cpj,j->cp', loss, weights) + .035 * np.abs(angle), norm > 1e-6


@pytest.mark.parametrize("selected", [range(5, 11), [5, 6, 7, 9, 11, 12, 14, 16], range(5, 17)])
@pytest.mark.parametrize("head", [False, True])
def test_blocked_projection_matches_dense_including_ties(monkeypatch, selected, head):
    rng = np.random.default_rng(173)
    xy = rng.standard_normal((5, 73, 17, 2), dtype=np.float32)
    centers = rng.standard_normal((5, 73, 2), dtype=np.float32)
    for values in (xy, centers):
        values[:, 0] = 0
        values[2] = values[0]
        values.setflags(write=False)
    fitter = fitted_geometry.FittedGeometry(SimpleNamespace(projections=xy))
    fitter.head_projections = centers
    joints = np.asarray(selected)
    gallery = xy[:, :, joints].copy()
    if head:
        gallery = np.concatenate((gallery, centers[:, :, None, :]), axis=2)
    weights = rng.random(gallery.shape[2], dtype=np.float32)
    weights /= weights.sum()
    query = rng.standard_normal((len(weights), 2), dtype=np.float32)
    expected, valid = reference_fit(gallery, query, weights)
    # Split in the middle of views and process the non-aligned last block.
    monkeypatch.setattr(fitted_geometry, '_FIT_BLOCK', 64)
    actual, ok = fitter._fit_views(joints, weights, query, 1.57, .035, head)
    np.testing.assert_array_equal(ok, valid)
    np.testing.assert_array_equal(actual.argmin(axis=0), expected.argmin(axis=0))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_library_outline_reuse_is_scoped_to_one_library_and_exact_view():
    ranking = OutlineRanking(SimpleNamespace(pose_ids=('a', 'b'), points=[1, 2]))
    calls = []

    def render(points, yaw, **kwargs):
        calls.append((points, yaw, kwargs))
        return np.zeros((5, 5), dtype=np.uint8), np.zeros((17, 2))

    ranking.render_pose = render
    ranking.line_mask = np.asarray
    view = SimpleNamespace(yaw=30, pitch=10, distance=None)
    with share_search_computation():
        first = ranking._outline(0, view, 224)
        assert ranking._outline(0, view, 224) is first
        ranking._outline(1, view, 224)
        ranking._outline(0, view, 256)
        view.distance = 3.
        ranking._outline(0, view, 224)
    with share_search_computation():
        ranking._outline(0, view, 224)
    assert len(calls) == 4
    other = OutlineRanking(SimpleNamespace(pose_ids=('a', 'b'), points=[3, 4]))
    other.render_pose = render
    other.line_mask = np.asarray
    other._outline(0, view, 224)
    assert len(calls) == 5 and calls[-1][0] == 3


@pytest.fixture(scope='module')
def native_library(tmp_path_factory):
    if view_kernel._load() is not None:
        return view_kernel._load()
    if (sys.platform != 'linux' or not shutil.which('gcc')
            or 'avx2' not in Path('/proc/cpuinfo').read_text()):
        pytest.skip('optional Linux AVX2 kernel')
    target = tmp_path_factory.mktemp("kernel") / 'libpose_views.so'
    source = Path(view_kernel.__file__).with_suffix('.c')
    subprocess.run(['gcc', '-O3', '-fPIC', '-shared', '-mavx2', '-mfma', '-ffp-contract=off',
                    '-fno-math-errno', '-fno-trapping-math', '-fopenmp-simd',
                    '-o', str(target), str(source), '-lm'], check=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(view_kernel, '__file__', str(target.with_suffix('.py')))
        view_kernel._load.cache_clear()
        library = view_kernel._load()
        view_kernel._load.cache_clear()
        assert library is not None
        return library


@pytest.mark.parametrize('joints', [4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
def test_simd_costs_match_every_numpy_view(native_library, monkeypatch, joints):
    monkeypatch.setattr(view_kernel, '_load', lambda: native_library)
    rng = np.random.default_rng(171 + joints)
    shape = (19, 1747)
    xy = rng.standard_normal((*shape, 17, 2), dtype=np.float32)
    xy[0, 0] = 0
    xy[1] = xy[2]
    camera = SimpleNamespace(projections=xy, valid=np.ones(shape, dtype=bool))
    fitter = fitted_geometry.FittedGeometry(camera)
    selected = np.arange(4, 4 + joints)
    weights = rng.random(joints, dtype=np.float32)
    weights /= weights.sum()
    query = rng.standard_normal((joints, 2), dtype=np.float32)
    expected, valid = reference_fit(xy[:, :, selected].copy(), query, weights)
    actual = view_kernel.score(fitter._projection_axes, selected, weights, query, shape,
                               max_roll=1.57, roll_penalty=.035)
    if actual is None:
        assert not view_kernel._same_reduction(joints, shape[1], False)
    else:
        np.testing.assert_array_equal(actual[1], valid)
        np.testing.assert_array_equal(actual[0], expected)
    projection = RelationalProjection(camera, fitter)
    ref = projection._fit(selected, weights, query)
    np.testing.assert_array_equal(projection._score_views(selected, weights, query), ref)
