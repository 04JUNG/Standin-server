"""Regression checks for exact search scores and request-local reuse."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.experimental.search_recall import fitted_geometry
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


def test_outline_reuse_is_scoped_to_one_request_and_exact_view():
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
    assert len(calls) == 5
