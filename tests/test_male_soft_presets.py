import numpy as np
import pytest

from scripts.character_upgrade.soft_tissue import sculpt, tissue_controller, tissue_weights


def test_two_mass_anchors_interpolate_without_changing_lean_bodies():
    assert tissue_weights(-.6, 1.) == (0., 0.)
    assert tissue_weights(0., 1.) == (0., 0.)
    assert tissue_weights(.5, 1.) == (.5, 0.)
    assert tissue_weights(1., 1.) == (1., 0.)
    assert tissue_weights(1.35, 1.) == pytest.approx((.5, .5))
    assert tissue_weights(1.7, 1.1) == pytest.approx((0., 1.1))


def test_soft_volume_adds_more_to_belly_than_chest_and_preserves_extremities():
    # In metres, from the rest landmarks of the approved T pose.
    points = np.array([[0., -.08, 1.045], [.07, -.09, 1.245], [.13, 0., 1.045],
                       [.30, .04, 1.385], [0., 0., 1.60], [.74, .05, 1.33],
                       [.09, 0., .06], [.01, .01, .86]])
    s = {'names': ['Spine', 'LeftArm', 'Head', 'LeftHand', 'LeftFoot', 'Hips'],
         'W': np.eye(6)[[0, 0, 0, 1, 2, 3, 4, 5]]}
    previous = points.copy()
    previous[3, 2] += .055

    def sample(heavy):
        return sculpt(s, points, previous, heavy, lambda _, x, n: x)

    soft, full = sample(0), sample(1)
    for result in (soft, full):
        assert result[0, 1] < result[1, 1] < points[1, 1]
        assert result[3, 2] < previous[3, 2]
        np.testing.assert_array_equal(result[4:], previous[4:])
    assert full[0, 1] < soft[0, 1] < points[0, 1]
    assert full[2, 0] > soft[2, 0] > points[2, 0]


def test_cached_offsets_preserve_subsequent_slider_edits_and_reset(monkeypatch):
    from scripts.character_upgrade import soft_tissue
    cache = {}
    anchors = [dict(physique=fat, height_cm=170.) for fat in (1., 1.7)]

    def parent(c, scene):
        return np.full((1, 3), c.get('muscle', 0.)), {}, np.zeros((1, 3))

    def offset(s, rest, current, heavy, relax):
        return current + (2 if heavy else 1)

    monkeypatch.setattr(soft_tissue, 'sculpt', offset)
    compute = tissue_controller(parent, lambda scene: cache, None,
                                lambda s, body, target, **kwargs: target, anchors)
    np.testing.assert_allclose(compute(anchors[0])[0], 1.)
    np.testing.assert_allclose(compute(dict(physique=1.35, height_cm=187., muscle=.2))[0], 1.85)
    np.testing.assert_allclose(compute(dict(physique=0., height_cm=170.))[0], 0.)
    np.testing.assert_allclose(compute(anchors[1])[0], 2.)
    assert len(cache) == 2
