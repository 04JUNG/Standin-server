import numpy as np
import pytest

from scripts.body_custom.adjustments import compact_bust, regional_weights
from scripts.body_custom.surface import local_guard


def test_small_contracts_both_sides_and_keeps_the_front_convex():
    left = np.array([[.078, -.110, 1.274], [.125, -.083, 1.265],
                     [.075, -.087, 1.230], [.075, -.081, 1.331]])
    points = np.vstack([left, left * [-1, 1, 1], [0, -.092, 1.275],
                        [.078, .088, 1.274], [.22, -.03, 1.30], [.08, -.08, 1.05]])
    old = np.zeros_like(points)
    old[:8, 1] = [.034, .011, .012, .012] * 2
    # The original mesh also recedes at the centerline. Its width and height
    # stay fixed while the two lateral attachment areas contract.
    old[8, 1] = .017
    delta = compact_bust(points, old)
    assert delta[1, 0] < 0 and delta[2, 2] > 0 and delta[3, 2] < 0
    np.testing.assert_allclose(delta[:4] * [-1, 1, 1], delta[4:8])
    np.testing.assert_array_equal(delta[8, [0, 2]], 0)
    assert 0 < delta[8, 1] < old[8, 1]
    np.testing.assert_allclose(delta[-3:], 0, atol=1e-12)
    small = points + delta
    assert points[0, 1] < small[0, 1] < small[8, 1]
    assert small[0, 1] < min(small[1:4, 1])


@pytest.mark.parametrize('mass', [0., .15, .6])
def test_regional_controls_cross_zero_and_retain_global_mass(mass):
    def parent(c):
        return {'BODY_Muscle_Chest': max(0., .2 + c['detail_chest']),
                'BODY_Slim_Arms': 0., 'BODY_Slim_Legs': 0., 'BODY_Slim_Torso': 0.,
                'BODY_Fat_Arms': max(0., mass + c['fat_arms'])}

    base = dict(physique=mass, detail_chest=0., fat_torso=0., fat_arms=0., fat_legs=0.)
    assert regional_weights(base, parent, ['Chest']) == parent(base)
    weights = regional_weights(dict(base, detail_chest=-.4, fat_arms=-.3), parent, ['Chest'])
    assert weights['BODY_Muscle_Chest'] == pytest.approx(-.2)
    assert weights['BODY_Fat_Arms'] - weights['BODY_Slim_Arms'] == pytest.approx(mass - .3)
    assert weights['BODY_Slim_Legs'] == weights['BODY_Slim_Torso'] == 0


def test_repair_preserves_translation_and_leaves_unrelated_vertices_alone():
    base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 2.]])
    s = {'faces': np.array([[0, 1, 2]])}
    guard = local_guard(lambda *args, **kwargs: pytest.fail('unexpected fallback'))
    target = base + [5., 2., 0.]
    assert guard(s, base, target) is target
    target[2, 1] = 1.9
    corrected = guard(s, base, target)
    a, b, c = corrected[:3]
    assert np.cross(b - a, c - a)[2] > 0
    np.testing.assert_allclose(corrected[:3].mean(0), target[:3].mean(0))
    np.testing.assert_array_equal(corrected[-1], target[-1])
