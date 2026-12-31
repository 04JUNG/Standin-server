"""Neutral shape adjustments shared by the isolated Blender controllers.

The release builder appends this module to each verified controller so that
the converter can still load a single, content-addressed Python file.
"""

import numpy as np


def _ramp(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def compact_bust(points, old_small):
    """Rest-space displacement in metres for the 0.4.0 female mesh."""
    x, y, z = points.T
    ax = abs(x)
    # Fade out before the sternum, axilla, back, collar and abdomen. Contract
    # each side around its own attachment. A slight lift follows the lower rim.
    front = _ramp(.030, .067, -y)
    front *= _ramp(1.175, 1.225, z) * (1 - _ramp(1.341, 1.406, z))
    front *= 1 - _ramp(.125, .169, ax)
    support = front * _ramp(.004, .035, ax)
    support *= np.exp(-((ax - .078) / .076) ** 2 - ((z - 1.275) / .083) ** 2)
    delta = np.zeros_like(points)
    delta[:, 0] = (.078 * np.sign(x) - x) * .30 * support
    delta[:, 2] = (1.290 - z) * .34 * support
    # Round the tip as the footprint contracts, preserving the curvature
    # between the sternum and the new, smaller anterior cap.
    cap = np.exp(-((ax - .078) / .033) ** 2 - ((z - 1.274) / .025) ** 2)
    delta[:, 1] = old_small[:, 1] * .48 * front + .002 * cap * _ramp(.06, .09, -y)
    return delta


def regional_weights(c, original, regions):
    """Keep global mass and allow a signed adjustment at zero global gain."""
    weights = original(c)
    lower = {r: c['detail_' + r.lower()] for r in regions if c['detail_' + r.lower()] < 0}
    if lower:
        # The previous clamp discarded the entire negative half of each
        # slider at rest. Retain the parent's sex-specific gains and bulk.
        neutral = original({**c, **{'detail_' + r.lower(): 0. for r in lower}})
        for region, offset in lower.items():
            key = 'BODY_Muscle_' + region
            weights[key] = neutral[key] + offset

    # First consume the added fat, then use the sculpted slim target for
    # just this region. Inverting a fat target can cave in the abdomen.
    fat = max(0., c['physique'])
    for region in ('Torso', 'Arms', 'Legs'):
        remaining = fat + c['fat_' + region.lower()]
        weights['BODY_Slim_' + region] += max(0., -remaining)

    if 'fat_distribution' in c:
        # The base body has soft tissue even when no extra fat was added.
        # Keep the original distribution of added fat and transfer some of
        # the baseline volume between abdomen and lower body as well.
        d = c['fat_distribution']
        weights['BODY_Fat_Abdomen'] += .21 * max(0., -d)
        weights['BODY_Fat_Torso'] -= .075 * max(0., d)
        weights['BODY_Fat_Legs'] += .085 * d
        small = max(0., -c['breast_size'])
        if c['breast_projection'] < 0:
            weights['BODY_BreastProjection'] *= 1 - .60 * small
        weights['BODY_BreastSmall'] = 0.
    return weights


def adjusted_compute(parent, source_mesh, objects_for_scene, warp_points, guard):
    def compute(c, scene=None):
        result, weights, reference = parent(c, scene)
        small = -c.get('breast_size', 0.)
        if small <= 0:
            return result, weights, reference
        source = source_mesh(scene)
        if 'compact_bust' not in source:
            delta = compact_bust(source['co'], source['deltas']['BODY_BreastSmall'])
            mask = np.any(delta != 0, axis=1)
            source['compact_bust'] = mask, delta[mask]
        mask, delta = source['compact_bust']
        # Transport the local displacement through the same proportions as
        # the rig. Keep the verified source keys and the neutral body intact.
        target = result.copy()
        target[mask] += (warp_points(source['co'][mask] + small * delta, c,
                                     objects_for_scene(scene)[0]) - reference[mask])
        target = guard(source, reference, target, max_iterations=30, max_rings=6)
        return target, weights, reference

    return compute
