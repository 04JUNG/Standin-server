"""Soft-tissue correctives for the approved male 0.8.0 rest mesh, in metres.

The release builder appends this file to the pinned Blender controller.
"""
import numpy as np


def ramp(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t*t*(3 - 2*t)


def sculpt(source_mesh, reference, current, heavy, relax):
    """Start with the unflexed surface and build broad, low-frequency mass."""
    s = source_mesh
    x, y, z = reference.T
    ax = abs(x)

    def weight(*parts):
        return s['W'][:, [i for i, n in enumerate(s['names']) if n.endswith(parts)]].sum(1)

    torso = weight('Hips', 'Spine', 'Spine1', 'Spine2')
    arm = weight('LeftArm', 'RightArm')
    forearm = weight('LeftForeArm', 'RightForeArm')
    thigh = weight('LeftUpLeg', 'RightUpLeg')
    calf = weight('LeftLeg', 'RightLeg')
    protected = s['W'][:, [i for i, n in enumerate(s['names'])
                            if any(k in n for k in ('Head', 'Neck', 'Hand', 'Foot', 'Toe'))]].sum(1)
    keep = (1 - ramp(.001, .15, protected))*ramp(.14, .24, z)
    keep *= 1 - (1 - ramp(.022, .063, ax))*(1 - ramp(.88, .965, z))

    # Low-pass the resting surface first. Following the old surface normals
    # would magnify each abdominal ridge and the lower edge of the pecs.
    rest = relax(s, reference, 24)
    diff = current - reference
    limb = arm + forearm + thigh + calf
    amount = np.clip(.9*torso + .72*limb, 0, .95)
    q = reference + (rest - reference)*amount[:, None]
    # Keep the joint transitions of the original field, but remove the sharp
    # upper-arm peak. Support the underside continuously through the elbow.
    q += diff*(1 - (.32 + .31*heavy)*arm - .26*forearm)[:, None]
    q[:, 2] -= (.005 + .004*heavy)*(arm + .35*forearm)
    q[:, 1] += (.008 + .007*heavy)*np.tanh((y - .045)/.04)*(arm + .45*forearm)
    q[:, 2] += .006*np.tanh((z - 1.34)/.04)*(arm + .35*forearm)

    # Round the arm with a gradual taper rather than a second deltoid bulge.
    along = ramp(.21, .29, ax)*(1 - ramp(.53, .67, ax))
    cover_arm = along*ramp(.35, .9, arm + forearm)
    arm_radius = .054 + .011*heavy - (.013 + .005*heavy)*ramp(.26, .48, ax)
    ay, az = q[:, 1] - .045, q[:, 2] - (1.335 - .005*heavy)
    r = np.maximum(np.hypot(ay, az), .02)
    q[:, 1] += .67*cover_arm*ay*(arm_radius*1.06/r - 1)
    q[:, 2] += .67*cover_arm*az*(arm_radius/r - 1)

    # Rounded trunk cross sections. Blend into the pelvis, axilla and back
    # without projecting the limbs or the groin onto the torso.
    def bell(center, width):
        return np.exp(-((z - center)/width)**2)

    belly = bell(1.042, .132)
    chest = bell(1.25, .091)
    hip = bell(.873, .104)
    depth = .137 + .023*heavy + (.032 + .023*heavy)*belly + .013*hip
    width = .165 + .028*heavy + (.018 + .010*heavy)*belly + .012*hip + .014*chest
    center = .015 - (.025 + .015*heavy)*belly + .012*chest
    u, v = q[:, 0]/width, (q[:, 1] - center)/depth
    radius = np.maximum(np.hypot(u, v), .35)
    front = 1 - ramp(-.055, .045, y)
    cover = ramp(.816, .963, z)*(1 - ramp(1.235, 1.36, z))*ramp(.45, .94, torso)
    blend = cover*(.68 + .24*front)
    q[:, 0] += blend*(width*u/radius - q[:, 0])
    q[:, 1] += blend*(center + depth*v/radius - q[:, 1])
    # A shallow chest drape and a single lower abdominal arc.
    q[:, 1] -= .020*front*chest*np.exp(-((ax - .069)/.079)**2)*torso
    q[:, 2] -= front*torso*(.005*chest + (.003 + .004*heavy)*belly)
    q[:, 0] += (.004 + .002*heavy)*np.tanh(x/.09)*hip*torso
    q[:, 1] += (.010 + .008*heavy)*hip*(1 - front)*(torso + thigh)
    # Add to the outside and back of the thigh, preserving inner-leg space.
    upper = bell(.748, .157)*thigh
    q[:, 0] += (.015 + .012*heavy)*np.tanh(x/.09)*upper
    q[:, 1] += (.017 + .015*heavy)*np.tanh((y - .01)/.055)*upper
    # Relax the actual surface, not just its displacement. The densely
    # tessellated trunk needs a wider filter than the arms and legs.
    short = relax(s, q, 13)
    wide = relax(s, short, 24)
    core = ramp(.15, .85, torso)*ramp(.73, .91, z)
    soft = short + (wide - short)*core[:, None]
    target = q + (soft - q)*np.minimum(.99, .98*torso + .8*limb + .65*weight('LeftShoulder', 'RightShoulder'))[:, None]
    # Keep a subtle navel landmark and round off the lower flank into the hip.
    tx = target[:, 0]
    target[:, 1] += .0025*front*torso*bell(1.037, .013)*np.exp(-(tx/.018)**2)
    target[:, 0] -= (.005 + .004*heavy)*np.tanh(tx/.095)*bell(.946, .068)*torso
    target[:, 1] -= (.004 + .007*heavy)*front*torso*bell(1.062, .115)
    return current + (target - current)*keep[:, None]


def tissue_weights(physique, height_ratio):
    """Weights shared with the desktop's bilinear physique/height grid."""
    t = min(1., max(0., (physique - 1.) / .7))
    return (min(1., max(0., physique)) - t)*height_ratio, t*height_ratio


def tissue_controller(parent, get_source, relax, guard, anchors):
    """Apply the two measured offsets only to this pair of preset assets."""
    def compute(c, scene=None):
        body, weights, rest = parent(c, scene)
        factors = tissue_weights(c['physique'], c['height_cm'] / anchors[0]['height_cm'])
        if not any(factors):
            return body, weights, rest
        s = get_source(scene)
        target = body.copy()
        for heavy, factor in enumerate(factors):
            if factor == 0:
                continue
            key = ('soft_tissue', heavy)
            if key not in s:
                controls = anchors[heavy]
                if c == controls:
                    original, ref = body, rest
                else:
                    original, _, ref = parent(controls, scene)
                s[key] = sculpt(s, ref, original, heavy, relax) - original
            target += factor*s[key]
        target = guard(s, body, target, max_iterations=30, max_rings=6, normal_reference=rest)
        return target, weights, rest

    return compute
