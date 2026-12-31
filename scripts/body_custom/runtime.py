"""Re-fit changed controls in the anatomy SSR2 tables without retraining unrelated axes."""

import json
import struct

import numpy as np


def _read(path):
    data = path.read_bytes()
    magic, size = struct.unpack_from('<4sI', data)
    if magic != b'SSR2':
        raise ValueError('Expected sampled runtime')
    h = json.loads(data[8:8 + size])
    arrays = {a['name']: np.frombuffer(data, a['dtype'], a['length'], 8 + size + a['offset'])
              for a in h['arrays']}
    return h, arrays


def _write(path, header, arrays):
    payload = bytearray()
    for spec in header['arrays']:
        data = arrays[spec['name']].astype(spec['dtype'], copy=False)
        spec.update(length=data.size, offset=len(payload))
        payload.extend(data.tobytes())
    h = json.dumps(header, separators=(',', ':'), allow_nan=False).encode()
    h += b' ' * (-len(h) % 4)
    if 8 + len(h) + len(payload) > 32 * 1024**2:
        raise ValueError('SSR2 exceeds the client asset budget')
    path.write_bytes(struct.pack('<4sI', b'SSR2', len(h)) + h + payload)


def _compress(coef, fields, count):
    # PCA of rows = coef @ fields. Form only the small Gram matrix, never
    # the full sample-by-vertex matrix. The added directions are not orthogonal.
    gram = fields @ fields.T
    values, vectors = np.linalg.eigh(coef @ gram @ coef.T)
    singular = np.sqrt(values[-count:][::-1])
    if not np.all(singular > 0):
        raise ValueError('Insufficient independent samples')
    directions = vectors[:, -count:][:, ::-1]
    basis = ((directions.T @ coef) / singular[:, None]) @ fields
    scale = np.max(abs(basis), axis=1) / 32767
    return directions * singular, np.rint(basis / scale[:, None]), scale


def refit(original, output, plan, samples):
    h, arrays = _read(original)
    model = h['models']['BASE']
    axes = {a['key']: a for a in model['axes']}
    old = h['basisCount']
    # Each additional column is a *measured* endpoint in the same LOD.
    names = [k for k in samples if k != 'base']
    fields = np.vstack([arrays['basis'].reshape(old, -1) * arrays['basisScale'][:, None],
                        *[(samples[k] - samples['base']).ravel() for k in names]])
    coef = np.pad(arrays['coef'].reshape(-1, old).astype(float), ((0, 0), (0, len(names))))
    unit = dict(zip(names, np.eye(len(fields))[old:]))
    for key in names:
        if key not in axes:
            continue
        axis = axes[key]
        for row, value in enumerate(axis['knots'], axis['offset']):
            if value < 0:
                coef[row] = unit[key] * (value / axis['knots'][0])
            elif key == 'fat_distribution':
                coef[row] = value * unit['hip_distribution']

    # Replace legacy interactions that assumed a zero response below neutral.
    def pair(a, b, grid_a, grid_b, fn):
        nonlocal coef
        model['pairs'] = [p for p in model['pairs'] if {p['a'], p['b']} != {a, b}]
        model['pairs'].append(dict(a=a, b=b, ga=grid_a, gb=grid_b, offset=len(coef)))
        coef = np.vstack([coef, *[fn(x, y) for x in grid_a for y in grid_b]])

    for key in ('fat_torso', 'fat_arms', 'fat_legs'):
        axis = axes[key]
        limit = axis['knots'][-1]
        gain = coef[axis['offset'] + len(axis['knots']) - 1] / limit
        slim = unit[key] / limit
        # A negative regional adjustment removes added fat first. Only the
        # remainder uses the slim field. Sample the knee at each slider knot.
        grid = [x for x in axis['knots'] if x >= 0]
        pair('physique', key, grid, [-x for x in reversed(grid)],
             lambda mass, offset: -min(mass, -offset) * (gain + slim))
    if 'breast_size' in axes:
        axis = axes['breast_projection']
        correction = unit['projection'] - unit['breast_size'] - coef[axis['offset']]
        pair('breast_size', 'breast_projection', [-1, 0], [-1, 0],
             lambda size, projection: size * projection * correction)

    # The Blender warp scales each displacement with stature. Keep the
    # existing nonlinear pairs, and supply this term for local adjustments.
    height = plan['base']['height_cm']
    limits = plan['controls']['height_cm']
    for key, axis in axes.items():
        if not (key.startswith('detail_') or key.startswith('breast_') or
                key.startswith('fat_') or key in ('waist', 'thigh', 'calf', 'glute',
                                                  'chest_width', 'chest_depth', 'pelvis')):
            continue
        if key == 'fat_gain':
            continue
        knots = axis['knots']
        ends = {v: coef[axis['offset'] + knots.index(v)] for v in (knots[0], 0., knots[-1])}
        pair('height_cm', key, [limits['min'], height, limits['max']], list(ends),
             lambda cm, value: (cm / height - 1) * ends[value])

    # Remove replaced tables, then repack to stay below 32 MiB.
    rows = [coef[model['base']]]
    model['base'] = 0
    for table in model['axes'] + model['pairs']:
        n = len(table['knots']) if 'knots' in table else len(table['ga']) * len(table['gb'])
        start = table['offset']
        table['offset'] = len(rows)
        rows.extend(coef[start:start + n])
    count = old + 2
    arrays['coef'], arrays['basis'], arrays['basisScale'] = _compress(np.asarray(rows), fields, count)
    h.update(rules=plan['rules'], basisCount=count, coefCount=len(rows), guardFolds=True)
    h['source']['controllerSha256'] = plan['controller_sha256']
    _write(output, h, arrays)
