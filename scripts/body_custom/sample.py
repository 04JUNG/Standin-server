"""Run inside Blender with --factory-startup --disable-autoexec."""

import importlib.util
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def sample(directory, sex, export):
    plan = json.loads((directory / f'{sex}.json').read_text(encoding='utf-8'))
    bpy.ops.wm.open_mainfile(filepath=plan['blend'], use_scripts=False)
    loader = importlib.util.spec_from_file_location('shape_controller', plan['controller'])
    body = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(body)
    body.register()
    if body.VERSION != plan['rules']:
        raise ValueError(body.VERSION)
    base = plan['base']
    ranges = plan['controls']
    source = body.source()
    body.preview_compute(base)
    indices, weights = body.ANATOMY_CACHE['lod']
    results = {}
    report = {}

    def check(name, changes):
        c = body.normalize({**base, **changes})
        points, _, ref = body.compute(c)
        metrics = body.geometry_metrics(points, ref, source['faces'])
        if not metrics['finite'] or metrics['degenerate_faces'] or metrics['reversed_faces']:
            raise ValueError((name, metrics))
        if abs(metrics['sole_z_mm']) > .03:
            raise ValueError((name, 'feet off ground', metrics))
        preview = np.einsum('ni,nij->nj', weights, points[indices])
        results[name] = preview
        mm = np.linalg.norm(preview - results['base'], axis=1).max() * 1000
        report[name] = dict(metrics, controls=changes, max_delta_mm=float(mm))
        print(name, round(mm, 4), flush=True)
        if changes and mm < .1:
            raise ValueError('inactive control: ' + name)

    check('base', {})
    changed = [k for k in ranges if k.startswith('detail_') or k in
               ('fat_torso', 'fat_arms', 'fat_legs', 'fat_distribution', 'breast_size')]
    for key in changed:
        check(key, {key: ranges[key]['min']})
    if sex == 'female':
        check('hip_distribution', {'fat_distribution': 1.})
        check('projection', {'breast_size': -1., 'breast_projection': -1.})
    np.savez(directory / f'{sex}.npz', **results)
    if sex == 'female':
        for value in (-.75, -.5, -.25, .5, 1.):
            check(str(value), {'breast_size': value})
        for sign in (-1, 1):
            for size in (-1, 1):
                check(f'bust-{size}-{sign}', dict(breast_size=size, breast_width=sign,
                      breast_height=sign, breast_spacing=-sign, breast_projection=sign,
                      fat_gain=max(0, sign), physique=.6 * sign, chest_width=sign))
    for sign in (-1, 1):
        check(f'mixed-{sign}', {k: spec['max' if sign > 0 else 'min']
                               for k, spec in ranges.items()})
    check('regional', dict(muscle=.75, physique=.3, detail_upperarm=-.4, detail_thigh=.35,
                           fat_torso=-.25, fat_legs=.2, shoulders=.5, arm_length=-.35))
    np.savez(directory / f'{sex}-checks.npz', **results)
    (directory / f'{sex}-checks.json').write_text(json.dumps(report, indent=2))
    if export:
        for name in (['breast_size', 'regional'] if sex == 'female' else ['regional']):
            body.set_controls({**base, **report[name]['controls']})
            folder = body.export_fixed(directory / 'fbx')
            print('Verified FBX', sex, name, folder, flush=True)


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:]
    sample(Path(args[0]), args[1], '--export' in args)
