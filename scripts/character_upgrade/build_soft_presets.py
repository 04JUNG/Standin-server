"""Rebuild just the two soft male cards from the approved 0.8.0 release."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from build_sampled_runtime import write_ssr2
from check_sampled_runtime import read_ssr2, make_evaluator
from soft_tissue import tissue_weights

HERE = Path(__file__).resolve().parent
PRESETS = ('SOFT', 'FAT_MAX')
RULES = 'standin-body-0.8.1'
PARENT = 'ddf2cc25ce880c19ec031e8f481abf0d64a7ed1cc9abd0ba084e6375e9996e3c'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare(approved, original, out, header):
    src = approved / 'authoring/male'
    dest = out / 'authoring/male'
    if dest.resolve() == src.resolve() or out.resolve() == original.resolve():
        raise ValueError('Use a separate output directory')
    dest.mkdir(parents=True, exist_ok=True)
    (out / 'male').mkdir(exist_ok=True)
    for name, key in [('model.blend', 'blendSha256'), ('standin_body.py', 'controllerSha256')]:
        if sha(src / name) != header['source'][key]:
            raise ValueError('Unexpected male source: ' + name)
    shutil.copyfile(src / 'model.blend', dest / 'model.blend')
    controls = [header['presets'][key] for key in PRESETS]
    probe = read(original / 'male/probe.json')
    entries = {k: dict(label=probe['presets'][k]['label'], controls=header['presets'][k])
               for k in PRESETS}
    write(out / 'male/probe.json', dict(presets=entries))
    text = (src / 'standin_body.py').read_text(encoding='utf-8')
    text = text.replace("VERSION='standin-body-0.8.0'", f"VERSION='{RULES}'")
    if text.count(f"VERSION='{RULES}'") != 1:
        raise ValueError('Unexpected controller version')
    text += '\n' + (HERE / 'soft_tissue.py').read_text(encoding='utf-8').rstrip() + '\n\n'
    text += f'\ncompute = tissue_controller(compute, source, laplacian_smooth, fold_guard, {controls!r})\n'
    (dest / 'standin_body.py').write_bytes(text.encode('utf-8'))


def build(approved, original, out, blender):
    runtime = original / 'male.ssr'
    if sha(runtime) != PARENT:
        raise ValueError('Expected the approved nine-preset male runtime')
    header, arrays = read_ssr2(runtime)
    prepare(approved, original, out, header)
    subprocess.run([blender, '-b', '--factory-startup', '--disable-autoexec',
                    '--python-exit-code', '1', '-P', str(HERE / 'build_presets.py'), '--',
                    '--approved', str(out), '--out', str(out), '--gender', 'male'],
                   env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'}, check=True)
    package(original, out, header, arrays)


def compress(coefficients, fields, rank):
    """PCA without materialising all table rows as full 56k-vertex meshes."""
    q, r = np.linalg.qr(coefficients, mode='reduced')
    gram = r @ (fields @ fields.T) @ r.T
    values, vectors = np.linalg.eigh(gram)
    singular = np.sqrt(values[::-1][:rank])
    if not np.all(singular > 0):
        raise ValueError('Insufficient independent samples')
    left = vectors[:, ::-1][:, :rank]
    basis = ((left.T @ r) / singular[:, None]) @ fields
    scale = abs(basis).max(axis=1) / 32767
    return {'coef': ((q @ left)*singular).astype('<f4'),
            'basisScale': scale.astype('<f4'),
            'basis': np.rint(basis / scale[:, None]).astype('<i2')}


def refit(header, arrays, targets, controller, path):
    # The published models share all tables apart from a small per-card
    # residual. Keep their nonlinear interactions and add a single grid.
    k = header['basisCount']
    evaluate = make_evaluator(header, arrays, k)
    residuals = [(targets[key] - evaluate(key, header['presets'][key])).ravel()
                 for key in PRESETS]
    basis = arrays['basis'].reshape(k, -1) * arrays['basisScale'].astype(float)[:, None]
    fields = np.vstack([basis, *residuals])
    coef = np.pad(arrays['coef'].reshape(-1, k).astype(float), ((0, 0), (0, 2)))
    heights = header['controls']['height_cm']
    anchor = header['presets']['SOFT']['height_cm']
    grid = dict(a='physique', b='height_cm', ga=[0., 1., 1.7],
                gb=[heights['min'], heights['max']], offset=len(coef))
    weights = [tissue_weights(fat, cm / anchor) for fat in grid['ga'] for cm in grid['gb']]
    coef = np.vstack([coef, np.pad(weights, ((0, 0), (k, 0)))])
    # Keep the original rank to stay within the desktop's 32 MiB budget.
    arrays.update(compress(coef, fields, k))
    for table in ('models', 'presets'):
        header[table] = {name: header[table][name] for name in PRESETS}
    for model in header['models'].values():
        model['pairs'].append(grid)
    header.update(rules=RULES, coefCount=len(coef), guardFolds=True)
    header['source']['controllerSha256'] = sha(controller)
    blobs = [(spec['name'], spec['dtype'], arrays[spec['name']]) for spec in header['arrays']]
    write_ssr2(path, header, blobs)
    if path.stat().st_size > 32 * 1024**2:
        raise ValueError('Runtime too large')
    h, a = read_ssr2(path)
    evaluate = make_evaluator(h, a, k)
    for key, target in targets.items():
        error = np.linalg.norm(evaluate(key, h['presets'][key]) - target, axis=1)
        if not np.isfinite(error).all() or error.max() > .0005:
            raise ValueError((key, 'preset projection error in metres', error.max()))


def package(original, out, header, arrays):
    """Create a local two-card overlay. Preserve the released slider bounds."""
    release = out / 'male/release'
    assets = read(release / 'body-models.local.json')['assets']
    recipes = read(release / 'recipes.json')
    prior = read(original / 'package/bff/body-models.json')['assets']
    catalog = {v['shapeRuntime']['preset']: v for v in prior
               if v.get('shapeSource', {}).get('rules') == header['rules']}
    source = out / 'authoring/male'
    controller = source / 'standin_body.py'
    runtime = out / 'male.ssr'
    targets = {recipes[cid]['preset']: np.load(release / 'qa' / (cid + '-preview.npy'))
               for cid in recipes}
    refit(header, arrays, targets, controller, runtime)
    rt_sha = sha(runtime)
    checks = read(release / 'verification.json')
    for asset in assets:
        cid = asset['characterId']
        recipe = recipes[cid]
        name = recipe['preset']
        old = catalog[name]
        check = checks[name]
        if (check['neutral']['bones'] != 54 or check['neutral']['roundtrip_max_error_mm'] > .01
                or not all(v['finite'] for v in check['poses'].values())):
            raise ValueError('Invalid FBX or posed mesh: ' + name)
        if (recipe['defaults'] != header['presets'][name] or
                asset['shapeSource'] != dict(rules=RULES, **header['source'])):
            raise ValueError('Mismatched runtime: ' + name)
        for field in ('order', 'supportedPoseIds', 'shape', 'displayName'):
            asset[field] = old[field]
        recipe['controls'] = [{k: c[k] for k in ('key', 'min', 'max', 'step', 'default')}
                              for c in asset['shape']['controls']]
        asset['shapeRuntime'] = dict(path=str(runtime), sha256=rt_sha, bytes=runtime.stat().st_size,
                                     format=header['format'], rules=RULES, preset=name)
    entry = dict(controller=str(controller), blend=str(source / 'model.blend'),
                 controller_sha256=sha(controller), blend_sha256=sha(source / 'model.blend'))
    write(release / 'shape-bakes.json', dict(schema='shape-bake.v2', sources={RULES: entry},
                                             characters=recipes))
    write(release / 'body-models.json', dict(version=RULES, assets=assets,
                                             defaultCharacterId=assets[0]['characterId']))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('approved', type=Path)
    parser.add_argument('original', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--blender', default='blender')
    args = parser.parse_args()
    build(args.approved.resolve(), args.original.resolve(), args.out.resolve(), args.blender)
