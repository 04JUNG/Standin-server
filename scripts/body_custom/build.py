"""Build a matched local converter and live-preview update from the anatomy release."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
# These controllers and their per-vertex fields use a specific rest space.
PARENTS = {
    'female': ('standin-female-body-0.4.0', 'female-base-v0-4-0',
               '689a672a283ba2ef4ed2d13beec480f291948efe7107725f42d628ec798361ac'),
    'male': ('standin-body-0.8.0', 'male-base-v0-8-0',
             '970faf07f0ed76a885e5daf82d6f4836682e90dc4cfbeda4dd92fe5b712d0ccd'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def prepare(src, work, sex):
    parent, _, digest = PARENTS[sex]
    asset = src / f'{sex}.ssr'
    if sha(asset) != digest:
        raise ValueError(f'Unexpected {sex} runtime')
    with asset.open('rb') as f:
        magic, length = struct.unpack('<4sI', f.read(8))
        h = json.loads(f.read(length))
    if magic != b'SSR2' or h['rules'] != parent or list(h['presets']) != ['BASE']:
        raise ValueError('Expected the single-preset anatomy runtime')
    original = src / 'authoring' / sex
    blend = original / 'model.blend'
    script = original / 'standin_body.py'
    if (sha(blend) != h['source']['blendSha256'] or
            sha(script) != h['source']['controllerSha256']):
        raise ValueError(f'{sex} controller or mesh does not match the runtime')

    additions = (HERE / 'adjustments.py').read_text(encoding='utf-8')
    if sex == 'female':
        additions += '\n' + (HERE / 'surface.py').read_text(encoding='utf-8')
        additions += '\nfold_guard = local_guard(fold_guard)\n'
    rules = parent + '.custom1.' + hashlib.sha256(additions.encode()).hexdigest()[:10]
    directory = work / 'sources'
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (rules + '.py')
    text = script.read_text(encoding='utf-8').replace(f"VERSION='{parent}'", f"VERSION='{rules}'")
    if text.count(f"VERSION='{rules}'") != 1:
        raise ValueError('Unexpected VERSION declaration')
    text += '\n\n' + additions
    text += '''
_parent_mappings = mappings
def mappings(c):
    return regional_weights(c, _parent_mappings, REGIONS)

if ANATOMY_SEX == 'female':
    compute = adjusted_compute(compute, source, objects, warp, fold_guard)
'''
    target.write_bytes(text.encode('utf-8'))
    plan = dict(blend=str(blend), controller=str(target), rules=rules, base=h['presets']['BASE'],
                controls=h['controls'], blend_sha256=sha(blend), controller_sha256=sha(target))
    write(work / f'{sex}.json', plan)
    return plan


def package(src, out):
    """Emit a local two-body catalog. No changes to any installed registry."""
    import numpy as np
    from runtime import refit

    work = out / 'work'
    original = src / 'staging-package'
    catalog = read(original / 'bff/body-models.json')
    registry = read(original / 'converter/shape-bakes.json')
    characters = read(original / 'converter/characters.json')
    ids = {row[1] for row in PARENTS.values()}
    catalog['assets'] = [a for a in catalog['assets'] if a['characterId'] in ids]
    catalog['version'] += '-custom1'
    if {a['characterId'] for a in catalog['assets']} != ids or catalog['defaultCharacterId'] not in ids:
        raise ValueError('Expected the two editable anatomy bases')
    registry['characters'] = {k: registry['characters'][k] for k in ids}
    registry['sources'] = {}
    characters['characters'] = {k: characters['characters'][k] for k in ids}
    bff, converter = out / 'bff', out / 'converter'
    for folder in (bff / 'png', bff / 'runtime', converter / 'fbx', converter / 'sources'):
        folder.mkdir(parents=True, exist_ok=True)
    for asset in catalog['assets']:
        sex, cid = asset['gender'], asset['characterId']
        parent, expected_id, digest = PARENTS[sex]
        plan = read(work / f'{sex}.json')
        recipe = registry['characters'][cid]
        runtime = asset['shapeRuntime']
        if (cid != expected_id or recipe['rules'] != parent or runtime['sha256'] != digest
                or sha(src / f'{sex}.ssr') != digest or recipe['defaults'] != plan['base']):
            raise ValueError(f'Inconsistent release metadata for {cid}')

        # Neither the neutral FBX nor its preview changes. Keep the original
        # character ID, grid, order and defaults so saved controls still resolve.
        preview = asset['neutralPreview']
        png = bff / 'png' / f'{cid}.png'
        fbx = converter / 'fbx' / f'{cid}.fbx'
        shutil.copyfile(original / 'converter/fbx' / fbx.name, fbx)
        shutil.copyfile(original / 'bff/png' / png.name, png)
        if (sha(png) != preview['sha256'] or not (sha(fbx) == asset['assetSha256']
                == recipe['asset_sha256'] == characters['characters'][cid]['sha256']
                == preview['characterSha256'])):
            raise ValueError(f'Neutral asset mismatch for {cid}')
        preview['path'] = str(png)
        rules = plan['rules']
        entry = {}
        for key in ('blend', 'controller'):
            path = converter / 'sources' / (rules + Path(plan[key]).suffix)
            shutil.copyfile(plan[key], path)
            checksum = sha(path)
            if checksum != plan[key + '_sha256']:
                raise ValueError(f'Changed {key} for {cid}')
            entry[key] = str(path)
            entry[key + '_sha256'] = checksum
        registry['sources'][rules] = entry
        recipe['rules'] = rules
        asset['shapeSource'].update(rules=rules, controllerSha256=entry['controller_sha256'])
        for control in asset['shape']['controls']:
            if control.get('label') == '가슴 근육 근육 보정':
                control['label'] = '가슴 근육 보정'
        recipe['controls'] = [{k: c[k] for k in ('key', 'min', 'max', 'step', 'default')}
                              for c in asset['shape']['controls']]
        path = bff / 'runtime' / f'{sex}.ssr'
        with np.load(work / f'{sex}.npz') as samples:
            refit(src / path.name, path, plan, dict(samples))
        runtime.update(path=str(path), sha256=sha(path), bytes=path.stat().st_size, rules=rules)
    write(bff / 'body-models.json', catalog)
    write(converter / 'shape-bakes.json', registry)
    write(converter / 'characters.json', characters)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('source', type=Path)
    args.add_argument('out', type=Path)
    args.add_argument('--blender', default='blender')
    args.add_argument('--export', action='store_true')
    opts = args.parse_args()
    src, out = opts.source.resolve(), opts.out.resolve()
    work = out / 'work'
    for sex in PARENTS:
        prepare(src, work, sex)
        subprocess.run([opts.blender, '-b', '--factory-startup', '--disable-autoexec',
                        '--python-exit-code', '1', '-P', str(HERE / 'sample.py'), '--',
                        str(work), sex, *(['--export'] if opts.export else [])],
                       env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'}, check=True)
    package(src, out)


if __name__ == '__main__':
    main()
