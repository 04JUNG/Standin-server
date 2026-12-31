"""Compare the shipping TypeScript evaluator with actual Blender sample positions."""

import argparse
import subprocess
from pathlib import Path

import numpy as np

from build import read, sha, write


def compare(root, client):
    subprocess.run(['node', str(Path(__file__).with_suffix('.cjs')), str(client), str(root)],
                   check=True)
    work = root / 'work'
    report = read(work / 'client.json')
    for sex, section in report.items():
        plan = read(work / f'{sex}.json')
        names = section.pop('order')
        errors = {}
        with np.load(work / f'{sex}-checks.npz') as targets:
            if set(targets.files) != set(names):
                raise ValueError('Different Blender and desktop cases')
            meshes = np.fromfile(work / f'{sex}.bin', dtype='<f4')
            meshes = meshes.reshape(len(names), *targets['base'].shape)
            for name, predicted in zip(names, meshes):
                error = float(np.linalg.norm(predicted - targets[name], axis=1).max() * 1000)
                errors[name] = round(error, 6)
                # Mixed tests move every control to one end simultaneously.
                limit = 1.
                if name.startswith('mixed-'):
                    limit = 20.
                elif name.startswith('bust-'):
                    limit = 5.
                if not np.isfinite(error) or error > limit:
                    raise ValueError(f'{sex} {name}: {error} mm exceeds {limit} mm')
        section['rules'] = plan['rules']
        section['max_error_mm'] = errors
        section['fbx'] = []
        for manifest in sorted((work / 'fbx').glob('*/manifest.json')):
            data = read(manifest)
            if data['shape']['rules'] != plan['rules']:
                continue
            if sha(manifest.with_name('model.fbx')) != data['fbx_sha256']:
                raise ValueError(f'Invalid export: {manifest}')
            section['fbx'].append(dict(manifest=str(manifest.relative_to(root)),
                                       **{k: v for k, v in data.items() if k.startswith('roundtrip_')}))
        print(sex, 'worst preview error (mm)', max(errors.values()), 'FBX', len(section['fbx']))
    write(root / 'verification.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('client', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    compare(args.output.resolve(), args.client.resolve())
