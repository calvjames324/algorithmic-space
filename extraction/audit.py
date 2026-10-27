import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
image = modal.Image.debian_slim(python_version='3.12').pip_install('torch==2.6.0', 'safetensors==0.5.3').add_local_python_source('extraction').add_local_file(ROOT / 'experiments.json', '/workspace/experiments.json')
volume = modal.Volume.from_name('code-representations')
app = modal.App('algorithmic-space-activation-audit')


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


@app.function(image=image, cpu=2, memory=8192, timeout=3600, volumes={'/outputs': volume})
def remote_audit():
    import torch
    from safetensors import safe_open

    torch.set_num_threads(1)
    volume.reload()
    configuration = json.loads(Path('/workspace/experiments.json').read_text())
    output = {}
    for model, entry in configuration['models'].items():
        for run in entry['runs']:
            remote = run['remote'].replace('/models/', '/')
            directory = Path('/outputs') / remote
            manifest = json.loads((directory / 'manifest.json').read_text())
            count = 0
            for path in sorted(directory.glob('*.safetensors')):
                with safe_open(path, framework='pt', device='cpu') as stream:
                    values = stream.get_tensor('activations')
                shape = list(values.shape)
                if shape[1:] != [len(manifest['conditions']), len(manifest['anchors']), len(manifest['layers']), manifest['hidden_size']]:
                    raise ValueError(f'Unexpected tensor shape: {path}')
                if not torch.isfinite(values).all() or (values.abs().amax(dim=-1) == 0).any():
                    raise ValueError(f'Non-finite or zero vector in canonical Modal data: {path}')
                metadata_path = path.with_suffix('.jsonl.gz')
                with gzip.open(metadata_path, 'rt') as stream:
                    rows = [json.loads(line) for line in stream]
                base = [row for row in rows if row['condition'] == 'code_only']
                if len(base) != shape[0] or len(rows) != shape[0] * len(manifest['conditions']):
                    raise ValueError(f'Metadata count mismatch: {metadata_path}')
                for row in rows:
                    if not 0 <= row['row'] < shape[0] or any(not 0 <= index < row['token_count'] for index in row['anchor_indices'].values()):
                        raise ValueError(f'Invalid metadata indices: {metadata_path}')
                key = f"{run['dataset_key']}/models/{model}/{run['run_key']}/{path.name}"
                output[key] = {'remote': remote + '/' + path.name, 'sha256': digest(path), 'metadata_sha256': digest(metadata_path), 'bytes': path.stat().st_size, 'shape': shape}
                count += shape[0]
                del values
            if count != run['records']:
                raise ValueError(f'Missing canonical records: {directory}: {count}')
            print(json.dumps({'model': model, 'run': run['run_key'], 'records': count, 'finite_nonzero': True}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repair', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/migration/activation_integrity.json')
    args = parser.parse_args()
    with modal.enable_output():
        with app.run():
            canonical = remote_audit.remote()
    repaired = []
    failures = []
    for relative, specification in canonical.items():
        path = ROOT / 'activations' / relative
        for target, remote, expected in [(path, specification['remote'], specification['sha256']), (path.with_suffix('.jsonl.gz'), specification['remote'].replace('.safetensors', '.jsonl.gz'), specification['metadata_sha256'])]:
            if target.exists() and digest(target) == expected:
                continue
            if args.repair:
                target.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, '-m', 'modal', 'volume', 'get', 'code-representations', remote, str(target), '--force'], check=True)
                if digest(target) != expected:
                    raise ValueError(f'Download checksum mismatch: {target}')
                repaired.append(str(target.relative_to(ROOT)))
            else:
                failures.append(str(target.relative_to(ROOT)))
    result = {'status': 'passed' if not failures else 'failed', 'canonical_volume': 'code-representations', 'tensor_shards': len(canonical), 'tensor_bytes': sum(value['bytes'] for value in canonical.values()), 'all_canonical_vectors_finite_nonzero': True, 'repaired': repaired, 'failures': failures, 'files': canonical}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'files'}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
