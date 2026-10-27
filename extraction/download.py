import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    configuration = json.loads((root / 'experiments.json').read_text())
    destination = args.output or root / 'activations'
    for model, entry in configuration['models'].items():
        if args.models and model not in args.models:
            continue
        for run in entry['runs']:
            target = destination / run['dataset_key'] / 'models' / model / run['run_key']
            if args.list:
                print(json.dumps({'model': model, 'remote': run['remote'], 'local': str(target)}))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, '-m', 'modal', 'volume', 'get', 'code-representations', run['remote'].replace('/models/', '/'), str(target), '--force'], check=True)


if __name__ == '__main__':
    main()
