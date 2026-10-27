import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metric', choices=('structure', 'cosine', 'cka', 'rsa', 'raw', 'cpca'), required=True)
    parser.add_argument('--backend', choices=('local', 'modal'), default='modal')
    parser.add_argument('--models', nargs='+', default=['gemma_4_12b', 'granite_4_1_8b', 'ministral_3_8b'])
    parser.add_argument('--condition', choices=('code_only', 'code_call'), default='code_only')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    metric = 'structure' if args.metric in ('cosine', 'cka', 'rsa') else args.metric
    if args.backend == 'modal':
        path = root / 'analysis' / ('modal.py' if metric == 'cpca' else metric + '.py')
        command = [sys.executable, '-m', 'modal', 'run', str(path), '--models', ','.join(args.models)]
        if metric == 'structure':
            command.extend(['--condition-name', args.condition])
        subprocess.run(command, cwd=root, check=True)
    elif metric == 'cpca':
        subprocess.run([sys.executable, '-m', 'analysis.cpca', '--root', str(root), '--activations', str(root / 'activations'), '--output', str(root / 'results/task_cpca'), '--models', *args.models], check=True, cwd=root)
    else:
        from analysis import raw, structure
        for model in args.models:
            options = {'activation_root': str(root / 'activations'), 'output_root': str(root / 'results')}
            if metric == 'structure':
                structure.analyze.local(model, condition_name=args.condition, **options)
            else:
                raw.analyze.local(model, **options)


if __name__ == '__main__':
    main()
