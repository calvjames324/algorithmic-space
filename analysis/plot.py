import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metric', choices=('structure', 'raw', 'cpca', 'all'), default='all')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.metric in ('structure', 'all'):
        subprocess.run([sys.executable, '-m', 'analysis.plot_structure'], check=True, cwd=root)
    if args.metric in ('raw', 'all'):
        directory = root / 'results/raw_algorithm_all_languages_100'
        command = [sys.executable, '-m', 'analysis.plot_raw', '--output', str(directory)]
        for name, model in [('gemma', 'gemma_4_12b'), ('granite', 'granite_4_1_8b'), ('ministral', 'ministral_3_8b')]:
            command.extend(['--' + name, str(directory / (model + '.json'))])
        subprocess.run(command, check=True, cwd=root)
    if args.metric in ('cpca', 'all'):
        subprocess.run([sys.executable, '-m', 'analysis.plot_cpca', '--results', str(root / 'results/task_cpca')], check=True, cwd=root)


if __name__ == '__main__':
    main()
