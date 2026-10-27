import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=('null', 'bootstrap'))
    args, remaining = parser.parse_known_args()
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-m', 'analysis.' + args.method, '--root', str(root), '--results', str(root / 'results/task_cpca'), *remaining], check=True, cwd=root)


if __name__ == '__main__':
    main()
