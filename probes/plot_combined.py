import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument('--results', type=Path, default=root / 'results')
    parser.add_argument('--output', type=Path, default=root / 'results/comparison')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gemma = records(args.results / 'algorithmic_global_retrieval_gemma4_12b/heldout_rust.jsonl')
    newer = records(args.results / 'algorithmic_global_probes_granite_ministral/results.jsonl')
    families = [('Gemma 12B · 128D', [r for r in gemma if r['condition'] == 'code_only' and r['anchor'] == 'code_mean' and r['dimension'] == 128]), ('Gemma 12B · 256D', [r for r in gemma if r['condition'] == 'code_only' and r['anchor'] == 'code_mean' and r['dimension'] == 256])]
    families += [(name, [r for r in newer if r['model'] == key]) for name, key in [('Granite 8B · 256D', 'granite_4_1_8b'), ('Ministral 8B · 256D', 'ministral_3_8b')]]
    selected = []
    for name, rows in families:
        probe = max(rows, key=lambda r: r['global']['validation_no_rust']['mean_recall'])
        raw = max(rows, key=lambda r: r['raw_global']['validation_no_rust']['mean_recall'])
        selected.append({'name': name, 'probe_layer': probe['layer'], 'raw_layer': raw['layer'], 'probe': probe['global']['test_rust_full_gallery']['mean_recall'], 'matched_raw': probe['raw_global']['test_rust_full_gallery']['mean_recall'], 'best_raw': raw['raw_global']['test_rust_full_gallery']['mean_recall']})
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    figure, axis = plt.subplots(figsize=(11, 4.8), layout='constrained')
    positions = np.arange(4)
    for offset, key, color, label in [(-.24, 'matched_raw', '#b5bfcc', 'Raw at probe layer'), (0, 'probe', '#3973ae', 'Probe'), (.24, 'best_raw', '#667a91', 'Best raw layer')]:
        values = [row[key] for row in selected]
        bars = axis.bar(positions + offset, values, width=.23, color=color, label=label)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width()/2, value + .01, f'{value:.1%}', ha='center', fontsize=8)
    axis.set_xticks(positions, [row['name'].replace(' · ', '\n') for row in selected])
    axis.set(ylabel='Held-out Rust Recall@7', ylim=(0, .78), title='Validation-selected global retrieval; same 15 held-out tasks')
    axis.legend(frameon=False, ncol=3)
    axis.grid(axis='y', alpha=.2)
    axis.set_axisbelow(True)
    figure.savefig(args.output / 'selected.png', dpi=180)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(11, 5), layout='constrained')
    for name, rows, depth, color in [('Gemma 12B', families[1][1], 48, '#375a9e'), ('Granite 8B', [r for r in families[2][1] if r['setting_name'] == 'base'], 40, '#bd6b37'), ('Ministral 8B', [r for r in families[3][1] if r['setting_name'] == 'base'], 34, '#238579')]:
        rows = sorted(rows, key=lambda r: r['layer'])
        x = [r['layer']/depth for r in rows]
        axis.plot(x, [r['raw_global']['test_rust_full_gallery']['mean_recall'] for r in rows], '--', color=color, alpha=.65, label=name + ' raw')
        axis.plot(x, [r['global']['test_rust_full_gallery']['mean_recall'] for r in rows], color=color, lw=2.2, label=name + ' 256D probe')
        chosen = max(rows, key=lambda r: r['global']['validation_no_rust']['mean_recall'])
        axis.scatter(chosen['layer']/depth, chosen['global']['test_rust_full_gallery']['mean_recall'], facecolor='white', edgecolor=color, zorder=5)
    axis.set(xlabel='Normalized decoder depth (layer / final layer)', ylabel='Held-out Rust Recall@7', ylim=(0, .82), title='Code-only code-mean: raw cosine and learned 256D metric')
    axis.legend(frameon=False, ncol=3, fontsize=8)
    axis.grid(alpha=.2)
    figure.savefig(args.output / 'layers.png', dpi=180)
    plt.close(figure)
    (args.output / 'summary.json').write_text(json.dumps(selected, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
