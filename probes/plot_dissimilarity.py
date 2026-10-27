import argparse
import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


NAMES = {'gemma_4_12b': 'Gemma 4 12B', 'granite_4_1_8b': 'Granite 4.1 8B', 'ministral_3_8b': 'Ministral 3 8B'}
COLORS = {'gemma_4_12b': '#5265ad', 'granite_4_1_8b': '#168f88', 'ministral_3_8b': '#c77829'}
GROUPS = [('hard_distance', 'Same-task, different-algorithm negatives', '#c77829'), ('soft_distance', 'Other-task negatives', '#168f88'), ('positive_distance', 'Same-algorithm positives', '#5265ad')]


def summaries(data):
    draws = np.random.default_rng(1729).integers(0, 15, size=(1000, 15))
    output = []
    for model, source in data.items():
        for family in source['families']:
            selected = next(row for row in family['results'] if row['layer'] == family['selected_layer'])
            result = {'model': model, 'dimension': family['dimension'], 'layer': selected['layer'], 'setting': family['setting'], 'metrics': {}}
            for metric in [group[0] for group in GROUPS] + ['hard_mean_margin', 'soft_mean_margin']:
                raw, probe = [selected[k]['metrics'][metric] for k in ('raw', 'probe')]
                delta = np.array(probe['task_values']) - np.array(raw['task_values'])
                low, high = np.quantile(delta[draws].mean(axis=1), (.025, .975))
                result['metrics'][metric] = {'raw': raw['mean'], 'probe': probe['mean'], 'change': float(delta.mean()), 'change_low': float(low), 'change_high': float(high)}
            output.append(result)
    return output


def curves(data, destination):
    families = [(model, family) for model, source in data.items() for family in source['families']]
    fig, axes = plt.subplots(3, len(families), figsize=(18, 10.6), constrained_layout=True)
    for column, (model, family) in enumerate(families):
        layers = [row['layer'] for row in family['results']]
        for row, (metric, label, color) in enumerate(GROUPS):
            ax = axes[row, column]
            for name, linecolor, linestyle in [('raw', '#77808e', '--'), ('probe', COLORS[model], '-')]:
                records = [entry[name]['metrics'][metric] for entry in family['results']]
                ax.plot(layers, [v['mean'] for v in records], color=linecolor, ls=linestyle, lw=2, label=name.capitalize())
                ax.fill_between(layers, [v['low'] for v in records], [v['high'] for v in records], color=linecolor, alpha=.10)
                selected = next(entry[name]['metrics'][metric] for entry in family['results'] if entry['layer'] == family['selected_layer'])
                ax.scatter(family['selected_layer'], selected['mean'], color=linecolor, s=22, zorder=5)
            ax.axvline(family['selected_layer'], color='#a6adbb', ls=':', lw=1)
            ax.set_ylim(0, 2)
            ax.set_xlabel('Decoder layer')
            ax.set_title(f'{NAMES[model]} · {family["dimension"]}D\n{label}', fontsize=10, pad=8)
            if column == 0:
                ax.set_ylabel('Average cosine dissimilarity (1 − cosine)')
            if row == 0:
                ax.legend(loc='upper right', frameon=False)
    fig.suptitle('Average cosine dissimilarity: raw activations vs frozen probes\nHeld-out test tasks · code-only / code-mean · shaded task-bootstrap intervals', fontsize=16)
    for extension in ('png', 'svg'):
        fig.savefig(destination / f'average_dissimilarity.{extension}', dpi=180, facecolor='white')
    plt.close(fig)


def groups(data, destination):
    families = [(model, family) for model, source in data.items() for family in source['families']]
    fig, axes = plt.subplots(2, len(families), figsize=(18, 6.8), constrained_layout=True)
    for column, (model, family) in enumerate(families):
        layers = [row['layer'] for row in family['results']]
        for row, name in enumerate(('raw', 'probe')):
            ax = axes[row, column]
            for metric, label, color in GROUPS:
                records = [entry[name]['metrics'][metric] for entry in family['results']]
                short = {'hard_distance': 'Hard negatives', 'soft_distance': 'Other-task negatives', 'positive_distance': 'Positives'}[metric]
                ax.plot(layers, [v['mean'] for v in records], color=color, lw=2, label=short)
                ax.fill_between(layers, [v['low'] for v in records], [v['high'] for v in records], color=color, alpha=.09)
            ax.axvline(family['selected_layer'], color='#a6adbb', ls=':', lw=1)
            ax.set_ylim(bottom=0)
            ax.set_title(f'{NAMES[model]} · {family["dimension"]}D · {name.capitalize()}', fontsize=11)
            ax.set_xlabel('Decoder layer')
            if column == 0:
                ax.set_ylabel('Average cosine dissimilarity')
            if row == 1 and column == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Average distances within each representation\nSeparate y-axis scales reveal the small raw-vector differences', fontsize=15)
    for extension in ('png', 'svg'):
        fig.savefig(destination / f'average_groups.{extension}', dpi=180, facecolor='white')
    plt.close(fig)


def gaps(data, destination):
    families = [(model, family) for model, source in data.items() for family in source['families']]
    fig, axes = plt.subplots(2, len(families), figsize=(18, 6.8), constrained_layout=True)
    for column, (model, family) in enumerate(families):
        layers = [row['layer'] for row in family['results']]
        for row, metric in enumerate(('hard_mean_margin', 'soft_mean_margin')):
            ax = axes[row, column]
            for name, color, style in [('raw', '#77808e', '--'), ('probe', COLORS[model], '-')]:
                records = [entry[name]['metrics'][metric] for entry in family['results']]
                ax.plot(layers, [v['mean'] for v in records], color=color, ls=style, lw=2, label=name.capitalize())
                ax.fill_between(layers, [v['low'] for v in records], [v['high'] for v in records], color=color, alpha=.10)
            ax.axhline(0, color='#b5bac4', ls=':', lw=1)
            ax.axvline(family['selected_layer'], color='#a6adbb', ls=':', lw=1)
            label = 'Hard negative' if row == 0 else 'Other-task negative'
            ax.set_title(f'{NAMES[model]} · {family["dimension"]}D\n{label} average distance gap', fontsize=10)
            ax.set_xlabel('Decoder layer')
            if column == 0:
                ax.set_ylabel('Average negative distance − positive distance')
            if row == 0:
                ax.legend(frameon=False)
    fig.suptitle('Average negative–positive distance gaps\nThese are differences of mean cosine dissimilarities, not ranking scores', fontsize=15)
    for extension in ('png', 'svg'):
        fig.savefig(destination / f'distance_gaps.{extension}', dpi=180, facecolor='white')
    plt.close(fig)


def report(data, selected, destination):
    def picture(name):
        encoded = base64.b64encode((destination / f'{name}.png').read_bytes()).decode()
        return f'<img src="data:image/png;base64,{encoded}" alt="{name.replace("_", " ")}">'

    def comparison(metric):
        return f'{metric["raw"]:.4f} → <b>{metric["probe"]:.4f}</b>'

    rows = []
    for entry in selected:
        metric = entry['metrics']
        label = f'{NAMES[entry["model"]]} · {entry["dimension"]}D'
        cells = ''.join(f'<td>{comparison(metric[key])}</td>' for key in ['hard_distance', 'soft_distance', 'positive_distance'])
        rows.append(f'<tr><th>{label}</th><td>{entry["layer"]}</td>{cells}</tr>')
    content = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Average cosine dissimilarity — raw vs probe</title><style>
    :root{color-scheme:light}body{font:16px/1.65 system-ui,sans-serif;background:#f5f7fb;color:#243047;margin:0}main{max-width:1500px;margin:auto;padding:46px 32px 80px}h1{font-size:clamp(28px,4vw,44px);line-height:1.15;letter-spacing:-1px}h2{font-size:25px;margin-top:30px}.lead{max-width:1050px;font-size:19px}.note{background:#e9eef9;border-left:4px solid #5265ad;padding:18px 24px;border-radius:8px}section{background:white;padding:24px 30px;margin:24px 0;border-radius:12px;border:1px solid #e2e7f0}img{width:100%;height:auto;display:block;margin:24px 0}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:12px 10px;border-bottom:1px solid #e5e9f2;white-space:nowrap}thead{background:#f2f5fa}.scroll{overflow-x:auto}code{background:#eef1f7;padding:2px 5px;border-radius:4px}li{margin:7px 0}.muted{color:#647084;font-size:14px}a{color:#405ca7}b{font-weight:650}
    </style></head><body><main><p class="muted">Held-out test tasks · frozen linear heads · code-only / code-mean</p><h1>Average cosine dissimilarity<br>Raw activations versus probes</h1><p class="lead">How far, on average, is a held-out program from programs using another algorithm or solving another task? This report shows <b>mean cosine distance</b>, not ranking accuracy, AUC, or retrieval scores.</p>
    <div class="note"><b>Distance = 1 − cosine similarity.</b> Zero means the same direction; one means orthogonal; two means opposite. These values are distances, not percentages. Larger negative distances mean greater average dissimilarity.</div>
    <section><h2>What is averaged</h2><p>We use <b>60 Rust query programs from 15 unseen test tasks</b>. Every query is compared with Python, JavaScript and C++ candidates from those same 15 test tasks. Rust was excluded from fitting and validation; neither queries nor candidate tasks here were used for probe fitting.</p><ul><li><b>Hard-negative average:</b> the mean distance to the six programs using the other algorithm for the same task.</li><li><b>Other-task-negative average:</b> the mean distance to 168 programs from the other 14 test tasks.</li><li><b>Positive average, as a control:</b> the mean distance to the six programs using the same algorithm for the same task.</li></ul><p>For each group, calculate the average distance for each query, average its task’s four query values, then average across 15 tasks. Since every group has the same number of candidates per query and every task has four queries, this also equals the ordinary mean over all pairs in that group: 360 positive pairs, 360 hard-negative pairs and 10,080 other-task pairs.</p><p>Raw vectors are L2-normalized residual-stream code-token means. Probe vectors are the saved linear projection of those vectors, followed by L2 normalization. No retraining or new extraction was performed. Curves cover Gemma layers 15–48, Granite 5–40 and Ministral 5–34. Marked layers and the retained hyperparameter family come from the original validation selection, not a new choice based on these test distances.</p><p>Shading is a 95% pointwise interval from 1,000 bootstrap resamples of <b>15 tasks</b>, not independent resamples of individual pairs. Widths are reported separately.</p></section>
    <section><h2>Average dissimilarity across layers</h2>CURVES<p>Each panel directly compares raw and projected average distances for one group. Gray dashed lines are raw activations; colored solid lines are probe outputs. All panels use the same 0–2 distance scale. Vertical dotted lines mark the original validation-selected layers.</p></section>
    <section><h2>Selected-layer averages</h2><p>Each entry is <b>raw → probe</b>; no percentages or ranking measures are shown.</p><div class="scroll"><table><thead><tr><th>Model / head</th><th>Layer</th><th>Hard-negative distance</th><th>Other-task-negative distance</th><th>Positive distance</th></tr></thead><tbody>TABLE</tbody></table></div><p>Hard negatives have average distances around 0.62–0.66 after projection; other-task negatives are around 0.98–1.01. Positives are closer, around 0.28–0.30.</p></section>
    <section><h2>Compare the three averages within each space</h2>GROUPS<p>Blue: positives. Orange: same-task, other-algorithm negatives. Teal: other-task negatives. Raw and probe panels use separate y-axis scales so the small raw-vector differences remain visible. Do not compare line heights across panels without reading their scales.</p></section>
    <section><h2>Average distance gaps</h2>GAPS<p>Gap = average negative distance − average positive distance. Positive values mean negatives are farther away on average. This is a difference of two averages, not a count of correctly ordered pairs.</p></section>
    <section><h2>Interpretation and limits</h2><p>The projected representations have substantially larger average negative distances. Their positive distances also increase, but less. This is consistent with a geometry where same-algorithm programs are relatively closer than hard or other-task negatives.</p><p><b>Absolute distances are not a standalone quality score.</b> The projection changes the whole geometry and can remove a shared direction that makes all raw vectors highly similar. An increase in distance does not, by itself, demonstrate algorithmic understanding. Group averages can also hide individual failures. Only 15 test tasks are included, and syntax, length and library-use correlations remain possible.</p><p>Existing activation integrity checks and checkpoint/regression checks were retained. Canonical Modal vectors were finite and nonzero at every evaluated layer. All 134 saved heads were checked; this report only changes the presentation to average dissimilarity.</p><p><a href="metrics.json">Complete layer-wise metrics and task-level values</a> · <a href="summary.json">Selected-layer average distances</a> · <a href="../../probes/dissimilarity.py">Modal evaluation code</a> · <a href="../../probes/plot_dissimilarity.py">Plot/report code</a></p><p><code>uv run python -m probes.plot_dissimilarity</code></p><p class="muted">The underlying metrics retain earlier auxiliary statistics for reproducibility, but this report contains no ranking plots. The blog is unchanged.</p></section></main></body></html>'''
    for key, value in {'CURVES': picture('average_dissimilarity'), 'GROUPS': picture('average_groups'), 'GAPS': picture('distance_gaps'), 'TABLE': ''.join(rows)}.items():
        content = content.replace(key, value)
    (destination / 'report.html').write_text(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parents[1] / 'results/probe_dissimilarity/metrics.json')
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    destination = args.input.parent
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#a0a9b8', 'axes.labelcolor': '#37445a', 'xtick.color': '#526075', 'ytick.color': '#526075', 'axes.grid': True, 'grid.color': '#e6eaf2', 'grid.alpha': .8})
    selected = summaries(data)
    (destination / 'summary.json').write_text(json.dumps(selected, indent=2) + '\n')
    curves(data, destination)
    groups(data, destination)
    gaps(data, destination)
    report(data, selected, destination)
    print(destination / 'report.html')


if __name__ == '__main__':
    main()
