import argparse
import base64
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from markdown_it import MarkdownIt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "raw_algorithm_all_languages_100"
MODELS = (("gemma_4_12b", "Gemma 4 12B", "#008F88"), ("granite_4_1_8b", "Granite 4.1 8B", "#5B63D9"), ("ministral_3_8b", "Ministral 3 8B", "#D58462"))
LANGUAGES = (("python", "Python"), ("javascript", "JavaScript"), ("cpp", "C++"), ("rust", "Rust"))
LANGUAGE_COLORS = {"python": "#008F88", "javascript": "#5B63D9", "cpp": "#D58462", "rust": "#8060A6"}
BACKGROUND = "#F7F9FC"
INK = "#1A2C42"
GRID = "#DFE6ED"


def load(paths):
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    for name, records in data.items():
        if records["model"] != name or records["tasks"] != 100 or records["programs"] != 1600:
            raise ValueError(f"Incomplete model results: {name}")
        layers = {row["layer"] for row in records["results"]}
        if len(records["results"]) != 2 * len(layers) or any(row["queries"] != 1600 for row in records["results"]):
            raise ValueError(f"Incomplete layer or query coverage: {name}")
        for row in records["results"]:
            if set(row["pair_accuracy"]) != {f"{a}->{b}" for a, _ in LANGUAGES for b, _ in LANGUAGES if a != b}:
                raise ValueError(f"Incomplete cross-language matrix: {name}")
            if len(row["task_accuracy"]) != 100:
                raise ValueError(f"Incomplete task coverage: {name}")
    previous = json.loads((ROOT / "results" / "algorithmic_infonce_gemma4_12b" / "raw_baseline.json").read_text())
    for condition in ("code_only", "code_call"):
        current = next(row for row in data["gemma_4_12b"]["results"] if row["layer"] == 29 and row["condition"] == condition)
        earlier = next(row for row in previous["results"] if row["layer"] == 29 and row["condition"] == condition and row["anchor"] == "code_mean")
        if abs(current["heldout_rust_accuracy"] - earlier["test"]["hard_negative_accuracy"]) > 1e-6:
            raise ValueError("Original 15-task Rust baseline was not reproduced")
    return data


def style(axis, last_layer):
    axis.set_facecolor("white")
    axis.grid(axis="y", color=GRID, linewidth=0.85)
    axis.set_axisbelow(True)
    for edge in ("top", "right"):
        axis.spines[edge].set_visible(False)
    for edge in ("left", "bottom"):
        axis.spines[edge].set_color("#D3DBE4")
    axis.tick_params(colors="#53677C", labelsize=9, length=0)
    axis.set_xlim(4.5, last_layer + 0.5)
    axis.set_xticks(sorted(set([value for value in (5, 10, 15, 20, 25, 29, 35, 40, 45) if value <= last_layer] + [last_layer])))
    axis.axvline(29, color="#B6C1CF", linestyle=(0, (4, 4)), linewidth=1)


def save(figure, path):
    figure.savefig(path, format="svg", facecolor=figure.get_facecolor())
    figure.savefig(path.with_suffix(".png"), dpi=160, facecolor=figure.get_facecolor())
    plt.close(figure)


def bands(rows, rng):
    task_values = np.array([[row["task_accuracy"][task] for task in sorted(row["task_accuracy"])] for row in rows])
    draws = rng.integers(0, 100, size=(2500, 100))
    samples = task_values[:, draws].mean(axis=-1)
    return np.quantile(samples, [0.025, 0.975], axis=1)


def accuracy(data, output):
    figure, axes = plt.subplots(len(MODELS), 1, figsize=(11.8, 9.4), sharey=True)
    rng = np.random.default_rng(1729)
    for axis, (name, title, color) in zip(axes, MODELS):
        style(axis, max(row["layer"] for row in data[name]["results"]))
        axis.set_title(title, color=INK, fontsize=13, fontweight="bold", pad=13)
        for condition, label, style_name, alpha in (("code_only", "Code only", "--", 0.85), ("code_call", "Code + call", "-", 1.0)):
            rows = sorted((row for row in data[name]["results"] if row["condition"] == condition), key=lambda row: row["layer"])
            layers = [row["layer"] for row in rows]
            scores = [row["accuracy"] for row in rows]
            if condition == "code_call":
                low, high = bands(rows, rng)
                axis.fill_between(layers, low, high, color=color, alpha=0.12, linewidth=0)
            axis.plot(layers, scores, linestyle=style_name, color=color, alpha=alpha, linewidth=2.8 if condition == "code_call" else 1.8, label=label)
            selected = next(row for row in rows if row["layer"] == 29)
            axis.scatter(29, selected["accuracy"], s=75 if condition == "code_call" else 36, color=color, edgecolor="white", linewidth=1.2, zorder=4)
        axis.set_ylim(0.49, 1.01)
        axis.set_yticks(np.arange(0.5, 1.01, 0.1))
        axis.yaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
        axis.axhline(0.5, color="#B6C1CF", linestyle=(0, (3, 4)), linewidth=1)
        axis.set_xlabel("Decoder layer", color=INK, fontsize=10)
        axis.legend(loc="lower center", frameon=False, ncol=2, fontsize=9)
    axes[0].set_ylabel("Same-algorithm ranking accuracy", color=INK, fontsize=10)
    figure.patch.set_facecolor(BACKGROUND)
    figure.subplots_adjust(left=0.08, right=0.985, bottom=0.07, top=0.96, hspace=0.42)
    save(figure, output)


def by_language(data, output):
    figure, axes = plt.subplots(len(MODELS), 1, figsize=(11.8, 9.4), sharey=True)
    for axis, (name, title, _) in zip(axes, MODELS):
        style(axis, max(row["layer"] for row in data[name]["results"]))
        axis.set_title(title, color=INK, fontsize=13, fontweight="bold", pad=13)
        rows = sorted((row for row in data[name]["results"] if row["condition"] == "code_call"), key=lambda row: row["layer"])
        for language, label in LANGUAGES:
            axis.plot([row["layer"] for row in rows], [row["query_language_accuracy"][language] for row in rows], color=LANGUAGE_COLORS[language], linewidth=2.15, label=label)
        axis.set_ylim(0.49, 1.01)
        axis.set_yticks(np.arange(0.5, 1.01, 0.1))
        axis.yaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
        axis.axhline(0.5, color="#B6C1CF", linestyle=(0, (3, 4)), linewidth=1)
        axis.set_xlabel("Decoder layer", color=INK, fontsize=10)
    axes[0].set_ylabel("Ranking accuracy by query language", color=INK, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=4, frameon=False)
    figure.patch.set_facecolor(BACKGROUND)
    figure.subplots_adjust(left=0.08, right=0.985, bottom=0.1, top=0.96, hspace=0.42)
    save(figure, output)


def matrix(data, output):
    figure, axes = plt.subplots(1, len(MODELS), figsize=(16.8, 4.7))
    for axis, left in zip(axes, (0.065, 0.365, 0.665)):
        axis.set_position([left, 0.17, 0.24, 0.68])
    image = None
    for axis, (name, title, _) in zip(axes, MODELS):
        row = next(item for item in data[name]["results"] if item["layer"] == 29 and item["condition"] == "code_call")
        values = np.array([[np.nan if query == support else row["pair_accuracy"][f"{query}->{support}"] for support, _ in LANGUAGES] for query, _ in LANGUAGES])
        palette = plt.cm.YlGnBu.copy()
        palette.set_bad("#F0F3F7")
        image = axis.imshow(values, vmin=0.5, vmax=1, cmap=palette)
        axis.set_xticks(range(4), [label for _, label in LANGUAGES], fontsize=9)
        axis.set_yticks(range(4), [label for _, label in LANGUAGES], fontsize=9)
        axis.set_xlabel("Support language", color=INK, fontsize=10)
        axis.set_title(title, color=INK, fontsize=13, fontweight="bold", pad=12)
        axis.tick_params(length=0)
        for edge in axis.spines.values():
            edge.set_visible(False)
        for i in range(4):
            for j in range(4):
                if i != j:
                    axis.text(j, i, f"{values[i, j]:.0%}", ha="center", va="center", color="white" if values[i, j] >= 0.84 else INK, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Query language", color=INK, fontsize=10)
    bar_axis = figure.add_axes([0.93, 0.21, 0.015, 0.59])
    bar = figure.colorbar(image, cax=bar_axis)
    bar.ax.yaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
    bar.ax.tick_params(colors="#53677C", labelsize=9, length=0)
    figure.patch.set_facecolor(BACKGROUND)
    save(figure, output)


def report(data, output):
    line = []
    max_differences = {}
    for name, title, _ in MODELS:
        max_differences[name] = max(abs(next(other["accuracy"] for other in data[name]["results"] if other["layer"] == row["layer"] and other["condition"] == "code_only") - row["accuracy"]) for row in data[name]["results"] if row["condition"] == "code_call")
        for condition, condition_label in (("code_only", "Code only"), ("code_call", "Code + call")):
            selected = next(row for row in data[name]["results"] if row["layer"] == 29 and row["condition"] == condition)
            peak = max((row for row in data[name]["results"] if row["condition"] == condition), key=lambda row: row["accuracy"])
            line.append(f"| {title} | {condition_label} | {selected['accuracy']:.2%} ({round(selected['accuracy'] * 1600)}/1600) | {peak['layer']} · {peak['accuracy']:.2%} |")
    markdown = f"""# Raw algorithm signal across four languages

**100 tasks · 1,600 programs per model · Gemma 4 12B, Granite 4.1 8B, and Ministral 3 8B**

This is an **untrained raw-activation analysis**. It uses code-mean residual vectors at every extracted decoder layer, comparing code-only and code-plus-call prompts. Every program acts as a query. For each query, the six A/B implementations of its algorithm in the **other three languages** are its positive supports; the six implementations of the other algorithm for the **same task** are its hard-negative supports. The query is correct when its mean cosine to positives exceeds its mean cosine to hard negatives. Thus there are **1,600 four-language queries per model per layer**, and each of the 12 directed language comparisons has 400 queries. Chance for the conditional two-algorithm choice is approximately 50%.

![All-language accuracy across layers](figures/accuracy.svg)

*Figure 1. Overall raw-vector accuracy over all 100 tasks. Shading is a 95% bootstrap interval obtained by resampling tasks, not individual queries. The vertical marker is layer 29, selected in the earlier Gemma validation analysis. The models have different decoder depths: 48, 40, and 34 layers. Highest points on these full-data curves are exploratory.*

![Accuracy by query language across layers](figures/query_languages.svg)

*Figure 2. Code-plus-call/code-mean accuracy broken out by query language, with the other three languages pooled as support. Each line uses 400 queries per layer. Rust is included on equal footing with Python, JavaScript, and C++.*

![Directional language pair accuracy](figures/language_matrix.svg)

*Figure 3. At fixed layer 29 in the code-plus-call condition, each cell uses one query language and one different support language (two A/B programs for each candidate algorithm); 400 queries per non-diagonal cell. Blank cells are same-language comparisons, which this cross-language analysis excludes.*

## Scores

| Model | Prompt condition | Accuracy at fixed layer 29 | Exploratory best layer · accuracy |
| --- | --- | ---: | ---: |
{chr(10).join(line)}

For the **code-plus-call/code-mean** category at fixed layer 29, Gemma scores **94.56%**, Granite **92.00%**, and Ministral **88.38%**. That fixed layer is near the end of Ministral's shorter decoder. Its full-data curve instead peaks at **layer 21, 94.44%** (exploratory, selected on the same 100 tasks). This is why comparing only layer 29 would understate Ministral's available raw signal. The code-only and code-plus-call curves nearly coincide: their largest accuracy differences at any layer are **{100 * max_differences['gemma_4_12b']:.2f}**, **{100 * max_differences['granite_4_1_8b']:.2f}**, and **{100 * max_differences['ministral_3_8b']:.2f}** percentage points for Gemma, Granite, and Ministral. The pooled code tokens occur *before* the call in the causal prompt, so they cannot encode the later input. These conditions are not independent evidence of call-conditioned algorithm reasoning.

The Gemma calculation reproduces the previous 15-task Rust baseline exactly: **54/60 = 90%** at layer 29 for either code-mean condition. All 1,600 program source hashes match across the three models. All Modal runs checked for finite, nonzero vectors at every layer and condition. Gemma used the canonical matched-input activation set; Granite and Ministral used the earlier complete 100-task extraction. Their code is identical, and differences in later call inputs cannot causally affect the earlier code-mean tokens. Prompt formats and model tokenizers differ, so compare **ranking accuracy**, not raw cosine-margin magnitudes, across models.

This is a conditional comparison with the task and its two candidate algorithms supplied as labeled support. It does **not** prove a dedicated algorithm-equivalence subspace. Both algorithms can differ in length, operators, complexity, and library calls; raw similarity could use these correlates. The all-100-task curves are descriptive, not a fresh held-out test, and the 1,600 queries share only 100 independent tasks.

Source data: [Gemma results](gemma_4_12b.json), [Granite results](granite_4_1_8b.json), [Ministral results](ministral_3_8b.json). Computation: [raw.py](../../analysis/raw.py). [Gemma/Granite Modal run](https://modal.com/apps/d4js2468/main/ap-oTlbfvMduNzw90ylxVZ0CM), [Ministral Modal run](https://modal.com/apps/d4js2468/main/ap-4Mfoid0zJfQRmGnLO4bK0X).
"""
    (output / "report.md").write_text(markdown)
    body = MarkdownIt("commonmark", {"html": True}).enable("table").render(markdown)
    for name in ("accuracy", "query_languages", "language_matrix"):
        encoded = base64.b64encode((output / "figures" / f"{name}.svg").read_bytes()).decode()
        body = body.replace(f'src="figures/{name}.svg"', f'src="data:image/svg+xml;base64,{encoded}"')
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Raw algorithm signal across four languages</title><style>
:root {{ color-scheme: light; --ink:#1A2C42; --muted:#53677C; --line:#E2E8EE; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:#F5F7FA; color:var(--ink); font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
article {{ width:min(1350px,calc(100% - 34px)); margin:36px auto 72px; background:white; border:1px solid var(--line); border-radius:22px; padding:48px clamp(22px,5vw,72px); }}
h1,h2 {{ line-height:1.16; letter-spacing:-.035em; }} h1 {{ font-size:clamp(2.2rem,5vw,3.5rem); }} h2 {{ margin-top:45px; padding-top:28px; border-top:1px solid var(--line); }}
p,li {{ max-width:84ch; }} article>p:first-of-type {{ color:var(--muted); font-size:1.1rem; }} a {{ color:#008F88; }}
img {{ display:block; max-width:100%; height:auto; margin:28px 0 8px; border:1px solid var(--line); border-radius:12px; background:#F7F9FC; }} em {{ color:var(--muted); }}
table {{ width:100%; border-collapse:collapse; margin:22px 0; font-size:.95rem; }} th,td {{ padding:12px; text-align:left; border-bottom:1px solid var(--line); }} th {{ background:#F3F7FA; }} td:nth-child(n+3),th:nth-child(n+3) {{ text-align:right; }}
@media(max-width:700px) {{ article {{ padding:26px 18px; margin:14px auto; }} table {{ display:block; overflow-x:auto; white-space:nowrap; }} }}
</style></head><body><article>{body}</article></body></html>"""
    (output / "report.html").write_text(html)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gemma", type=Path, required=True)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--ministral", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = load({"gemma_4_12b": args.gemma, "granite_4_1_8b": args.granite, "ministral_3_8b": args.ministral})
    output = args.output
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for source, filename in ((args.gemma, "gemma_4_12b.json"), (args.granite, "granite_4_1_8b.json"), (args.ministral, "ministral_3_8b.json")):
        if source.resolve() != (output / filename).resolve():
            shutil.copyfile(source, output / filename)
    accuracy(data, figures / "accuracy.svg")
    by_language(data, figures / "query_languages.svg")
    matrix(data, figures / "language_matrix.svg")
    report(data, output)
    print(output / "report.html")


if __name__ == "__main__":
    main()
