import argparse
import html
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FAMILIES = (("code_only", "code_mean"), ("code_call", "code_mean"), ("code_call", "output_query"))
COLORS = {"raw": "#8b95a7", 128: "#4776db", 256: "#e18448", "length": "#86986b"}
LABELS = {("code_only", "code_mean"): "Code only · mean code", ("code_call", "code_mean"): "Code + call · mean code", ("code_call", "output_query"): "Code + call · output query"}


def load_records(path):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    keys = [(record["condition"], record["anchor"], record["layer"], record["dimension"]) for record in records]
    if len(records) != 204 or len(set(keys)) != 204:
        raise ValueError(f"Expected 204 unique probe records, found {len(records)}")
    return records


def select_best(records):
    chosen = {}
    for family in FAMILIES:
        for dimension in (128, 256):
            candidates = [item for item in records if (item["condition"], item["anchor"]) == family and item["dimension"] == dimension]
            chosen[(family, dimension)] = max(candidates, key=lambda item: (item["global"]["validation_no_rust"]["mean_recall"], item["global"]["validation_no_rust"]["perfect_rate"], -item["layer"]))
        candidates = [item for item in records if (item["condition"], item["anchor"]) == family and item["dimension"] == 128]
        chosen[(family, "raw")] = max(candidates, key=lambda item: (item["raw_global"]["validation_no_rust"]["mean_recall"], item["raw_global"]["validation_no_rust"]["perfect_rate"], -item["layer"]))
    return chosen


def scores(record, method, group="test_rust_full_gallery"):
    return record["raw_global" if method == "raw" else "global"][group]


def bootstrap(raw, projected, metric="task_recall", seed=1729, repeats=10000):
    names = sorted(set(raw[metric]) & set(projected[metric]))
    differences = [projected[metric][name] - raw[metric][name] for name in names]
    generator = random.Random(seed)
    estimates = [sum(differences[generator.randrange(len(names))] for _ in names) / len(names) for _ in range(repeats)]
    estimates.sort()
    return {"mean": sum(differences) / len(names), "low": estimates[int(.025 * repeats)], "high": estimates[int(.975 * repeats)], "tasks": len(names)}


def setup():
    plt.rcParams.update({"figure.facecolor": "#f7f9fc", "axes.facecolor": "#ffffff", "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": "#243047", "text.color": "#172238", "xtick.color": "#536179", "ytick.color": "#536179", "font.size": 10, "axes.titleweight": "bold", "savefig.facecolor": "#f7f9fc"})


def save(figure, path):
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def plot_layers(records, out):
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    for row, family in enumerate(FAMILIES):
        batch = sorted([item for item in records if (item["condition"], item["anchor"]) == family], key=lambda item: item["layer"])
        for col, (metric, title) in enumerate((("mean_recall", "Global Recall@7 · unseen Rust queries"), ("hard_pair_auc", "Positive–hard-negative ranking AUC"))):
            axis = axes[row, col]
            for method in ("raw", 128, 256):
                subset = [item for item in batch if item["dimension"] == (128 if method == "raw" else method)]
                value = [scores(item, "raw" if method == "raw" else "probe")[metric] for item in subset]
                axis.plot([item["layer"] for item in subset], value, color=COLORS[method], linewidth=2.1, label=str(method) if method != "raw" else "Raw", alpha=.95)
            axis.set_ylabel(LABELS[family] if col == 0 else title)
            axis.grid(alpha=.18)
            if row == 0:
                axis.set_title(title)
            if row == 2:
                axis.set_xlabel("Decoder layer")
            if row == 0 and col == 0:
                axis.legend(frameon=False, ncol=3)
    fig.suptitle("Global algorithm retrieval and same-task hard-negative separation", fontsize=16, weight="bold", y=1.01)
    fig.tight_layout()
    save(fig, out / "layers.png")


def plot_selected(chosen, length, out):
    names = [LABELS[family] for family in FAMILIES]
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for index, metric in enumerate(("mean_recall", "perfect_rate")):
        for offset, method in enumerate(("raw", 128, 256)):
            values = [scores(chosen[(family, method)], method)[metric] for family in FAMILIES]
            axes[index].bar(x + (offset - 1) * .24, values, width=.22, color=COLORS[method], label="Raw" if method == "raw" else f"{method}D probe")
        axes[index].axhline(length["test_rust_full_gallery"][metric], color=COLORS["length"], linestyle="--", linewidth=1.6, label="Length-only control")
        axes[index].set_xticks(x, ["Code-only\nmean", "Code+call\nmean", "Code+call\nquery"])
        axes[index].set_ylim(0, 1)
        axes[index].set_title("Mean fraction of seven found" if index == 0 else "All seven found")
        axes[index].set_ylabel("Fraction of unseen Rust queries")
        axes[index].grid(axis="y", alpha=.17)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Validation-selected layers · 60 unseen Rust queries", fontsize=15, weight="bold")
    fig.tight_layout()
    save(fig, out / "selected.png")


def plot_histograms(chosen, out):
    best = max((chosen[(family, dimension)] for family in FAMILIES for dimension in (128, 256)), key=lambda item: item["global"]["validation_no_rust"]["mean_recall"])
    raw = scores(best, "raw")
    probe = scores(best, "probe")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(8)
    axes[0].bar(x - .19, raw["histogram"], width=.37, color=COLORS["raw"], label="Raw matched layer")
    axes[0].bar(x + .19, probe["histogram"], width=.37, color=COLORS[best["dimension"]], label=f"{best['dimension']}D probe")
    axes[0].set_xticks(x, [f"{value}/7" for value in x])
    axes[0].set_ylabel("Rust queries (of 60)")
    axes[0].set_title("How many of seven true matches land in top seven?")
    axes[0].legend(frameon=False)
    for index, (label, item, color) in enumerate((("Raw", raw, COLORS["raw"]), ("Probe", probe, COLORS[best["dimension"]]))):
        axes[1].bar(index - .15, item["mean_positive_distance"], width=.3, color=color, alpha=.55)
        axes[1].bar(index + .15, item["mean_hard_distance"], width=.3, color=color)
    axes[1].set_xticks([0, 1], ["Raw", "Probe"])
    axes[1].set_ylabel("Mean cosine dissimilarity = 1 − cosine")
    axes[1].set_title("Same algorithm (pale) vs other algorithm (solid)")
    axes[1].grid(axis="y", alpha=.17)
    fig.suptitle(f"Top validation-selected test configuration: {LABELS[(best['condition'], best['anchor'])]}, layer {best['layer']}, {best['dimension']}D", fontsize=13, weight="bold")
    fig.tight_layout()
    save(fig, out / "histogram_and_distance.png")
    return best


def plot_task_differences(best, out):
    raw = scores(best, "raw")["task_recall"]
    probe = scores(best, "probe")["task_recall"]
    tasks = sorted(raw, key=lambda name: probe[name] - raw[name])
    values = [probe[name] - raw[name] for name in tasks]
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.barh(tasks, values, color=["#5c9e83" if value >= 0 else "#d57673" for value in values])
    axis.axvline(0, color="#36445f", linewidth=1)
    axis.set_xlabel("Change in Recall@7: probe minus matched raw")
    axis.set_title("Paired differences across the 15 unseen tasks")
    axis.grid(axis="x", alpha=.15)
    fig.tight_layout()
    save(fig, out / "task_differences.png")


def report(records, length, chosen, best, out):
    rows = []
    for family in FAMILIES:
        for method in ("raw", 128, 256):
            item = chosen[(family, method)]
            metric = scores(item, method)
            rows.append(f"<tr><td>{html.escape(LABELS[family])}</td><td>{'Raw' if method == 'raw' else str(method) + 'D'}</td><td>{item['layer']}</td><td>{metric['mean_recall']:.1%}</td><td>{metric['near_perfect_rate']:.1%}</td><td>{metric['perfect_rate']:.1%}</td><td>{metric['hard_pair_auc']:.3f}</td></tr>")
    paired = bootstrap(scores(best, "raw"), scores(best, "probe"))
    best_raw = max((chosen[(family, "raw")] for family in FAMILIES), key=lambda item: item["raw_global"]["validation_no_rust"]["mean_recall"])
    paired_best_raw = bootstrap(scores(best_raw, "raw"), scores(best, "probe"))
    allrust = scores(best, "probe", "test_rust_full_gallery")
    testall = scores(best, "probe", "test_all_full_gallery")
    full = scores(best, "probe", "all_1600_descriptive")
    random_balanced = (allrust["mean_recall"] * 7 + allrust["mean_hard_intrusions"]) / 15
    best_raw_score = scores(best_raw, "raw")["mean_recall"]
    body = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Global algorithm retrieval</title><style>body{{background:#f7f9fc;color:#172238;font:16px/1.55 system-ui,-apple-system,sans-serif;max-width:1150px;margin:0 auto;padding:42px 24px}}h1{{font-size:38px;line-height:1.15}}h2{{margin-top:40px}}p{{max-width:960px}}.lead{{font-size:19px;color:#4a5b76}}.card{{background:#fff;border:1px solid #e0e6f0;border-radius:14px;padding:22px;margin:22px 0;box-shadow:0 6px 24px #192d4a0b}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #e7ebf1;text-align:left}}th{{color:#40516b}}code{{background:#e9edf4;padding:2px 5px;border-radius:4px}}.small{{font-size:13px;color:#58677d}}.big{{font-size:25px;font-weight:700;color:#244caa}}</style></head><body><h1>Can a linear probe recover algorithm identity globally?</h1><p class="lead">Gemma 4 12B · 100 tasks · 2 algorithms/task · 4 languages · 2 implementations/language · 1,600 programs</p><div class="card"><p class="big">{allrust['mean_recall']:.1%} Recall@7 · {allrust['perfect_rate']:.1%} perfect top-7</p><p>These are for 60 Rust queries from 15 unseen test tasks using the best validation-selected probe. Its matched-layer raw vector scored {scores(best, 'raw')['mean_recall']:.1%} Recall@7, a {paired['mean']:+.1%} gain (15-task paired bootstrap 95% interval {paired['low']:+.1%} to {paired['high']:+.1%}). The <em>best validation-selected raw layer</em> scored {best_raw_score:.1%}; the probe's smaller gain over that stronger baseline is {paired_best_raw['mean']:+.1%} (95% interval {paired_best_raw['low']:+.1%} to {paired_best_raw['high']:+.1%}).</p></div><h2>Exactly what is ranked</h2><p>For each program, cosine similarity ranks all other 1,599 programs. Exactly seven are positives: the other programs from the <em>same task and same algorithm</em>, spanning implementations and languages. Eight are same-task, different-algorithm hard negatives. The other 1,584 programs are different-task negatives. A score of 6/7 means six true positives appeared among the top seven and one negative intruded. Recall@7 averages these fractions over queries; perfect rate counts only 7/7. A random top-seven gallery is about 0.44% Recall@7.</p><p>The principal test uses 60 Rust programs from 15 tasks withheld entirely from training and layer selection. Rust was withheld from probe training, but Rust from other tasks remains in the global gallery. Validation-selected layers use 180 non-Rust queries from 15 validation tasks and top-five retrieval among non-Rust gallery programs. The 240-query all-language test and 1,600-query all-program analysis are secondary; the latter includes training data and is descriptive, not a generalization estimate.</p><h2>All layers and activation families</h2><div class="card"><img src="layers.png" alt="Recall and hard-negative AUC across layers"></div><p>Hard-negative AUC is the fraction of positive-versus-same-task-other-algorithm pairs correctly ordered. AUC=0.5 is chance, 1.0 is perfect. It is a direct dissimilarity test within a task and does not depend on the global gallery size.</p><h2>Validation-selected layers</h2><div class="card"><img src="selected.png" alt="Best-layer raw and probe comparison"></div><div class="card"><table><thead><tr><th>Activation</th><th>Method</th><th>Layer</th><th>Recall@7</th><th>≥6/7</th><th>7/7</th><th>Hard AUC</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div><p>The raw method also gets its own best layer from validation; each trained head is also compared with its raw vector at the <em>same</em> layer. The length-only control scores {length['test_rust_full_gallery']['mean_recall']:.1%} Recall@7. A balanced within-task label-shuffle expectation for the best probe, conditioned on how many same-task programs enter top seven, is {random_balanced:.1%} Recall@7; this is an analytic expectation, not a separately fitted shuffled probe.</p><h2>Where errors occur</h2><div class="card"><img src="histogram_and_distance.png" alt="Top-seven hit histogram and cosine dissimilarity"></div><p>For the highlighted probe, the average top-seven intrusions are {allrust['mean_hard_intrusions']:.2f} same-task other-algorithm and {allrust['mean_soft_intrusions']:.2f} different-task programs. Cosine dissimilarity is 1 − cosine. Comparing positive and hard-negative distances <em>within</em> a representation is meaningful; absolute distances across raw and projected spaces are not directly comparable because the geometry and dimension change.</p><h2>Variation across held-out tasks</h2><div class="card"><img src="task_differences.png" alt="Paired task differences"></div><h2>Secondary views and cautions</h2><p>The same selected probe scores {testall['mean_recall']:.1%} Recall@7 on all 240 programs from the 15 test tasks, versus {full['mean_recall']:.1%} on all 1,600 queries. The full-gallery result includes training queries and must not be treated as held-out accuracy. Only 15 independent tasks enter the primary confidence interval; the 60 Rust queries are correlated within task. Performance can still exploit algorithm-correlated code length, library calls, token frequencies, and generation artifacts. A high score establishes decodable correlational information, not a causal algorithm circuit. Passing only two test examples per generated program also does not prove full behavioral equivalence.</p><p class="small">Checkpoint weights and full per-configuration metrics are saved in the canonical Modal volume; figures and this page are derived from those metrics. Layer and configuration choice used validation only; no test-driven hyperparameter retuning is included.</p></body></html>"""
    (out / "report.html").write_text(body)
    summary = {"selected": [{"condition": family[0], "anchor": family[1], "method": method, "layer": chosen[(family, method)]["layer"], "test": scores(chosen[(family, method)], method)} for family in FAMILIES for method in ("raw", 128, 256)], "best_validation_probe": {"condition": best["condition"], "anchor": best["anchor"], "layer": best["layer"], "dimension": best["dimension"]}, "paired_bootstrap_matched_layer": paired, "paired_bootstrap_best_raw": paired_best_raw, "length_control": length["test_rust_full_gallery"], "within_task_shuffled_label_expectation": random_balanced}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("length_control", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup()
    records = load_records(args.records)
    length = json.loads(args.length_control.read_text())
    chosen = select_best(records)
    plot_layers(records, args.output)
    plot_selected(chosen, length, args.output)
    best = plot_histograms(chosen, args.output)
    plot_task_differences(best, args.output)
    report(records, length, chosen, best, args.output)
    print(json.dumps({"report": str(args.output / "report.html"), "best": (best["condition"], best["anchor"], best["layer"], best["dimension"])}))


if __name__ == "__main__":
    main()
