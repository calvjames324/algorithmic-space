import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ("granite_4_1_8b", "ministral_3_8b")
LABELS = {"granite_4_1_8b": "Granite 4.1 8B", "ministral_3_8b": "Ministral 3 8B"}
SETTINGS = ("base", "lower_temperature", "hard_emphasis")
COLORS = {"base": "#4776db", "lower_temperature": "#e18448", "hard_emphasis": "#6b9f79", "raw": "#929baa"}


def load_records(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 198 or len({(r["model"], r["setting_name"], r["layer"]) for r in rows}) != 198:
        raise ValueError(f"Expected 198 unique heads, got {len(rows)}")
    return rows


def select(rows):
    chosen, raw = {}, {}
    for model in MODELS:
        group = [r for r in rows if r["model"] == model]
        chosen[model] = max(group, key=lambda r: r["global"]["validation_no_rust"]["mean_recall"])
        layers = {}
        for item in group:
            layers.setdefault(item["layer"], item)
        raw[model] = max(layers.values(), key=lambda r: r["raw_global"]["validation_no_rust"]["mean_recall"])
    return chosen, raw


def bootstrap(raw, probe, seed=1729, draws=10000):
    a, b = raw["task_recall"], probe["task_recall"]
    tasks = sorted(set(a) & set(b))
    delta = [b[t] - a[t] for t in tasks]
    rng = random.Random(seed)
    values = sorted(sum(delta[rng.randrange(len(tasks))] for _ in tasks) / len(tasks) for _ in range(draws))
    return {"mean": sum(delta) / len(tasks), "low": values[int(.025 * draws)], "high": values[int(.975 * draws)], "tasks": len(tasks)}


def plot_layers(rows, chosen, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex="col")
    for i, model in enumerate(MODELS):
        group = [r for r in rows if r["model"] == model]
        for j, metric in enumerate(("mean_recall", "hard_pair_auc")):
            ax = axes[i, j]
            for setting in SETTINGS:
                part = sorted((r for r in group if r["setting_name"] == setting), key=lambda r: r["layer"])
                ax.plot([r["layer"] for r in part], [r["global"]["test_rust_full_gallery"][metric] for r in part], color=COLORS[setting], label=setting.replace("_", " "), lw=1.8)
            raw_by_layer = {}
            for r in group:
                raw_by_layer.setdefault(r["layer"], r)
            layers = sorted(raw_by_layer)
            ax.plot(layers, [raw_by_layer[k]["raw_global"]["test_rust_full_gallery"][metric] for k in layers], "--", color=COLORS["raw"], label="raw", lw=2)
            b = chosen[model]
            ax.scatter([b["layer"]], [b["global"]["test_rust_full_gallery"][metric]], s=55, facecolor="white", edgecolor="#172238", zorder=5)
            ax.set_title("Held-out Rust Recall@7" if j == 0 else "Positive vs hard-negative AUC")
            ax.grid(alpha=.18)
            if j == 0:
                ax.set_ylabel(LABELS[model])
                ax.set_ylim(0, 1)
            if i == 1:
                ax.set_xlabel("Decoder layer")
            if i == 0 and j == 0:
                ax.legend(frameon=False, ncol=2)
    fig.suptitle("Code-only, code-mean probe and raw performance by layer", weight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(out / "layer_curves.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_selected(chosen, raw, out):
    x = np.arange(2)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, metric, title in ((axes[0], "mean_recall", "Recall@7"), (axes[1], "perfect_rate", "All seven found")):
        ax.bar(x - .24, [chosen[m]["raw_global"]["test_rust_full_gallery"][metric] for m in MODELS], .23, color="#b8bec8", label="Raw at probe layer")
        ax.bar(x, [chosen[m]["global"]["test_rust_full_gallery"][metric] for m in MODELS], .23, color="#4776db", label="Probe")
        ax.bar(x + .24, [raw[m]["raw_global"]["test_rust_full_gallery"][metric] for m in MODELS], .23, color="#778398", label="Best raw layer")
        ax.set_xticks(x, [LABELS[m] for m in MODELS])
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Fraction of 60 unseen Rust queries")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "selected_vs_raw.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "#f7f9fc", "axes.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    rows = load_records(args.records)
    chosen, raw = select(rows)
    plot_layers(rows, chosen, args.output)
    plot_selected(chosen, raw, args.output)
    summary = {}
    for model in MODELS:
        item = chosen[model]
        probe_test = item["global"]["test_rust_full_gallery"]
        raw_test = item["raw_global"]["test_rust_full_gallery"]
        best_raw_test = raw[model]["raw_global"]["test_rust_full_gallery"]
        ci = bootstrap(best_raw_test, probe_test)
        summary[model] = {"selected_setting": item["setting_name"], "selected_layer": item["layer"], "hyperparameters": item["setting"], "validation_recall_at_5": item["global"]["validation_no_rust"]["mean_recall"], "probe_test": probe_test, "raw_same_layer_test": raw_test, "best_raw_validation_layer": raw[model]["layer"], "best_raw_test": best_raw_test, "paired_probe_minus_raw_bootstrap": ci}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    table = "".join(
        f"<tr><td>{LABELS[m]}</td><td>{summary[m]['selected_setting']}</td><td>{summary[m]['selected_layer']}</td><td>{summary[m]['validation_recall_at_5']:.1%}</td><td>{summary[m]['probe_test']['mean_recall']:.1%}</td><td>{summary[m]['probe_test']['near_perfect_rate']:.1%}</td><td>{summary[m]['probe_test']['perfect_rate']:.1%}</td><td>{summary[m]['probe_test']['hard_pair_auc']:.3f}</td><td>{summary[m]['best_raw_test']['mean_recall']:.1%}</td></tr>"
        for m in MODELS
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Code-mean probe results</title><style>body{{max-width:1100px;margin:38px auto;padding:0 22px;background:#f7f9fc;color:#172238;font:16px/1.55 system-ui,sans-serif}}h1{{font-size:34px}}h2{{margin-top:34px}}.lead{{color:#4d5e76;font-size:19px}}.card{{background:white;border:1px solid #e0e6f0;border-radius:12px;padding:20px;margin:18px 0}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;border-bottom:1px solid #e7ebf1;text-align:left}}small{{color:#526179}}</style><body><h1>Algorithm retrieval from code-mean activations</h1><p class="lead">Granite 4.1 8B and Ministral 3 8B · 100 tasks · 1,600 programs per model · layers 5 through final</p><div class="card"><p>Each probe maps a normalized 4,096D code-mean vector into 256D, then L2-normalizes it. Training uses 70 tasks; 15 validation tasks select checkpoint, setting, and layer; 15 tasks are held out for testing. Rust is excluded from training and validation scoring.</p><p>Three settings were compared at every layer: baseline (temperature 0.07, hard-negative weight 1), lower temperature (0.05, weight 1), and stronger hard negatives (0.07, weight 2). Each head trains for up to 400 steps. All 198 heads were trained in one GPU batch.</p></div><h2>Layer curves</h2><div class="card"><img src="layer_curves.png" alt="Test retrieval and hard-negative ranking by layer"></div><p>Open circles mark settings and layers selected using validation scores. Layer-by-layer Rust test curves are descriptive; they were not used to select the reported result. Recall@7 is the fraction of seven same-task, same-algorithm programs found among the top seven of all 1,599 other programs. Hard AUC is the probability that a true match ranks above a program solving that task with the other algorithm.</p><h2>Selected probe versus raw activation</h2><div class="card"><img src="selected_vs_raw.png" alt="Validation-selected probe compared with raw activations"></div><div class="card"><table><thead><tr><th>Model</th><th>Setting</th><th>Layer</th><th>Val R@5</th><th>Test R@7</th><th>At least 6/7</th><th>7/7</th><th>Hard AUC</th><th>Best raw R@7</th></tr></thead><tbody>{table}</tbody></table><p><small>Bootstrap confidence intervals resample the 15 held-out tasks, treating a task—not each of its four Rust implementations—as the independent unit. The best raw layer is also selected by validation. Detailed metrics are in summary.json and results.jsonl.</small></p></div><h2>Interpretation limits</h2><p>The probe improves algorithm retrieval over the raw representations in this held-out evaluation. That is correlational evidence that a linear projection reads useful task and algorithm information. It does not show that the model itself uses the same computation, and the generated programs may carry incidental cues correlated with algorithm labels.</p><p><small>Weights remain on the Modal volume at algorithmic_global_probes/6ae2285b805b49ad/code_only_code_mean_256d_400steps/weights_198x4096x256.safetensors.</small></p></body></html>"""
    (args.output / "report.html").write_text(page)
    print(json.dumps({m: {"setting": summary[m]["selected_setting"], "layer": summary[m]["selected_layer"], "test_recall_at_7": summary[m]["probe_test"]["mean_recall"]} for m in MODELS}, indent=2))


if __name__ == "__main__":
    main()
