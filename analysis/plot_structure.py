import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results" / "algorithm_structure_100"

MODELS = (
    ("gemma_4_12b", "Gemma 4 12B"),
    ("granite_4_1_8b", "Granite 4.1 8B"),
    ("ministral_3_8b", "Ministral 3 8B"),
)
COLORS = {"alignment": "#5265a9", "cka": "#168b83", "rsa": "#b77232", "raw": "#616b81", "pca": "#a4568e", "cpca": "#168b83"}


def load():
    return {model: json.loads((ROOT / f"{model}.json").read_text()) for model, _ in MODELS}


def load_call():
    return {model: json.loads((ROOT / f"{model}_code_call.json").read_text()) for model, _ in MODELS}


def structure_plot(data):
    figure, axes = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
    metrics = (("alignment", "Cross-language contrast cosine"), ("cka", "Contrast-conditioned linear CKA"), ("rsa", "Contrast-conditioned RSA"))
    for column, (model, label) in enumerate(MODELS):
        results = data[model]["results"]
        layers = [item["layer"] for item in results]
        for row, (metric, title) in enumerate(metrics):
            axis = axes[row, column]
            values = [item["structure"][metric] for item in results]
            axis.plot(layers, values, color=COLORS[metric], lw=2.4, label="Cross-language")
            reliability = [item["structure"]["ab_reliability"][metric] for item in results]
            axis.plot(layers, reliability, color="#a9adba", lw=1.4, ls=":", label="Within-language A/B")
            if metric == "alignment":
                axis.axhline(0, color="#9a9da4", lw=1, ls="--", label="Sign-flip expectation")
                task_values = np.array([item["structure"]["alignment_task"] for item in results])
                generator = np.random.default_rng(1729)
                resamples = generator.integers(0, 100, size=(1000, 100))
                bootstraps = task_values[:, resamples].mean(axis=-1)
                lower, upper = np.quantile(bootstraps, (0.025, 0.975), axis=1)
                axis.fill_between(layers, lower, upper, color=COLORS[metric], alpha=0.13, lw=0)
            else:
                null = [item["structure"][f"{metric}_null_95"] for item in results]
                axis.plot(layers, null, color="#d27376", lw=1.3, ls="--", label="Shuffled-task 95th pct")
            axis.set_title(label if row == 0 else title, loc="left", fontweight="semibold")
            axis.set_xlabel("Decoder layer")
            axis.set_ylabel(title if column == 0 else "Score")
            axis.grid(color="#dce2e9", alpha=0.65)
            axis.spines[["top", "right"]].set_visible(False)
            if row == 0 and column == 0:
                axis.legend(frameon=False, fontsize=8, loc="lower right")
            if row == 1 and column == 0:
                axis.legend(frameon=False, fontsize=8, loc="lower right")
    figure.suptitle("Algorithm-contrast structure across languages", fontsize=17, fontweight="semibold")
    figure.savefig(ROOT / "structure.png", dpi=180)
    figure.savefig(ROOT / "structure.svg")
    plt.close(figure)


def cpca_plot(data):
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained", sharex="col")
    for column, (model, label) in enumerate(MODELS):
        results = data[model]["results"]
        layers = [item["layer"] for item in results]
        selected = data[model]["selected_cpca_layer"]
        for row, split in enumerate(("validation", "test")):
            axis = axes[row, column]
            for method, name in (("raw", "Raw"), ("pca", "Algorithm PCA"), ("cpca", "cPCA")):
                values = [item["retrieval"][method][split]["accuracy"] for item in results]
                axis.plot(layers, values, color=COLORS[method], lw=2, label=name)
                if split == "test":
                    location = layers.index(selected)
                    axis.scatter(selected, values[location], color=COLORS[method], s=40, zorder=4)
            axis.axvline(selected, color="#9a9da4", lw=1, ls="--")
            axis.set_ylim(0.4, 1.02)
            axis.set_title(f"{label} · {split}", loc="left", fontweight="semibold")
            axis.set_xlabel("Decoder layer")
            axis.set_ylabel("15-task retrieval accuracy" if column == 0 else "Accuracy")
            axis.grid(color="#dce2e9", alpha=0.65)
            axis.spines[["top", "right"]].set_visible(False)
            if column == 0 and row == 0:
                axis.legend(frameon=False, fontsize=9, loc="lower right")
    figure.suptitle("16-dimensional cPCA: algorithm signal versus style background", fontsize=17, fontweight="semibold")
    figure.savefig(ROOT / "cpca.png", dpi=180)
    figure.savefig(ROOT / "cpca.svg")
    plt.close(figure)


def report(data, calls):
    rows = []
    for model, label in MODELS:
        item = data[model]
        selected = next(result for result in item["results"] if result["layer"] == item["selected_cpca_layer"])
        retrieval = selected["retrieval"]
        rows.append((label, item["selected_cpca_layer"], selected["structure"]["alignment"], selected["structure"]["cka"], selected["structure"]["cka_null_95"], selected["structure"]["rsa"], selected["structure"]["rsa_null_95"], retrieval["raw"]["test"]["accuracy"], retrieval["pca"]["test"]["accuracy"], retrieval["cpca"]["test"]["accuracy"]))
    table = "\n".join(f"<tr><td>{name}</td><td>{layer}</td><td>{alignment:.3f}</td><td>{cka:.3f} / {cka_null:.3f}</td><td>{rsa:.3f} / {rsa_null:.3f}</td><td>{raw:.1%}</td><td>{pca:.1%}</td><td>{cpca:.1%}</td></tr>" for name, layer, alignment, cka, cka_null, rsa, rsa_null, raw, pca, cpca in rows)
    replication = []
    for model, label in MODELS:
        base = data[model]["results"]
        call = calls[model]["results"]
        if [item["layer"] for item in base] != [item["layer"] for item in call]:
            raise ValueError(f"Condition layer mismatch: {model}")
        replication.append({
            "model": label,
            "max_alignment_change": max(abs(left["structure"]["alignment"] - right["structure"]["alignment"]) for left, right in zip(base, call)),
            "max_cka_change": max(abs(left["structure"]["cka"] - right["structure"]["cka"]) for left, right in zip(base, call)),
            "max_rsa_change": max(abs(left["structure"]["rsa"] - right["structure"]["rsa"]) for left, right in zip(base, call)),
            "max_cpca_test_change": max(abs(left["retrieval"]["cpca"]["test"]["accuracy"] - right["retrieval"]["cpca"]["test"]["accuracy"]) for left, right in zip(base, call)),
            "selected_call_layer": calls[model]["selected_cpca_layer"],
        })
    replication_table = "\n".join(f"<tr><td>{item['model']}</td><td>{item['max_alignment_change']:.4f}</td><td>{item['max_cka_change']:.4f}</td><td>{item['max_rsa_change']:.4f}</td><td>{item['max_cpca_test_change']:.1%}</td></tr>" for item in replication)
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Algorithm-contrast structure · three models</title><style>
    body{{font:16px/1.55 system-ui,-apple-system,sans-serif;color:#202a36;background:#f8fafc;margin:0}}main{{max-width:1120px;margin:auto;padding:44px 24px 70px}}h1{{font-size:2.1rem;line-height:1.2}}h2{{margin-top:42px}}p,li{{max-width:82ch}}figure{{margin:26px 0}}img{{width:100%;height:auto;border:1px solid #e0e6ed;background:white}}figcaption{{color:#526071;font-size:.9rem;margin-top:9px}}table{{border-collapse:collapse;width:100%;font-size:.91rem}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #dce2e9}}th{{background:#eaf0f5}}.scroll{{overflow:auto}}code{{background:#eaf0f5;padding:1px 4px;border-radius:3px}}.note{{border-left:4px solid #168b83;padding:8px 16px;background:#edf6f4}}a{{color:#145c8e}}
    </style></head><body><main><h1>Algorithm-contrast structure across three code models</h1>
    <p>100 tasks × 2 algorithms × 4 languages × 2 independently styled implementations = 1,600 programs per model. Gemma 4 12B, Granite 4.1 8B, and Ministral 3 8B were analyzed at every extracted decoder layer using the <strong>mean-pooled code-token residual</strong> under both code-only and code-plus-call prompts. Plots show code-only; the code-plus-call replication is quantified below. Vectors were L2-normalized before forming within-task contrasts. Every layer and condition passed finite and nonzero checks.</p>
    <p>For one task and one language, average A and B for each algorithm and subtract the second algorithm from the first. That leaves one algorithm-contrast vector per task per language. This subtracts their shared task component, although it cannot remove algorithm-correlated syntax, length, or library calls.</p>
    <h2>Cross-language structure</h2><figure><img src="structure.svg" alt="Layer curves for cross-language contrast cosine, CKA, and RSA for three models"><figcaption>Solid: cross-language comparison averaged over six language pairs. Gray dotted: within-language A/B reproducibility, not a strict ceiling. Red dashed: 95th percentile from 64 task-label shuffles for CKA/RSA. Cosine shading: 95% task-bootstrap interval; zero is the algorithm-sign-swap expectation.</figcaption></figure>
    <p><strong>Alignment</strong> compares the direction of the two-algorithm difference for the same task across languages. <strong>Linear CKA</strong> compares the similarity geometry among all 100 task contrasts. <strong>RSA</strong> compares ranks of the 4,950 inter-task contrast distances. Neither CKA nor RSA requires the actual model directions to match; alignment does. Task-label shuffles test whether cross-language geometry relies on matched task identities.</p>
    <h2>Contrastive PCA on unseen tasks</h2><figure><img src="cpca.svg" alt="Layer curves for raw vectors, algorithm PCA, and contrastive PCA on validation and test tasks"><figcaption>70 training, 15 validation, and 15 test tasks. Each panel uses 240 cross-language queries. Raw: no projection. Algorithm PCA: 16 directions of maximum algorithm-contrast variance. cPCA: 16 directions maximizing algorithm-contrast variance while penalizing same-algorithm language and A/B variance. Background weight is fixed at 1 after trace normalization. Vertical dashed line: layer selected by cPCA validation accuracy; test curves at other layers are exploratory.</figcaption></figure>
    <div class="scroll"><table><thead><tr><th>Model</th><th>Selected layer</th><th>Alignment</th><th>CKA / null95</th><th>RSA / null95</th><th>Raw test</th><th>PCA test</th><th>cPCA test</th></tr></thead><tbody>{table}</tbody></table></div>
    <p class="note">The selected test accuracy is a 2-way choice <em>within a known task</em>: does each program match its own algorithm's six programs in the other three languages more closely than the other algorithm's six? It is not 100-way task identification. The 240 queries come from only 15 independent tasks; bootstrap or new tasks are needed for a narrow generalization claim.</p>
    <h2>Code-plus-call replication</h2><p>Maximum absolute code-plus-call versus code-only change across all extracted layers:</p><div class="scroll"><table><thead><tr><th>Model</th><th>Alignment</th><th>CKA</th><th>RSA</th><th>cPCA test accuracy</th></tr></thead><tbody>{replication_table}</tbody></table></div><p>All three conditions selected the same cPCA layer. The almost unchanged structural measures are expected: the pooled code positions precede the later function call and cannot encode its input. The independently fitted cPCA accuracy varies slightly because a 16-dimensional eigenspace is sensitive to small changes.</p>
    <h2>Interpretation and limitations</h2><ul><li>Cross-language contrast geometry above task-shuffle null supports shared, task-aligned algorithm information. It does not identify a causal circuit or prove that the signal is independent of surface code statistics.</li><li>A/B reproducibility measures a different comparison from cross-language generalization, so its curve is a useful reference rather than a mathematical ceiling.</li><li>cPCA uses algorithm labels to construct its foreground, so it is a supervised contrast design despite the unsupervised eigendecomposition. Only training tasks influenced its directions; the layer was chosen on validation tasks.</li><li>Code-mean positions precede the later function call. A code-plus-call prompt would not add input-conditioned information at this anchor.</li><li>Only 100 tasks and two algorithms per task are available. Algorithm identities are nested within tasks, not universal algorithm classes, and token counts/operators can still covary with those identities.</li></ul>
    <p>Source files: <a href="gemma_4_12b.json">Gemma code-only</a>, <a href="granite_4_1_8b.json">Granite code-only</a>, <a href="ministral_3_8b.json">Ministral code-only</a>; <a href="gemma_4_12b_code_call.json">Gemma code-plus-call</a>, <a href="granite_4_1_8b_code_call.json">Granite code-plus-call</a>, <a href="ministral_3_8b_code_call.json">Ministral code-plus-call</a>.</p></main></body></html>"""
    (ROOT / "report.html").write_text(html)
    (ROOT / "summary.json").write_text(json.dumps({"selected": [dict(model=row[0], layer=row[1], alignment=row[2], cka=row[3], cka_null95=row[4], rsa=row[5], rsa_null95=row[6], raw_test=row[7], pca_test=row[8], cpca_test=row[9]) for row in rows], "condition_replication": replication}, indent=2) + "\n")


if __name__ == "__main__":
    matplotlib.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    data = load()
    calls = load_call()
    structure_plot(data)
    cpca_plot(data)
    report(data, calls)
    print((ROOT / "summary.json").read_text())
