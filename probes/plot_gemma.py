import argparse
import base64
import html
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from markdown_it import MarkdownIt
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "algorithmic_infonce_gemma4_12b"
CONDITIONS = (
    ("code_only", "code_mean", "Code only · code mean"),
    ("code_call", "code_mean", "Code + call · code mean"),
    ("code_call", "output_query", "Code + call · Result:"),
)
METHODS = ("raw", 128, 256)
COLORS = {"raw": "#8595A8", 128: "#008F88", 256: "#5B63D9"}
NAMES = {"raw": "Raw 3,840D", 128: "Linear 128D", 256: "Linear 256D"}
INK = "#1A2C42"
GRID = "#E4EAF0"


def load(journal, baseline, summary):
    trained = [json.loads(line) for line in journal.read_text().splitlines() if line]
    raw = json.loads(baseline.read_text())
    run = json.loads(summary.read_text())
    if len(trained) != 204 or len(raw["results"]) != 102:
        raise ValueError("Expected 204 trained and 102 raw configurations")
    if raw["split"] != run["split"] or raw["model_revision"] != run["model_revision"]:
        raise ValueError("Baseline and trained run differ in split or model revision")
    if len({(row["condition"], row["anchor"], row["layer"], row["dimension"]) for row in trained}) != 204:
        raise ValueError("Duplicate trained configuration")
    if len({(row["condition"], row["anchor"], row["layer"]) for row in raw["results"]}) != 102:
        raise ValueError("Duplicate raw configuration")
    if any(row["test"]["queries"] != 60 for row in trained + raw["results"]):
        raise ValueError("Unexpected test query count")
    grouped = defaultdict(list)
    for row in raw["results"]:
        grouped[(row["condition"], row["anchor"], "raw")].append(row)
    for row in trained:
        grouped[(row["condition"], row["anchor"], row["dimension"])].append(row)
    if len(grouped) != 9 or any(len(rows) != 34 for rows in grouped.values()):
        raise ValueError("Incomplete layer sweep")
    return grouped, raw, run


def best(rows):
    return max(rows, key=lambda row: (
        row["validation"]["hard_negative_accuracy"],
        row["validation"]["mean_positive_minus_hard_similarity"],
    ))


def style(axis):
    axis.set_facecolor("white")
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#D3DBE4")
    axis.spines["bottom"].set_color("#D3DBE4")
    axis.tick_params(colors="#53677C", labelsize=9, length=0)
    axis.set_xticks([15, 20, 24, 29, 35, 40, 44, 48])


def curves(grouped, metric, output):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    for axis, (condition, anchor, title) in zip(axes, CONDITIONS):
        style(axis)
        axis.set_title(title, color=INK, fontsize=12, fontweight="bold", pad=14)
        for method in METHODS:
            rows = sorted(grouped[(condition, anchor, method)], key=lambda row: row["layer"])
            values = [row["test"][metric] for row in rows]
            axis.plot(
                [row["layer"] for row in rows], values,
                color=COLORS[method], linewidth=2.6 if method != "raw" else 2.2,
                label=NAMES[method], alpha=0.98,
            )
            chosen = best(rows)
            axis.scatter(
                chosen["layer"], chosen["test"][metric], s=76, color=COLORS[method],
                edgecolor="white", linewidth=1.7, zorder=5,
            )
        axis.set_xlim(14.5, 48.5)
        axis.set_xlabel("Decoder layer", color=INK, fontsize=10)
        if metric == "hard_negative_accuracy":
            axis.axhline(0.5, color="#C4CFDB", linestyle=(0, (4, 4)), linewidth=1)
            axis.set_ylim(0.44, 1.02)
            axis.set_yticks(np.arange(0.5, 1.01, 0.1))
            axis.yaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
        else:
            axis.axhline(0, color="#C4CFDB", linestyle=(0, (4, 4)), linewidth=1)
            axis.set_ylim(-0.055, 0.53)
            axis.set_yticks(np.arange(0, 0.51, 0.1))
    axes[0].set_ylabel(
        "Held-out Rust accuracy" if metric == "hard_negative_accuracy" else "Mean positive − hard cosine",
        color=INK, fontsize=10,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.025), ncol=3, frameon=False)
    figure.patch.set_facecolor("#F7F9FC")
    figure.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.23, wspace=0.13)
    figure.savefig(output, format="svg", facecolor=figure.get_facecolor())
    figure.savefig(output.with_suffix(".png"), dpi=160, facecolor=figure.get_facecolor())
    plt.close(figure)


def selected_chart(grouped, output):
    figure, axis = plt.subplots(figsize=(12, 4.4))
    style(axis)
    axis.set_xticks(np.arange(0.5, 1.01, 0.1))
    axis.xaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
    axis.set_xlim(0.47, 1.02)
    axis.set_ylim(-0.5, 2.5)
    axis.set_yticks(range(3), [label for _, _, label in CONDITIONS])
    axis.invert_yaxis()
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.grid(axis="y", visible=False)
    axis.axvline(0.5, color="#C4CFDB", linestyle=(0, (4, 4)), linewidth=1)
    offsets = {"raw": -0.19, 128: 0, 256: 0.19}
    for index, (condition, anchor, label) in enumerate(CONDITIONS):
        for method in METHODS:
            selected = best(grouped[(condition, anchor, method)])
            accuracy = selected["test"]["hard_negative_accuracy"]
            y = index + offsets[method]
            axis.plot([0.5, accuracy], [y, y], color=COLORS[method], linewidth=2.4, alpha=0.7)
            axis.scatter([accuracy], [y], s=85, color=COLORS[method], edgecolor="white", linewidth=1.6, zorder=4)
            axis.text(accuracy + 0.009, y + 0.02, f"{accuracy:.1%}", color=COLORS[method], fontsize=9, va="center")
    axis.set_title("Test accuracy at each method's validation-selected layer", loc="left", color=INK, fontsize=13, fontweight="bold")
    axis.set_xlabel("Held-out Rust accuracy (60 queries)", color=INK, fontsize=10)
    handles = [plt.Line2D([0], [0], color=COLORS[method], linewidth=3) for method in METHODS]
    axis.legend(handles, [NAMES[method] for method in METHODS], loc="lower right", frameon=False, ncol=3)
    figure.patch.set_facecolor("#F7F9FC")
    figure.subplots_adjust(left=0.22, right=0.965, top=0.88, bottom=0.17)
    figure.savefig(output, format="svg", facecolor=figure.get_facecolor())
    figure.savefig(output.with_suffix(".png"), dpi=160, facecolor=figure.get_facecolor())
    plt.close(figure)


def heatmap(grouped, output):
    labels = []
    values = []
    for condition, anchor, label in CONDITIONS:
        for width in (128, 256):
            rows = sorted(grouped[(condition, anchor, width)], key=lambda row: row["layer"])
            labels.append(f"{label} · {width}D")
            values.append([row["test"]["hard_negative_accuracy"] for row in rows])
    figure, axis = plt.subplots(figsize=(13.5, 4.3))
    cmap = LinearSegmentedColormap.from_list("signal", ["#F2D9CF", "#F7F8F9", "#C9E9DF", "#009D92", "#3E5FC5"])
    image = axis.imshow(values, aspect="auto", vmin=0.5, vmax=1.0, cmap=cmap)
    axis.set_yticks(range(6), labels, color=INK, fontsize=9)
    axis.set_xticks([0, 5, 9, 14, 19, 24, 29, 33], [15, 20, 24, 29, 34, 39, 44, 48])
    axis.set_xlabel("Decoder layer", color=INK, fontsize=10)
    axis.axvline(9, color="#263F5F", linestyle="--", linewidth=1.5, alpha=0.7)
    axis.set_title("All 204 trained heads: held-out Rust accuracy", loc="left", color=INK, fontsize=13, fontweight="bold", pad=12)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    bar = figure.colorbar(image, ax=axis, pad=0.012, fraction=0.023)
    bar.ax.yaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
    bar.ax.tick_params(labelsize=8, colors="#53677C", length=0)
    figure.patch.set_facecolor("#F7F9FC")
    figure.subplots_adjust(left=0.25, right=0.96, top=0.86, bottom=0.18)
    figure.savefig(output, format="svg", facecolor=figure.get_facecolor())
    figure.savefig(output.with_suffix(".png"), dpi=160, facecolor=figure.get_facecolor())
    plt.close(figure)


def gap_chart(grouped, output):
    figure, axis = plt.subplots(figsize=(8.4, 6.2))
    style(axis)
    palette = {
        ("code_only", "code_mean"): "#008F88",
        ("code_call", "code_mean"): "#5B63D9",
        ("code_call", "output_query"): "#D58462",
    }
    for condition, anchor, label in CONDITIONS:
        for width, marker in ((128, "o"), (256, "^")):
            rows = grouped[(condition, anchor, width)]
            axis.scatter(
                [row["validation"]["hard_negative_accuracy"] for row in rows],
                [row["test"]["hard_negative_accuracy"] for row in rows],
                color=palette[(condition, anchor)], marker=marker, s=33,
                alpha=0.63, edgecolor="white", linewidth=0.5,
                label=f"{label} · {width}D",
            )
    axis.plot([0.48, 1], [0.48, 1], color="#AAB7C5", linestyle="--", linewidth=1.2)
    axis.set_xlim(0.48, 1.01)
    axis.set_ylim(0.48, 1.01)
    axis.set_xlabel("Validation accuracy · Python / JavaScript / C++", color=INK)
    axis.set_ylabel("Test accuracy · held-out Rust", color=INK)
    axis.set_title("Generalization across tasks and language", loc="left", color=INK, fontsize=13, fontweight="bold", pad=12)
    axis.xaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
    axis.yaxis.set_major_formatter(lambda value, pos: f"{value:.0%}")
    axis.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.5)
    figure.patch.set_facecolor("#F7F9FC")
    figure.subplots_adjust(left=0.13, right=0.97, top=0.9, bottom=0.13)
    figure.savefig(output, format="svg", facecolor=figure.get_facecolor())
    figure.savefig(output.with_suffix(".png"), dpi=160, facecolor=figure.get_facecolor())
    plt.close(figure)


def write_text(grouped, raw, run, output):
    def value(condition, anchor, method):
        return best(grouped[(condition, anchor, method)])

    table = []
    for condition, anchor, label in CONDITIONS:
        cells = [value(condition, anchor, method) for method in METHODS]
        table.append(
            f"| {label} | {cells[0]['layer']} · {cells[0]['test']['hard_negative_accuracy']:.1%} "
            f"| {cells[1]['layer']} · {cells[1]['test']['hard_negative_accuracy']:.1%} "
            f"| {cells[2]['layer']} · {cells[2]['test']['hard_negative_accuracy']:.1%} |"
        )
    contracts = json.loads((ROOT / "data" / "tasks.json").read_text())
    example = next(task for task in contracts["tasks"] if task["task_id"] == "task_001")
    task_names = {task["task_id"]: task["name"] for task in contracts["tasks"]}
    test_tasks = ", ".join(f"**{task_id}** ({task_names[task_id]})" for task_id in run["split"]["test"])
    source = ROOT / "data" / "programs" / "task_001"
    examples = [
        ("Pairwise scan · Python A", source / "1" / "python" / "A.json"),
        ("Pairwise scan · Python B", source / "1" / "python" / "B.json"),
        ("Pairwise scan · Rust A", source / "1" / "rust" / "A.json"),
        ("Sort adjacent · Python A", source / "3" / "python" / "A.json"),
    ]
    snippets = "\n".join(
        f"**{label}**\n\n<pre><code>{html.escape(json.loads(path.read_text())['code'])}</code></pre>\n"
        for label, path in examples
    )
    markdown = f"""# Algorithm identity across programming languages

**Status update · Gemma 4 12B · held-out Rust test**

This experiment asks whether a linear readout of Gemma's hidden states can identify **which algorithm** a program uses, even when the program is written in another language or with different control flow. The trained heads distinguish algorithms on unseen tasks. The corrected raw baseline also performs strongly, so much of the signal is already accessible before training.

> **Raw baseline independently rerun on 11 October 2026.** The fresh run read the canonical Modal activation volume and checked for zero vectors in all **102 layer/condition/anchor configurations**. Selecting layers on validation, raw code-mean vectors scored **54/60 (90.0%)** on held-out Rust, both with and without the call; the raw Result: anchor scored **39/60 (65.0%)**. The newly downloaded JSON is byte-for-byte identical to the earlier corrected baseline, so the plotted raw curves did not change. An older comparison used a damaged local activation download and understated raw performance; the trained heads used the intact Modal data. The damaged local bundle still needs replacement.

## Dataset and model

The selected corpus has **100 coding tasks** and **1,600 programs**. Each task has two algorithms that satisfy the same input/output contract; each algorithm has an A and B control-flow variant in **Python, JavaScript, C++, and Rust**. That is 2 algorithms × 2 implementations × 4 languages = **16 programs per task**, or **8 per algorithm**. For example, the duplicate-detection task pairs a pairwise comparison algorithm with sorting followed by an adjacent comparison. The tasks span arrays, strings, searching, counting, and related computations.

**Controls against easy grouping.** The generation prompts omitted algorithm labels and meaningful argument names. Instead, argument and local names were drawn from separate banks of meaningless nine-letter strings, such as `qmivuvlkc` and `kbaxvgqed`. An audit of the selected records found no overlap in recorded user-defined names among the 16 programs within a task; all 15,736 recorded non-built-in identifier instances have nine letters. The function name is deliberately **not** randomized: every program uses the same neutral `solve`, so that word cannot distinguish either algorithm. The activation prompts contain the program and, in the call condition, its call—not the task description, algorithm label, complexity annotation, or dataset metadata. Thus two same-algorithm programs do not get to match merely by sharing revealing variable names or a written algorithm label.

Each task has eight distinct call inputs, one per language/implementation slot. The two algorithms receive **the same input in the corresponding slot**, while positive examples across slots use different inputs. In the test, the hard-negative support programs also solve **the same task**, with the same input/output contract and the same set of languages as positive support. Task wording, signature, language membership, and a repeated call input therefore cannot by themselves separate the two candidate algorithms. A/B variants were curated to vary control flow, and cross-language positives vary syntax substantially. These controls do **not** equalize source length, operators, library calls, or other algorithm-correlated surface patterns.

The program records carry example-level validation, supplemented by targeted oracle checks; their correctness is **not proven for every possible input**.

The model is **google/gemma-4-12B**, revision **{run['model_revision']}**, run unquantized in BF16. The extracted residual stream has width **3,840**. This is the base checkpoint: the prompt is a plain completion with an instruction prefix and a final **Result:** cue, not a native chat template. Extraction was teacher-forced prefill; it did not generate an answer.

### One task, several realizations

Task {example['task_id']} asks: *{example['description']}* The first three snippets implement the same pairwise scan with different syntax and control flow. The fourth solves the same task by sorting a copy first, so it is a hard negative for the pairwise group.

{snippets}

The full pairwise positive set contains Python A/B, JavaScript A/B, C++ A/B, and Rust A/B. One matched call slot is Python A with **solve([3, 1, 3])**; another is Rust A with **solve(&[4, 2, 4]);**. These inputs differ between slots but are reused for the sorting algorithm within each slot. The calls illustrate the dataset structure; this example task belongs to validation, not the held-out test tasks.

## Activations and anchors

The extraction saved the output of every main decoder block from **layer 5 through 48**, before the final model normalization. Each record has two prompt conditions: code alone, or code followed by one function call. The native Gemma tokenizer determined all token positions.

Four anchors were saved: **output_query**, the token covering the colon in Result:; **return_end**, the last token of the outer function's final return expression; **code_end**, the final non-whitespace code token; and **code_mean**, the mean over non-whitespace model tokens overlapping the source code. This probe experiment used only three condition/anchor pairs: **code-only/code-mean**, **code-plus-call/code-mean**, and **code-plus-call/output-query**. Return-end and code-end were available but were not trained here.

The code-mean token positions precede the optional call. In a causal decoder, they cannot contain information from that later call. The two code-mean conditions are therefore closely related measurements, not independent evidence of call-conditioned reasoning. In the canonical data at layer 24, **{raw['code_mean_condition_comparison']['exact_fraction']:.1%}** of paired code-mean vectors are exactly equal, and their mean absolute coordinate difference is **{raw['code_mean_condition_comparison']['mean_absolute_difference']:.4f}**.

## Probe objective and training

Each head is a **linear matrix without bias**. It maps the 3,840-dimensional activation to either **128 or 256 dimensions**. The bottleneck asks whether a compact linear readout can retain the algorithm distinction and discard some unrelated variation. It does not, by itself, prove the head found a semantic circuit. There are **491,520** trainable values in a 128D head and **983,040** in a 256D head.

Both input activations and projected vectors are L2-normalized. For every query in a training batch, the other **5** programs of the same task and algorithm are positives. The **6** programs of the same task using the other algorithm are hard negatives. The **84** programs from the other seven tasks are soft negatives. Rust is held out, so each training algorithm contributes **6**, rather than all eight, realizations: three languages × A/B.

<pre><code>u_i = h_i / ||h_i||
z_i = (u_i W) / ||u_i W||
score(i,j) = dot(z_i, z_j) / 0.07

P_i = sum over 5 positives of exp(score(i,j))
H_i = mean over 6 hard negatives of exp(score(i,j))
S_i = mean over 84 soft negatives of exp(score(i,j))

loss_i = log(P_i + H_i + S_i) - log(P_i)</code></pre>

The implemented loss averages **loss_i** over the 96 queries in the batch, then sums independent head losses for batched optimization. Hard and soft terms each have weight **1.0**. The positive term is a **sum**, whereas each negative pool is a **mean**; this gives the two negative pools similar overall scale despite their different sizes. Because the five positive terms are summed, this is not a standard per-positive InfoNCE loss. No orthogonality, norm, or other learned preprocessing penalty was used.

Tasks were shuffled with seed **1729** and split **70 training / 15 validation / 15 test** by task. Rust was excluded from fitting and validation. Every step sampled **8 of the 70 training tasks**, then included every Python, JavaScript, and C++ implementation of both algorithms for those tasks: 8 × 2 × 3 × 2 = **96 programs**. This uses **840 distinct training programs** over repeated batches.

Every head began with an **orthogonally initialized 3,840 × 128 or 3,840 × 256 matrix**. Optimization used **Adam, learning rate 0.001, 400 steps**, and temperature **0.07**. The code checked validation every **25 steps** and retained each head's checkpoint with the highest validation accuracy, breaking ties by positive-minus-hard similarity. Heads were vectorized in groups of at most **100**.

The sweep is **34 layers (15–48) × 3 condition/anchor pairs × 2 output widths = 204 trained heads**. Each width has 102 heads, executed in GPU groups of 100 and 2. The model itself was frozen throughout.

## Validation and test rule

Validation used the **15 validation tasks** and queries in Python, JavaScript, and C++. For each query, support came from the other two training languages: **4 same-algorithm** and **4 other-algorithm** programs. There were **180 validation queries** per head. Validation selected checkpoints and, for the comparisons below, the reported layer separately for each method.

The test used **15 entirely unseen tasks**. For each task, the **4 Rust programs**—two algorithms × A/B—became queries, giving **60 queries** total. For a Rust query, the score for each candidate algorithm is the average cosine similarity to its **6 Python/JavaScript/C++ programs** from the same task. A query is correct when the mean similarity to its own algorithm is **strictly greater** than the mean similarity to the other algorithm; ties are wrong. For example, means of 0.72 to six pairwise-scan programs and 0.54 to six sorting programs would count as correct for a Rust pairwise-scan query. These numbers are illustrative.

The exact held-out test tasks are: {test_tasks}.

The test supplies the task's two labeled candidate groups as support. It measures **within-task algorithm discrimination across languages**; it does not ask the head to retrieve the task from 100 candidates. A random choice between the two algorithms would score about **50%**.

## Results

The raw baseline L2-normalizes the original 3,840D activations and applies the **same scoring rule**. It selects its own best layer using validation. The heads select their own layer and checkpoint using validation. Every percentage below is the score on the held-out Rust test.

| Condition / anchor | Raw baseline: layer · test | 128D head: layer · test | 256D head: layer · test |
| --- | ---: | ---: | ---: |
{chr(10).join(table)}

For code-only/code-mean, the raw baseline correctly ranks **54/60** Rust queries; the 128D and 256D heads rank **55/60** and **57/60**. For code-plus-call/code-mean, the counts are **54/60**, **55/60**, and **58/60**. The output-query baseline scores **39/60**, versus **50/60** at 128D and **45/60** at 256D.

![Held-out test accuracy across layers](figures/accuracy.svg)

*Figure 1. Every measured layer from 15 to 48. Dots mark each method's validation-selected layer. The dashed line is the 50% two-way reference. Lines join layer-wise scores; they are not time trajectories.*

![Difference in similarity to positive and hard-negative supports](figures/margin.svg)

*Figure 2. Mean cosine to same-algorithm support minus mean cosine to other-algorithm support. Above zero means the desired ranking on average. Raw-vector margins are small even where raw accuracy is high; the projection expands the gap.*

![Validation-selected comparison](figures/selected.svg)

*Figure 3. Validation-selected layer for each method. Raw and trained methods may select different layers. The same 60 Rust queries are used in every comparison.*

![Heatmap of all trained heads](figures/heatmap.svg)

*Figure 4. Six probe families across 34 layers. The dashed column is layer 24; middle layers tend to score higher than the deepest layers. Each cell is one trained head's test accuracy.*

![Validation against held-out test](figures/generalization.svg)

*Figure 5. Each point is one of the 204 trained heads. Horizontal position is validation accuracy in the three training languages; vertical position is test accuracy in Rust on unseen tasks. The diagonal indicates equal accuracy.*

### Interpretation

Code-mean activations carry a strong algorithm distinction **before training**: their best raw baseline reaches **90.0%** on this test. The compact linear heads improve this to **91.7–96.7%**, depending on condition and width. This is evidence that algorithm-related information is readable across these languages and held-out tasks. The improvement over a strong raw baseline is more modest than an earlier, invalid local-baseline comparison suggested.

The output-query anchor is weaker for this objective: **65.0% raw**, **83.3% with 128D**, and **75.0% with 256D** at validation-selected layers. The 256D head helps code-mean more than 128D, but does not help output-query here. Stronger scores around layers **23–29**, followed by deterioration in late layers, suggest a useful middle-layer readout rather than a monotonic increase toward the final block.

### Limits on the claim

1. The test contains **15 independent tasks**. Its 60 Rust queries share tasks and supports, so they are not 60 independent replications. We need task-level uncertainty and repeated task splits.
2. The probe may exploit **code length, operators, keywords, library calls, or algorithm-specific syntax**. Disjoint meaningless identifiers, matched within-task candidates, and cross-language testing remove several easy cues, but they do not remove these remaining ones. The two algorithms often have different complexity and code structure.
3. Each head has many more parameters than independent training tasks. A 256D head has **983,040 weights** but is fitted from **70 task labels** and 840 distinct training programs. High held-out accuracy helps, yet this remains a small-data readout experiment.
4. The A/B labels and the two-algorithm distinction rely on curated code and example-level/targeted validation. Some pairs could be too similar or have correctness gaps on unseen inputs.
5. This is a **conditional two-way test** with the task's candidate groups supplied. It does not show that an unknown task or algorithm can be retrieved from a broad pool, nor that the feature causes model behavior.
6. The run saved aggregate metrics per head, **not the learned matrices or per-query scores**. That prevents retrospective error analysis, task-level confidence intervals for trained heads, and causal intervention with these exact fitted heads.
7. Code-only and code-plus-call code-mean pool a prefix before the call. Their agreement mostly reflects shared code tokens and causal position; it is not two independent demonstrations of call-conditioned algorithm understanding.
8. The initial local activation download was corrupted. The canonical Modal volume passed the raw-baseline nonzero audit for all 102 layer/condition/anchor combinations, but the local copy must be replaced and verified by checksums before further local analyses.
9. The custom loss makes the positive pool five times larger than either negative pool when all pairwise scores are equal. It may therefore create less discriminative pressure than a conventional per-positive contrastive loss. This should be ablated before attributing the gains to the intended training signal.

## Next experiments

1. **Lock down the data:** verify hashes and nonzero norms after download, replace the damaged local copy, and store the fitted matrices plus per-query scores in the next probe run.
2. **Measure uncertainty:** bootstrap by task and repeat task splits and random seeds. Rotate the entirely held-out language among Python, JavaScript, C++, and Rust.
3. **Test shortcuts:** add length-only, untrained random-projection, and shuffled-algorithm-label controls; then match or stratify hard negatives by length, operators, and surface structure. Keep the same task-held-out evaluation.
4. **Broaden the corpus:** grow beyond 100 independently authored tasks, add more algorithms per task and languages with different syntax, and check A/B diversity and semantic correctness with stronger tests. Preserve matched inputs across algorithms.
5. **Raise the bar:** test retrieval among many candidate algorithms or entirely new task families. Once a readout transfers, use stored head directions for ablation or activation patching and measure whether behavior changes as predicted.

## Provenance

The training code is [gemma_pairwise.py](../../probes/gemma_pairwise.py). The selected task contracts are [tasks.json](../../data/tasks.json). This report includes snapshots of [trained results](trained.jsonl), [freshly rerun raw baseline](raw_baseline.json), and [run summary](run_summary.json). The [fresh Modal baseline run](https://modal.com/apps/d4js2468/main/ap-Va0H6zFzj3eqzAOWEX81Jh) completed successfully. The canonical activation dataset key is **{run['dataset_key']}** and the held-out language is **{run['heldout_language']}**.
"""
    integrity = ROOT / "results" / "migration" / "activation_integrity.json"
    if integrity.exists() and json.loads(integrity.read_text()).get("status") == "passed":
        markdown = "> **Migration update, 16 October 2026:** the algorithmic-space activation copy was hash-verified against Modal; 11 damaged Gemma shards were replaced. Earlier local-bundle warnings below describe the source repository's historical copy. See [migration verification](../migration/verification.md).\n\n" + markdown
    (output / "status_update.md").write_text(markdown)
    body = MarkdownIt("commonmark", {"html": True}).enable("table").render(markdown)
    for name in ("accuracy", "margin", "selected", "heatmap", "generalization"):
        encoded = base64.b64encode((output / "figures" / f"{name}.svg").read_bytes()).decode()
        body = body.replace(f'src="figures/{name}.svg"', f'src="data:image/svg+xml;base64,{encoded}"')
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Algorithm identity across programming languages · Gemma 4 12B</title>
<style>
:root {{ color-scheme: light; --ink:#1A2C42; --muted:#53677C; --teal:#008F88; --indigo:#5B63D9; --line:#E2E8EE; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:#F5F7FA; color:var(--ink); font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
article {{ width:min(1050px,calc(100% - 34px)); margin:36px auto 72px; background:white; border:1px solid var(--line); border-radius:22px; box-shadow:0 22px 60px #1A2C4210; padding:48px clamp(22px,5vw,72px); }}
h1,h2,h3 {{ line-height:1.16; letter-spacing:-.035em; }} h1 {{ font-size:clamp(2.3rem,5vw,3.8rem); max-width:800px; margin:0 0 18px; }} h2 {{ font-size:1.75rem; margin:58px 0 20px; border-top:1px solid var(--line); padding-top:32px; }}
h3 {{ font-size:1.22rem; margin:34px 0 10px; }} p,li {{ max-width:82ch; }} article > p:first-of-type {{ color:var(--muted); font-size:1.13rem; }}
strong {{ color:#193751; }} a {{ color:var(--teal); text-decoration:none; border-bottom:1px solid #88C7C1; }} a:hover {{ border-bottom-color:var(--teal); }}
blockquote {{ margin:28px 0; padding:16px 22px; background:#FFF5EF; border-left:4px solid #D58462; border-radius:0 10px 10px 0; color:#68463B; }} blockquote p {{ margin:0; }}
table {{ border-collapse:collapse; width:100%; margin:24px 0; font-size:.94rem; }} th,td {{ padding:12px 13px; border-bottom:1px solid var(--line); text-align:left; }} th {{ background:#F3F7FA; font-weight:650; white-space:nowrap; }}
td:not(:first-child),th:not(:first-child) {{ text-align:right; }} tr:nth-child(even) td {{ background:#FAFBFD; }}
pre {{ white-space:pre-wrap; overflow-wrap:anywhere; background:#142337; color:#E7F1F5; border-radius:12px; padding:18px 20px; font-size:.84rem; line-height:1.5; overflow:auto; }} code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
img {{ display:block; max-width:100%; height:auto; margin:30px 0 8px; border:1px solid var(--line); border-radius:14px; background:#F7F9FC; }}
img + em, p:has(img) + p em {{ color:var(--muted); font-size:.91rem; }} li {{ padding-left:3px; margin:9px 0; }}
@media(max-width:700px) {{ article {{ padding:27px 18px; margin:14px auto 36px; }} table {{ display:block; overflow-x:auto; white-space:nowrap; }} }}
</style></head><body><article>{body}</article></body></html>"""
    (output / "report.html").write_text(page)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    grouped, raw, run = load(args.journal, args.baseline, args.summary)
    args.output.mkdir(parents=True, exist_ok=True)
    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)
    for source, filename in ((args.journal, "trained.jsonl"), (args.baseline, "raw_baseline.json"), (args.summary, "run_summary.json")):
        if source.resolve() != (args.output / filename).resolve():
            shutil.copyfile(source, args.output / filename)
    curves(grouped, "hard_negative_accuracy", figures / "accuracy.svg")
    curves(grouped, "mean_positive_minus_hard_similarity", figures / "margin.svg")
    selected_chart(grouped, figures / "selected.svg")
    heatmap(grouped, figures / "heatmap.svg")
    gap_chart(grouped, figures / "generalization.svg")
    write_text(grouped, raw, run, args.output)
    print(args.output / "report.html")


if __name__ == "__main__":
    main()
