import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODELS = ("gemma_4_12b", "granite_4_1_8b", "ministral_3_8b", "qwen_3_5_9b")
CONDITIONS = ("code_only", "code_call")
ANCHORS = ("output_query", "return_end", "code_end", "code_mean")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    arguments = parser.parse_args()
    results = {model: json.loads((arguments.results / f"{model}.json").read_text()) for model in MODELS}
    columns = [(condition, anchor) for condition in CONDITIONS for anchor in ANCHORS]
    labels = [f"{condition.replace('code_', '')}\n{anchor.replace('_', ' ')}" for condition, anchor in columns]
    for metric, title in (("top1", "20-way task retrieval"), ("type_matched_top1", "Exact-type task retrieval")):
        fig, axes = plt.subplots(4, 1, figsize=(15, 14), sharex=True, layout="constrained")
        for axis, model in zip(axes, MODELS):
            pairs = [results[model]["results"][condition][anchor] for condition, anchor in columns]
            raw = np.array([pair["raw"]["test"][metric] for pair in pairs])
            projected = np.array([pair["cpca"]["test"][metric] for pair in pairs])
            x = np.arange(len(columns))
            axis.bar(x - 0.18, raw, width=0.36, label="Raw centered", color="#68778d")
            axis.bar(x + 0.18, projected, width=0.36, label="cPCA", color="#286a88")
            axis.set_ylim(0, 1)
            axis.set_ylabel(model.replace("_", " "))
            axis.grid(axis="y", alpha=0.2)
            axis.axhline(0.05 if metric == "top1" else 0.4, color="#a54e4e", linestyle="--", linewidth=1)
            for index, (left, right) in enumerate(zip(raw, projected)):
                axis.text(index, max(left, right) + 0.025, f"{(right - left) * 100:+.1f}", ha="center", fontsize=8)
        axes[0].legend(loc="upper left", ncol=2)
        axes[-1].set_xticks(np.arange(len(columns)), labels)
        fig.suptitle(f"{title}: held-out tasks, validation-selected settings (delta in points)")
        target = arguments.results / f"{metric}.png"
        fig.savefig(target, dpi=160)
        plt.close(fig)
        print(target)
    controls = {model: json.loads((arguments.results / f"{model}_null.json").read_text())["code_mean"] for model in MODELS}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for axis, metric, title in zip(axes, ("top1", "type_matched_top1"), ("20-way", "Exact-type")):
        methods = ("Raw centered", "Task-mean PCA", "Shuffled labels", "Real cPCA")
        matrix = np.array([[results[model]["results"]["code_only"]["code_mean"]["raw"]["test"][metric], controls[model]["task_mean_pca"][metric], np.mean([item[metric] for item in controls[model]["shuffled_task_labels"]]), controls[model]["real"][metric]] for model in MODELS])
        x = np.arange(len(MODELS))
        for index, (method, color) in enumerate(zip(methods, ("#68778d", "#a4a4a4", "#c09065", "#286a88"))):
            axis.bar(x + (index - 1.5) * 0.18, matrix[:, index], width=0.17, color=color, label=method)
        axis.axhline(0.05 if metric == "top1" else 0.4, color="#a54e4e", linestyle="--", linewidth=1)
        axis.set_xticks(x, [model.replace("_", " ") for model in MODELS], rotation=20)
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(ncol=2, loc="upper left")
    fig.suptitle("Code-only mean-pool anchor: held-out retrieval and training-label control")
    target = arguments.results / "code_mean_controls.png"
    fig.savefig(target, dpi=160)
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
