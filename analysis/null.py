import argparse
import json
from pathlib import Path

import numpy as np

from analysis.cpca import ANCHORS, MODELS, activations, basis, catalog, discover, evaluate, evaluator, metadata, partition, prepare


def shuffled_moments(vectors, rows, tasks, seed):
    lookup = {}
    for task in tasks:
        algorithms = sorted({row["algorithm_id"] for row in rows if row["task_id"] == task})
        for index, row in enumerate(rows):
            if row["task_id"] == task:
                slot = algorithms.index(row["algorithm_id"])
                lookup[(task, row["language"], slot, row["implementation_id"])] = index
    columns = []
    for language in ("python", "javascript", "cpp", "rust"):
        for slot in (0, 1):
            for implementation in ("A", "B"):
                columns.append([lookup[(task, language, slot, implementation)] for task in tasks])
    generator = np.random.default_rng(seed)
    groups = np.stack([generator.permutation(column) for column in columns], axis=1)
    centers = vectors[groups].mean(axis=1)
    residuals = np.ascontiguousarray((vectors[groups] - centers[:, None, :]).reshape(960, -1), dtype=np.float32)
    means = np.ascontiguousarray(centers - centers.mean(axis=0), dtype=np.float32)
    scale = float((means * means).sum() / 59 / ((residuals * residuals).sum() / 900))
    return means, residuals, scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    signatures = catalog(args.root)
    groups = partition(signatures)
    for model in args.models:
        summary = json.loads((args.results / f"{model}.json").read_text())
        shards, manifest = discover(args.root / "activations", model)
        rows = metadata(shards)
        test = evaluator(rows, groups["test"], signatures)
        output = {}
        cache = {}
        for anchor in ANCHORS:
            selected = summary["results"]["code_only"][anchor]["cpca"]
            layer = selected["layer"]
            if layer not in cache:
                cache[layer] = activations(shards, manifest["layers"].index(layer))
            vectors, means, residuals, scale = prepare(cache[layer][:, 0, ANCHORS.index(anchor)], rows, groups)
            width = selected["dimensions"]
            alpha = selected["alpha"]
            _, principal = basis(means, residuals, 0.0, scale)
            centroid_pca = evaluate(vectors @ principal[:, :width], test)
            shuffled = []
            for seed in range(args.seeds):
                fake_means, fake_residuals, fake_scale = shuffled_moments(vectors, rows, groups["train"], 8811 + seed)
                _, directions = basis(fake_means, fake_residuals, alpha, fake_scale)
                shuffled.append(evaluate(vectors @ directions[:, :width], test))
            output[anchor] = {"layer": layer, "alpha": alpha, "dimensions": width, "real": selected["test"], "task_mean_pca": centroid_pca, "shuffled_task_labels": shuffled}
            print(json.dumps({"model": model, "anchor": anchor, "real_top1": selected["test"]["top1"], "shuffled_top1_mean": float(np.mean([item["top1"] for item in shuffled]))}), flush=True)
        (args.results / f"{model}_null.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
