import argparse
import json
from pathlib import Path

import numpy as np

from analysis.cpca import ANCHORS, MODELS, activations, basis, catalog, discover, evaluator, metadata, partition, prepare


def accuracy_by_task(vectors, rows, setup, tasks):
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    hits = {metric: {task: [] for task in tasks} for metric in ("top1", "type_matched_top1")}
    for queries, supports, truth in setup[0]:
        prototypes = vectors[supports].mean(axis=1)
        prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
        scores = vectors[queries] @ prototypes.T
        better = scores > scores[np.arange(len(queries)), truth][:, None]
        correct = {"top1": ~np.any(better, axis=1), "type_matched_top1": ~np.any(better & setup[1][truth], axis=1)}
        for metric, outcomes in correct.items():
            for query, result in zip(queries, outcomes):
                hits[metric][rows[query]["task_id"]].append(float(result))
    assert all(len(hits[metric][task]) == 16 for metric in hits for task in tasks)
    return {metric: np.array([np.mean(hits[metric][task]) for task in tasks]) for metric in hits}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--anchor", choices=ANCHORS, default="code_mean")
    args = parser.parse_args()
    signatures = catalog(args.root)
    groups = partition(signatures)
    for model in args.models:
        summary = json.loads((args.results / f"{model}.json").read_text())
        selection = summary["results"]["code_only"][args.anchor]
        shards, manifest = discover(args.root / "activations", model)
        rows = metadata(shards)
        setup = evaluator(rows, groups["test"], signatures)
        vectors = {}
        for method in ("raw", "cpca"):
            choice = selection[method]
            block = activations(shards, manifest["layers"].index(choice["layer"]))
            matrix, means, residuals, scale = prepare(block[:, 0, ANCHORS.index(args.anchor)], rows, groups)
            if method == "cpca":
                _, directions = basis(means, residuals, choice["alpha"], scale)
                matrix = matrix @ directions[:, :choice["dimensions"]]
            vectors[method] = accuracy_by_task(matrix, rows, setup, groups["test"])
        result = {"model": model, "anchor": args.anchor, "condition": "code_only", "test_tasks": len(groups["test"])}
        generator = np.random.default_rng(42)
        draws = generator.integers(0, len(groups["test"]), (10000, len(groups["test"])))
        for metric in ("top1", "type_matched_top1"):
            differences = vectors["cpca"][metric] - vectors["raw"][metric]
            result[metric] = {"raw": float(vectors["raw"][metric].mean()), "cpca": float(vectors["cpca"][metric].mean()), "difference": float(differences.mean()), "bootstrap_95_percentile": np.quantile(differences[draws].mean(axis=1), [0.025, 0.975]).tolist(), "improved_tasks": int((differences > 0).sum()), "worsened_tasks": int((differences < 0).sum())}
        (args.results / f"{model}_{args.anchor}_bootstrap.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
