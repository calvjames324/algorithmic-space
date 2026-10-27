from analysis.retrieval import evaluator, evaluate

import argparse
import gzip
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh


MODELS = ("gemma_4_12b", "granite_4_1_8b", "ministral_3_8b", "qwen_3_5_9b")
CONDITIONS = ("code_only", "code_call")
ANCHORS = ("output_query", "return_end", "code_end", "code_mean")
LANGUAGES = ("python", "javascript", "cpp", "rust")
CONTRASTS = (0.0, 0.25, 1.0, 4.0)
DIMENSIONS = (8, 16, 32, 48)
SEED = 1729


def catalog(root):
    source = root / "data" / "tasks.json"
    tasks = json.loads(source.read_text())["tasks"]
    return {
        task["task_id"]: tuple(
            [field.split(":", 1)[-1].strip() for field in task["input_types"]]
            + [task["output_type"]]
        )
        for task in tasks
    }


def partition(signatures):
    generator = random.Random(1729)
    buckets = defaultdict(list)
    for task_id in sorted(signatures):
        buckets[signatures[task_id]].append(task_id)
    held_out = []
    for bucket in buckets.values():
        generator.shuffle(bucket)
        held_out.extend(bucket[:3] if len(bucket) >= 4 else bucket[:2] if len(bucket) == 3 else [])
    assert len(held_out) == 20
    remaining = [task_id for task_id in sorted(signatures) if task_id not in held_out]
    buckets = defaultdict(list)
    for task_id in remaining:
        buckets[signatures[task_id]].append(task_id)
    validation = [task_id for bucket in buckets.values() if len(bucket) == 2 for task_id in bucket]
    train = [task_id for task_id in remaining if task_id not in validation]
    assert (len(train), len(validation), len(held_out)) == (60, 20, 20)
    return {"train": train, "validation": validation, "test": held_out}


def discover(activation_root, model):
    paths = sorted(activation_root.glob(f"*/models/{model}/*/manifest.json"))
    if not paths:
        paths = sorted(activation_root.glob(f"*/{model}/*/manifest.json"))
    manifests = [(path, json.loads(path.read_text())) for path in paths]
    chosen = [pair for pair in manifests if pair[1].get("selected_records") in (400, 800)]
    assert len(chosen) == 3, (model, [str(path) for path, _ in chosen])
    assert sum(item[1]["selected_records"] for item in chosen) == 1600
    reference = chosen[0][1]
    for _, item in chosen:
        for key in ("model_id", "model_revision", "layers", "anchors", "conditions", "hidden_size"):
            assert item[key] == reference[key], (model, key)
    shards = sorted(path for manifest, _ in chosen for path in manifest.parent.glob("*.safetensors"))
    assert shards
    return shards, reference


def metadata(shards):
    rows = []
    for path in shards:
        with gzip.open(path.with_suffix(".jsonl.gz"), "rt") as stream:
            entries = [json.loads(line) for line in stream]
        chosen = [entry for entry in entries if entry["condition"] == "code_only"]
        assert len(entries) == 2 * len(chosen)
        assert [entry["row"] for entry in chosen] == list(range(len(chosen)))
        rows.extend({key: entry[key] for key in ("program_id", "task_id", "language", "algorithm_id", "implementation_id")} for entry in chosen)
    assert len(rows) == len({entry["program_id"] for entry in rows}) == 1600
    return rows


def activations(shards, layer_index, cache=None):
    blocks = []
    if cache is None:
        for path in shards:
            with safe_open(path, framework="pt", device="cpu") as stream:
                block = stream.get_slice("activations")[:, :, :, layer_index, :]
            blocks.append(block.float().numpy())
    else:
        blocks = [block[:, :, :, layer_index, :].float().numpy() for block in cache]
    vectors = np.concatenate(blocks)
    assert vectors.shape[0:3] == (1600, 2, 4)
    assert np.isfinite(vectors).all()
    assert (np.linalg.norm(vectors, axis=-1) > 0).all()
    return vectors


def prepare(vectors, rows, groups):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.ascontiguousarray(vectors / norms, dtype=np.float32)
    train = np.array([index for index, row in enumerate(rows) if row["task_id"] in groups["train"]])
    for language in LANGUAGES:
        all_rows = [index for index, row in enumerate(rows) if row["language"] == language]
        train_rows = [index for index in train if rows[index]["language"] == language]
        vectors[all_rows] -= vectors[train_rows].mean(axis=0)
    vectors -= vectors[train].mean(axis=0)
    means = []
    residuals = []
    for task_id in groups["train"]:
        indices = [index for index, row in enumerate(rows) if row["task_id"] == task_id]
        assert len(indices) == 16
        center = vectors[indices].mean(axis=0)
        means.append(center)
        residuals.append(vectors[indices] - center)
    means = np.ascontiguousarray(np.stack(means) - np.mean(means, axis=0), dtype=np.float32)
    residuals = np.ascontiguousarray(np.concatenate(residuals), dtype=np.float32)
    scale = float((means * means).sum() / 59 / ((residuals * residuals).sum() / 900))
    return vectors, means, residuals, scale


def basis(means, residuals, alpha, scale, maxiter=None):
    width = means.shape[1]

    def multiply(vector):
        return means.T @ (means @ vector) / 59 - alpha * scale * residuals.T @ (residuals @ vector) / 900

    operator = LinearOperator((width, width), matvec=multiply, dtype=np.float32)
    try:
        values, directions = eigsh(
            operator, k=max(DIMENSIONS), which="LA", tol=1e-3, ncv=112,
            maxiter=maxiter, v0=np.ones(width, dtype=np.float32) if maxiter else None,
        )
    except ArpackNoConvergence as error:
        if not maxiter or len(error.eigenvalues) < min(DIMENSIONS):
            raise
        values, directions = error.eigenvalues, error.eigenvectors
    order = np.argsort(values)[::-1]
    return values[order], np.ascontiguousarray(directions[:, order], dtype=np.float32)






def analyse(root, activation_root, output, model, cache_shards, first_layer, last_layer, eigen_maxiter):
    shards, manifest = discover(activation_root, model)
    rows = metadata(shards)
    signatures = catalog(root)
    groups = partition(signatures)
    validation = evaluator(rows, groups["validation"], signatures)
    test = evaluator(rows, groups["test"], signatures)
    journal = output / f"{model}.jsonl"
    finished = {item["layer"]: item for item in (json.loads(line) for line in journal.read_text().splitlines())} if journal.exists() else {}
    valid = {
        layer: record for layer, record in finished.items()
        if not all(record["conditions"]["code_call"][anchor] == record["conditions"]["code_only"][anchor] for anchor in ANCHORS[1:])
    }
    if len(valid) != len(finished):
        print(json.dumps({"model": model, "discarded_redundant_checkpoints": sorted(set(finished) - set(valid))}), flush=True)
        journal.write_text("".join(json.dumps(record, separators=(",", ":")) + "\n" for record in valid.values()))
        finished = valid
    cache = None
    if cache_shards:
        cache = []
        for path in shards:
            with safe_open(path, framework="pt", device="cpu") as stream:
                cache.append(stream.get_tensor("activations"))
        print(json.dumps({"model": model, "cached_shards": len(cache)}), flush=True)
    for layer_index, layer in enumerate(manifest["layers"]):
        if first_layer and not first_layer <= layer <= last_layer:
            continue
        if layer in finished:
            continue
        block = activations(shards, layer_index, cache)
        record = {"layer": layer, "conditions": {}}
        for condition_index, condition in enumerate(CONDITIONS):
            record["conditions"][condition] = {}
            for anchor_index, anchor in enumerate(ANCHORS):
                vectors, means, residuals, scale = prepare(block[:, condition_index, anchor_index], rows, groups)
                baseline = evaluate(vectors, validation)
                configurations = []
                for alpha in CONTRASTS:
                    values, directions = basis(means, residuals, alpha, scale, eigen_maxiter or None)
                    for width in DIMENSIONS:
                        if width > len(values) or values[width - 1] <= 0:
                            continue
                        projection = vectors @ directions[:, :width]
                        score = evaluate(projection, validation)
                        configurations.append({"alpha": alpha, "dimensions": width, "validation": score})
                record["conditions"][condition][anchor] = {"raw_validation": baseline, "configurations": configurations, "scale": scale}
        with journal.open("a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        finished[layer] = record
        print(json.dumps({"model": model, "layer": layer, "completed": len(finished), "total": len(manifest["layers"])}), flush=True)
    if len(finished) != len(manifest["layers"]):
        return {"model": model, "partial": True, "completed_layers": sorted(finished)}
    selections = {}
    for condition in CONDITIONS:
        selections[condition] = {}
        for anchor in ANCHORS:
            raw = max(finished.values(), key=lambda item: (item["conditions"][condition][anchor]["raw_validation"]["type_matched_top1"], item["conditions"][condition][anchor]["raw_validation"]["top1"]))
            scored = [(record, option) for record in finished.values() for option in record["conditions"][condition][anchor]["configurations"]]
            chosen, option = max(scored, key=lambda pair: (pair[1]["validation"]["type_matched_top1"], pair[1]["validation"]["top1"], -pair[1]["dimensions"]))
            selected = {"raw": {"layer": raw["layer"], "validation": raw["conditions"][condition][anchor]["raw_validation"]}, "cpca": {"layer": chosen["layer"], **option}}
            for method in ("raw", "cpca"):
                layer = selected[method]["layer"]
                block = activations(shards, manifest["layers"].index(layer), cache)
                vectors, means, residuals, scale = prepare(block[:, CONDITIONS.index(condition), ANCHORS.index(anchor)], rows, groups)
                if method == "cpca":
                    _, directions = basis(means, residuals, option["alpha"], scale, eigen_maxiter or None)
                    vectors = vectors @ directions[:, : option["dimensions"]]
                selected[method]["test"] = evaluate(vectors, test)
                if method == "cpca":
                    selected[method]["raw_same_layer_test"] = evaluate(prepare(block[:, CONDITIONS.index(condition), ANCHORS.index(anchor)], rows, groups)[0], test)
            selections[condition][anchor] = selected
    return {"model": model, "model_id": manifest["model_id"], "layers": manifest["layers"], "anchors": ANCHORS, "conditions": CONDITIONS, "split": groups, "preprocessing": "L2-normalize each vector, subtract training-only language mean and global mean", "contrast": "between-task covariance of 60 training task means minus alpha times within-task covariance, with alpha scaled by trace ratio", "dimensions": DIMENSIONS, "alphas": CONTRASTS, "selection": "maximize exact-type validation top1, break ties using unrestricted top1 and lower dimension; test only after selection", "retrieval": "20-way task retrieval with other-three-language opposite-algorithm six-program prototypes", "results": selections}


def main():
    parser = argparse.ArgumentParser()
    source = Path(__file__).resolve()
    parser.add_argument("--root", type=Path, default=source.parents[1] if len(source.parents) > 3 else Path("/workspace"))
    parser.add_argument("--activations", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--cache-shards", action="store_true")
    parser.add_argument("--first-layer", type=int, default=0)
    parser.add_argument("--last-layer", type=int, default=0)
    parser.add_argument("--eigen-maxiter", type=int, default=0)
    arguments = parser.parse_args()
    if bool(arguments.first_layer) != bool(arguments.last_layer) or (arguments.first_layer and arguments.first_layer > arguments.last_layer):
        parser.error("Specify both first and last layer in increasing order")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    output = arguments.output or arguments.root / "results" / "task_cpca"
    activation_root = arguments.activations or arguments.root / "activations"
    output.mkdir(parents=True, exist_ok=True)
    for model in arguments.models:
        result = analyse(arguments.root, activation_root, output, model, arguments.cache_shards, arguments.first_layer, arguments.last_layer, arguments.eigen_maxiter)
        target = output / f"{model}.json"
        target.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"model": model, "summary": str(target)}), flush=True)


def contrast_basis(vectors, tasks, alpha, dimensions):
    import numpy as np
    from scipy.sparse.linalg import LinearOperator, eigsh

    sample = vectors[tasks]
    means = sample.mean(axis=3)
    foreground = (means[:, 0] - means[:, 1]).reshape(-1, sample.shape[-1]).astype(np.float32)
    language = (means - means.mean(axis=2, keepdims=True)).reshape(-1, sample.shape[-1])
    variant = (sample[..., 0, :] - sample[..., 1, :]).reshape(-1, sample.shape[-1])
    background = np.concatenate((language, variant)).astype(np.float32)
    foreground /= np.linalg.norm(foreground)
    background /= np.linalg.norm(background)
    width = foreground.shape[1]

    def multiply(vector):
        return foreground.T @ (foreground @ vector) - alpha * background.T @ (background @ vector)

    operator = LinearOperator((width, width), matvec=multiply, dtype=np.float32)
    initial = np.random.default_rng(SEED).standard_normal(width).astype(np.float32)
    values, basis = eigsh(operator, k=dimensions, which="LA", tol=0.003, maxiter=600, v0=initial)
    order = np.argsort(values)[::-1]
    return basis[:, order].astype(np.float32), values[order].tolist()



if __name__ == "__main__":
    main()
