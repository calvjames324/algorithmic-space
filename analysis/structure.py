from analysis.cosine import normalize, contrast
from analysis.cka import cka_gram
from analysis.rsa import rsa_ranks
from analysis.cpca import contrast_basis as directions
from analysis.pca import algorithm_basis
from analysis.retrieval import algorithm_choice as retrieval

import gzip
import json
import os
import random
from pathlib import Path

import modal


os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

MODELS = {
    "gemma_4_12b": "c996defb0fd44c01",
    "granite_4_1_8b": "6ae2285b805b49ad",
    "ministral_3_8b": "6ae2285b805b49ad",
}
LANGUAGES = ("python", "javascript", "cpp", "rust")
PAIRS = tuple((left, right) for left in range(4) for right in range(left + 1, 4))
PERMUTATIONS = 64
DIMENSIONS = 16
SEED = 1729

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy==2.1.3", "scipy==1.15.2", "torch==2.6.0", "safetensors==0.5.3"
)
image = image.add_local_python_source("analysis")
volume = modal.Volume.from_name("code-representations")
app = modal.App("algorithm-structure-three-models")


def discover(model, activation_root="/outputs"):
    from safetensors import safe_open

    root = Path(activation_root) / MODELS[model] / "models" / model
    if not root.exists():
        root = Path(activation_root) / MODELS[model] / model
    manifests = [(path, json.loads(path.read_text())) for path in sorted(root.glob("*/manifest.json"))]
    manifests = [(path, item) for path, item in manifests if item.get("selected_records") in (400, 800, 1600)]
    if sum(item["selected_records"] for _, item in manifests) != 1600:
        raise ValueError(f"Incomplete dataset for {model}")
    reference = manifests[0][1]
    for _, item in manifests:
        for field in ("model_id", "model_revision", "layers", "anchors", "conditions", "hidden_size"):
            if item[field] != reference[field]:
                raise ValueError(f"Inconsistent {field} for {model}")
    shards = []
    rows = []
    for manifest, _ in manifests:
        for path in sorted(manifest.parent.glob("*.safetensors")):
            with gzip.open(path.with_suffix(".jsonl.gz"), "rt") as stream:
                metadata = [json.loads(line) for line in stream]
            base = [item for item in metadata if item["condition"] == "code_only"]
            call = [item for item in metadata if item["condition"] == "code_call"]
            with safe_open(path, framework="pt", device="cpu") as stream:
                size = stream.get_slice("activations").get_shape()[0]
            if len(base) != size or [item["program_id"] for item in base] != [item["program_id"] for item in call]:
                raise ValueError(f"Metadata mismatch: {path}")
            rows.extend(base)
            shards.append(path)
    if len(rows) != 1600 or len({row["program_id"] for row in rows}) != 1600:
        raise ValueError("Missing or duplicated programs")
    return shards, rows, reference


def layout(rows):
    import numpy as np

    tasks = sorted({row["task_id"] for row in rows})
    if len(tasks) != 100:
        raise ValueError("Expected 100 tasks")
    algorithms = {task: sorted({row["algorithm_id"] for row in rows if row["task_id"] == task}) for task in tasks}
    if any(len(pair) != 2 for pair in algorithms.values()):
        raise ValueError("Expected two algorithms per task")
    indices = np.full((100, 2, 4, 2), -1, dtype=np.int32)
    for index, row in enumerate(rows):
        task = tasks.index(row["task_id"])
        algorithm = algorithms[row["task_id"]].index(row["algorithm_id"])
        language = LANGUAGES.index(row["language"])
        variant = ("A", "B").index(row["implementation_id"])
        if indices[task, algorithm, language, variant] != -1:
            raise ValueError("Duplicate task cell")
        indices[task, algorithm, language, variant] = index
    if (indices < 0).any():
        raise ValueError("Incomplete task grid")
    shuffled = list(range(100))
    random.Random(SEED).shuffle(shuffled)
    return indices, {"train": shuffled[:70], "validation": shuffled[70:85], "test": shuffled[85:]}










def structure(vectors, permutations):
    import numpy as np

    aligned, _ = contrast(vectors)
    grams = [cka_gram(aligned[:, language]) for language in range(4)]
    ranks = [rsa_ranks(aligned[:, language]) for language in range(4)]
    upper = np.triu_indices(100, 1)
    task_cosines = np.stack([np.sum(aligned[:, left] * aligned[:, right], axis=-1) for left, right in PAIRS])
    pair_cka = [float(np.sum(grams[left] * grams[right])) for left, right in PAIRS]
    pair_rsa = [float(np.sum(ranks[left][upper] * ranks[right][upper])) for left, right in PAIRS]
    null_cka = []
    null_rsa = []
    for permutation in permutations:
        values_cka = []
        values_rsa = []
        shifted = (permutation[upper[0]], permutation[upper[1]])
        for left, right in PAIRS:
            values_cka.append(np.sum(grams[left] * grams[right][np.ix_(permutation, permutation)]))
            values_rsa.append(np.sum(ranks[left][upper] * ranks[right][shifted]))
        null_cka.append(float(np.mean(values_cka)))
        null_rsa.append(float(np.mean(values_rsa)))
    ceiling = []
    for language in range(4):
        split = normalize(vectors[:, 0, language, 0] - vectors[:, 1, language, 0])
        other = normalize(vectors[:, 0, language, 1] - vectors[:, 1, language, 1])
        ceiling.append({
            "cka": float(np.sum(cka_gram(split) * cka_gram(other))),
            "rsa": float(np.sum(rsa_ranks(split)[upper] * rsa_ranks(other)[upper])),
            "alignment": float(np.mean(np.sum(split * other, axis=-1))),
        })
    return {
        "alignment": float(task_cosines.mean()),
        "alignment_task": task_cosines.mean(axis=0).tolist(),
        "alignment_pairs": {f"{LANGUAGES[left]}-{LANGUAGES[right]}": float(task_cosines[index].mean()) for index, (left, right) in enumerate(PAIRS)},
        "cka": float(np.mean(pair_cka)),
        "cka_pairs": pair_cka,
        "cka_null_mean": float(np.mean(null_cka)),
        "cka_null_95": float(np.quantile(null_cka, 0.95)),
        "rsa": float(np.mean(pair_rsa)),
        "rsa_pairs": pair_rsa,
        "rsa_null_mean": float(np.mean(null_rsa)),
        "rsa_null_95": float(np.quantile(null_rsa, 0.95)),
        "ab_reliability": {key: float(np.mean([item[key] for item in ceiling])) for key in ceiling[0]},
    }






@app.function(image=image, cpu=8, memory=32768, timeout=3600, volumes={"/outputs": volume})
def analyze(model, condition_name="code_only", activation_root="/outputs", output_root="/outputs"):
    import numpy as np
    import torch
    from safetensors import safe_open

    torch.set_num_threads(4)
    if activation_root == "/outputs":
        volume.reload()
    shards, rows, manifest = discover(model, activation_root)
    indices, split = layout(rows)
    anchor = manifest["anchors"].index("code_mean")
    condition = manifest["conditions"].index(condition_name)
    generator = np.random.default_rng(SEED)
    permutations = [generator.permutation(100) for _ in range(PERMUTATIONS)]
    results = []
    for layer_index, layer in enumerate(manifest["layers"]):
        pieces = []
        for path in shards:
            with safe_open(path, framework="pt", device="cpu") as stream:
                pieces.append(stream.get_slice("activations")[:, condition, anchor, layer_index, :].float().numpy())
        block = np.concatenate(pieces)
        if block.shape != (1600, manifest["hidden_size"]):
            raise ValueError(f"Invalid layer {layer} shape: {block.shape}")
        vectors = normalize(block[indices])
        metrics = structure(vectors, permutations)
        raw = {name: retrieval(vectors, tasks) for name, tasks in split.items() if name != "train"}
        basis, eigenvalues = directions(vectors, split["train"], 1.0, DIMENSIONS)
        ordinary, _ = algorithm_basis(vectors, split["train"], DIMENSIONS)
        cpca = {name: retrieval(vectors, tasks, basis) for name, tasks in split.items() if name != "train"}
        pca = {name: retrieval(vectors, tasks, ordinary) for name, tasks in split.items() if name != "train"}
        results.append({"layer": layer, "structure": metrics, "retrieval": {"raw": raw, "pca": pca, "cpca": cpca}, "cpca_eigenvalues": eigenvalues[:4]})
        print(f"model={model} condition={condition_name} layer={layer} cka={metrics['cka']:.3f} rsa={metrics['rsa']:.3f} cpca_val={cpca['validation']['accuracy']:.3f}", flush=True)
    selected = max(results, key=lambda item: (item["retrieval"]["cpca"]["validation"]["accuracy"], -item["layer"]))
    suffix = "" if condition_name == "code_only" else f"_{condition_name}"
    output = Path(output_root) / "algorithm_structure_100" / f"{model}{suffix}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "model": model,
        "model_id": manifest["model_id"],
        "model_revision": manifest["model_revision"],
        "dataset_key": MODELS[model],
        "tasks": 100,
        "programs": 1600,
        "anchor": "code_mean",
        "condition": condition_name,
        "split": {key: [f"task_{index + 1:03d}" for index in values] for key, values in split.items()},
        "permutations": PERMUTATIONS,
        "cpca": {"alpha": 1.0, "dimensions": DIMENSIONS, "foreground": "within-task algorithm contrast across languages", "background": "within-algorithm language deviations and A/B differences"},
        "selected_cpca_layer": selected["layer"],
        "results": results,
    }, indent=2) + "\n")
    if output_root == "/outputs":
        volume.commit()
    return {"model": model, "output": str(output), "layers": len(results), "selected_cpca_layer": selected["layer"]}


@app.local_entrypoint()
def main(models: str = "gemma_4_12b,granite_4_1_8b,ministral_3_8b", condition_name: str = "code_only"):
    selected = [name for name in models.split(",") if name]
    for result in analyze.starmap([(name, condition_name) for name in selected]):
        print(json.dumps(result), flush=True)
