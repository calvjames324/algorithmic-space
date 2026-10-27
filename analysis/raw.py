import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import modal


LANGUAGES = ("python", "javascript", "cpp", "rust")
MODELS = {
    "gemma_4_12b": "c996defb0fd44c01",
    "granite_4_1_8b": "6ae2285b805b49ad",
    "ministral_3_8b": "6ae2285b805b49ad",
    "qwen_3_5_9b": "6ae2285b805b49ad",
}
CONDITIONS = ("code_only", "code_call")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.6.0", "safetensors==0.5.3"
)
volume = modal.Volume.from_name("code-representations")
app = modal.App("raw-algorithm-language-matrix")


def load(model, activation_root="/outputs"):
    from safetensors import safe_open

    root = Path(activation_root) / MODELS[model] / "models" / model
    if not root.exists():
        root = Path(activation_root) / MODELS[model] / model
    manifests = [(path, json.loads(path.read_text())) for path in sorted(root.glob("*/manifest.json"))]
    manifests = [(path, item) for path, item in manifests if item.get("selected_records") in (400, 800, 1600)]
    if sum(item["selected_records"] for _, item in manifests) != 1600:
        raise ValueError(f"Expected 1,600 records for {model}")
    reference = manifests[0][1]
    if any(item["model_revision"] != reference["model_revision"] for _, item in manifests):
        raise ValueError("Mixed model revisions")
    if "code_mean" not in reference["anchors"] or set(CONDITIONS) - set(reference["conditions"]):
        raise ValueError("Required conditions or anchor missing")
    rows = []
    shards = []
    for manifest_path, _ in manifests:
        for path in sorted(manifest_path.parent.glob("*.safetensors")):
            with gzip.open(path.with_suffix(".jsonl.gz"), "rt") as stream:
                metadata = [json.loads(line) for line in stream]
            base = [item for item in metadata if item["condition"] == "code_only"]
            call = [item for item in metadata if item["condition"] == "code_call"]
            with safe_open(path, framework="pt", device="cpu") as stream:
                count = stream.get_slice("activations").get_shape()[0]
            if len(base) != count or len(call) != count:
                raise ValueError(f"Activation and metadata count mismatch: {path}")
            if [item["program_id"] for item in base] != [item["program_id"] for item in call]:
                raise ValueError(f"Condition row mismatch: {path}")
            rows.extend({key: item[key] for key in ("program_id", "task_id", "algorithm_id", "language", "implementation_id")} for item in base)
            shards.append(path)
    if len(rows) != 1600 or len({item["program_id"] for item in rows}) != 1600:
        raise ValueError("Incomplete or duplicate programs")
    groups = defaultdict(list)
    for item in rows:
        groups[item["task_id"]].append(item)
    if len(groups) != 100 or any(len(items) != 16 for items in groups.values()):
        raise ValueError("Expected 100 complete 16-program tasks")
    return rows, shards, reference


def support_indices(rows):
    import torch

    lookup = defaultdict(list)
    algorithms = defaultdict(set)
    tasks = sorted({row["task_id"] for row in rows})
    for index, row in enumerate(rows):
        lookup[(row["task_id"], row["language"], row["algorithm_id"])].append(index)
        algorithms[row["task_id"]].add(row["algorithm_id"])
    positive = []
    hard = []
    support_languages = []
    for row in rows:
        others = algorithms[row["task_id"]] - {row["algorithm_id"]}
        if len(others) != 1:
            raise ValueError("Expected exactly two algorithms per task")
        other = next(iter(others))
        languages = [language for language in LANGUAGES if language != row["language"]]
        pos = [lookup[(row["task_id"], language, row["algorithm_id"])] for language in languages]
        neg = [lookup[(row["task_id"], language, other)] for language in languages]
        if any(len(pair) != 2 for pair in pos + neg):
            raise ValueError("Missing A/B support program")
        positive.append(pos)
        hard.append(neg)
        support_languages.append(languages)
    query_groups = {language: torch.tensor([i for i, row in enumerate(rows) if row["language"] == language]) for language in LANGUAGES}
    task_groups = {task: torch.tensor([i for i, row in enumerate(rows) if row["task_id"] == task]) for task in tasks}
    shuffled = tasks.copy()
    random.Random(1729).shuffle(shuffled)
    test_tasks = set(shuffled[85:])
    rust_test = torch.tensor([i for i, row in enumerate(rows) if row["language"] == "rust" and row["task_id"] in test_tasks])
    if len(rust_test) != 60:
        raise ValueError("Expected 60 held-out Rust queries")
    return torch.tensor(positive), torch.tensor(hard), support_languages, query_groups, task_groups, rust_test


def score(vectors, indices):
    import torch
    import torch.nn.functional as F

    positive, hard, support_languages, query_groups, task_groups, rust_test = indices
    if not torch.isfinite(vectors).all() or (vectors.norm(dim=-1) == 0).any():
        raise ValueError("Non-finite or zero source vector")
    vectors = F.normalize(vectors, dim=-1)
    margin = ((vectors[positive].mean(dim=2) - vectors[hard].mean(dim=2)) * vectors[:, None, :]).sum(dim=-1)
    correct = (margin.mean(dim=1) > 0).float()
    language_scores = {}
    pair_scores = {}
    for query_language, query_indices in query_groups.items():
        language_scores[query_language] = float(correct[query_indices].mean())
        for position, support_language in enumerate(next(support_languages[i] for i in query_indices.tolist())):
            pair_scores[f"{query_language}->{support_language}"] = float((margin[query_indices, position] > 0).float().mean())
    return {
        "accuracy": float(correct.mean()),
        "mean_margin": float(margin.mean()),
        "query_language_accuracy": language_scores,
        "pair_accuracy": pair_scores,
        "task_accuracy": {task: float(correct[group].mean()) for task, group in task_groups.items()},
        "heldout_rust_accuracy": float(correct[rust_test].mean()),
        "queries": len(correct),
    }


@app.function(image=image, cpu=8, memory=32768, timeout=3600, volumes={"/outputs": volume})
def analyze(model, activation_root="/outputs", output_root="/outputs"):
    import torch
    from safetensors import safe_open

    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    torch.set_num_threads(4)
    if activation_root == "/outputs":
        volume.reload()
    rows, shards, manifest = load(model, activation_root)
    indices = support_indices(rows)
    anchor = manifest["anchors"].index("code_mean")
    condition_indices = {name: manifest["conditions"].index(name) for name in CONDITIONS}
    results = []
    for position, layer in enumerate(manifest["layers"]):
        blocks = []
        for path in shards:
            with safe_open(path, framework="pt", device="cpu") as stream:
                blocks.append(stream.get_slice("activations")[:, :, anchor, position, :].float())
        block = torch.cat(blocks)
        if len(block) != 1600:
            raise ValueError(f"Incomplete layer {layer}")
        for condition in CONDITIONS:
            metrics = score(block[:, condition_indices[condition]], indices)
            results.append({"layer": layer, "condition": condition, **metrics})
        print(f"model={model} layer={layer} conditions=2 queries=1600", flush=True)
    output = Path(output_root) / "raw_algorithm_all_languages_100" / f"{model}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "model": model,
        "model_id": manifest["model_id"],
        "model_revision": manifest["model_revision"],
        "dataset_key": MODELS[model],
        "anchor": "code_mean",
        "conditions": CONDITIONS,
        "tasks": 100,
        "programs": 1600,
        "results": results,
    }, indent=2) + "\n")
    if output_root == "/outputs":
        volume.commit()
    return {"model": model, "output": str(output), "layers": len(manifest["layers"]), "results": len(results)}


@app.local_entrypoint()
def main(models: str = "gemma_4_12b,granite_4_1_8b"):
    for model in models.split(","):
        print(json.dumps(analyze.remote(model), indent=2), flush=True)
