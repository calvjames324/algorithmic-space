from probes.evaluate import score_split, replication_scores as retrieval_from_similarity
from probes.loss import loss_for

import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import modal


MODELS = {
    "granite_4_1_8b": "ibm-granite/granite-4.1-8b",
    "ministral_3_8b": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
}
LANGUAGES = ("python", "javascript", "cpp", "rust")
ANCHOR = "code_mean"
CONDITION = "code_only"
WIDTH = 256
SEED = 1729
STEPS = 400
CHECKPOINT_EVERY = 50
TASKS_PER_BATCH = 8
SETTINGS = (
    {"name": "base", "temperature": 0.07, "hard_weight": 1.0, "soft_weight": 1.0},
    {"name": "lower_temperature", "temperature": 0.05, "hard_weight": 1.0, "soft_weight": 1.0},
    {"name": "hard_emphasis", "temperature": 0.07, "hard_weight": 2.0, "soft_weight": 1.0},
)

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.6.0", "safetensors==0.5.3", "numpy==2.2.6"
)
image = image.add_local_python_source("probes")
volume = modal.Volume.from_name("code-representations")
app = modal.App("algorithmic-code-mean-probes")


def read_model(root, name):
    from safetensors import safe_open

    model_root = root / "models" / name
    if not model_root.exists():
        model_root = root / name
    manifests = [(path, json.loads(path.read_text())) for path in sorted(model_root.glob("*/manifest.json"))]
    chosen = [(path, item) for path, item in manifests if item.get("selected_records") in (400, 800, 1600)]
    if sum(item["selected_records"] for _, item in chosen) != 1600:
        raise ValueError(f"{name} does not have a complete 1,600-program activation set")
    reference = chosen[0][1]
    if reference["model_id"] != MODELS[name] or reference["hidden_size"] != 4096:
        raise ValueError(f"Unexpected model metadata for {name}")
    layers = reference["layers"]
    if layers[0] != 5 or layers != list(range(5, layers[-1] + 1)):
        raise ValueError(f"{name} must have contiguous saved layers starting at 5")
    if ANCHOR not in reference["anchors"] or CONDITION not in reference["conditions"]:
        raise ValueError(f"{name} lacks {CONDITION}/{ANCHOR}")

    shards = []
    rows = []
    for manifest_path, manifest in chosen:
        if manifest["model_id"] != reference["model_id"] or manifest["model_revision"] != reference["model_revision"]:
            raise ValueError(f"Inconsistent model revision across {name} shards")
        for path in sorted(manifest_path.parent.glob("*.safetensors")):
            with gzip.open(path.with_suffix(".jsonl.gz"), "rt") as stream:
                entries = [json.loads(line) for line in stream]
            base = [entry for entry in entries if entry["condition"] == CONDITION]
            with safe_open(path, framework="pt", device="cpu") as stream:
                shape = stream.get_slice("activations").get_shape()
            if len(base) != shape[0] or [entry["row"] for entry in base] != list(range(len(base))):
                raise ValueError(f"Activation/metadata rows do not match in {path}")
            for entry in base:
                rows.append({key: entry[key] for key in ("program_id", "task_id", "algorithm_id", "language", "implementation_id")})
            shards.append(path)
    if len(rows) != 1600 or len({row["program_id"] for row in rows}) != 1600:
        raise ValueError(f"{name} must contain exactly 1,600 unique programs")
    for task_id in {row["task_id"] for row in rows}:
        group = [row for row in rows if row["task_id"] == task_id]
        if len(group) != 16 or len({row["algorithm_id"] for row in group}) != 2:
            raise ValueError(f"Incomplete task: {name}/{task_id}")
    return rows, shards, reference


def load_layer(shards, layer_index, condition_index, anchor_index):
    import torch
    from safetensors import safe_open

    vectors = []
    for path in shards:
        with safe_open(path, framework="pt", device="cpu") as stream:
            vectors.append(stream.get_slice("activations")[:, condition_index, anchor_index, layer_index, :].float())
    result = torch.cat(vectors)
    if result.shape != (1600, 4096) or not torch.isfinite(result).all() or (result.norm(dim=-1) == 0).any():
        raise ValueError("Incomplete, non-finite, or zero activation vectors")
    return result


def split_tasks(rows):
    tasks = sorted({row["task_id"] for row in rows})
    random.Random(SEED).shuffle(tasks)
    return {"train": tasks[:70], "validation": tasks[70:85], "test": tasks[85:]}


def index_records(rows, train_tasks, train_languages):
    lookup = {}
    algorithms = {}
    for task_id in train_tasks:
        algorithms[task_id] = sorted({row["algorithm_id"] for row in rows if row["task_id"] == task_id})
        if len(algorithms[task_id]) != 2:
            raise ValueError(f"Expected two algorithms for {task_id}")
    for index, row in enumerate(rows):
        if row["task_id"] in algorithms and row["language"] in train_languages:
            key = (row["task_id"], row["algorithm_id"], row["language"], row["implementation_id"])
            if key in lookup:
                raise ValueError(f"Duplicate program key {key}")
            lookup[key] = index
    for task_id in train_tasks:
        for algorithm in algorithms[task_id]:
            for language in train_languages:
                for implementation in ("A", "B"):
                    if (task_id, algorithm, language, implementation) not in lookup:
                        raise ValueError(f"Missing training program {task_id}/{algorithm}/{language}/{implementation}")
    return lookup, algorithms


def make_batch(generator, tasks, languages, lookup, algorithms, device):
    import torch

    selected = generator.sample(tasks, TASKS_PER_BATCH)
    indices = []
    for task_id in selected:
        for algorithm in algorithms[task_id]:
            for language in languages:
                for implementation in ("A", "B"):
                    indices.append(lookup[(task_id, algorithm, language, implementation)])
    task_labels = [task_id for task_id in selected for _ in range(12)]
    algorithm_labels = [algorithm for task_id in selected for algorithm in algorithms[task_id] for _ in range(6)]
    return torch.tensor(indices, device=device), task_labels, algorithm_labels








def retrieval(vectors, rows, groups):
    import torch
    import torch.nn.functional as F

    normalized = F.normalize(vectors.float(), dim=-1)
    return retrieval_from_similarity(normalized @ normalized.T, rows, groups)


def fit_batch(configs, rows, groups):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda")
    languages = [language for language in LANGUAGES if language != "rust"]
    train_tasks = groups["train"]
    lookup, algorithms = index_records(rows, train_tasks, languages)
    train_x = F.normalize(torch.stack([item["vectors"] for item in configs]).to(device), dim=-1)
    head_count, hidden = train_x.shape[0], train_x.shape[-1]
    weights = nn.Parameter(torch.empty(head_count, hidden, WIDTH, device=device))
    for weight in weights:
        nn.init.orthogonal_(weight)
    optimizer = torch.optim.Adam([weights], lr=1e-3)
    temperatures = torch.tensor([item["setting"]["temperature"] for item in configs], device=device)
    hard_weights = torch.tensor([item["setting"]["hard_weight"] for item in configs], device=device)
    soft_weights = torch.tensor([item["setting"]["soft_weight"] for item in configs], device=device)
    generator = random.Random(SEED)
    best_keys = [None] * head_count
    best_weights = weights.detach().clone()
    best_steps = [0] * head_count
    for step in range(1, STEPS + 1):
        batch, task_labels, algorithm_labels = make_batch(generator, train_tasks, languages, lookup, algorithms, device)
        projected = F.normalize(torch.bmm(train_x[:, batch], weights), dim=-1)
        loss = loss_for(projected, task_labels, algorithm_labels, temperatures, hard_weights, soft_weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % CHECKPOINT_EVERY == 0 or step == STEPS:
            with torch.no_grad():
                validation_vectors = F.normalize(torch.bmm(train_x, weights), dim=-1).cpu()
                for index in range(head_count):
                    validation = score_split(validation_vectors[index], rows, groups["validation"], languages, languages)
                    key = (validation["hard_negative_accuracy"], validation["mean_positive_minus_hard_similarity"])
                    if best_keys[index] is None or key > best_keys[index]:
                        best_keys[index] = key
                        best_steps[index] = step
                        best_weights[index].copy_(weights[index].detach())
    with torch.no_grad():
        embeddings = F.normalize(torch.bmm(train_x, best_weights), dim=-1).cpu()
    results = []
    for index, config in enumerate(configs):
        validation = score_split(embeddings[index], rows, groups["validation"], languages, languages)
        test = score_split(embeddings[index], rows, groups["test"], ["rust"], languages)
        encoded = retrieval(embeddings[index].to(device), rows, groups)
        results.append({**config["identity"], "setting": config["setting"], "best_step": best_steps[index], "validation": validation, "test": test, "global": encoded, "raw_global": config["raw_global"]})
    return results, best_weights.detach().cpu()


@app.function(image=image, gpu="L40S", cpu=12, memory=49152, timeout=14400, volumes={"/outputs": volume})
def run(dataset_key):
    import torch
    from safetensors.torch import save_file

    torch.set_num_threads(4)
    volume.reload()
    root = Path("/outputs") / dataset_key
    loaded = {name: read_model(root, name) for name in MODELS}
    reference_rows = sorted(loaded["granite_4_1_8b"][0], key=lambda row: row["program_id"])
    reference_by_id = {row["program_id"]: row for row in reference_rows}
    reference_ids = [row["program_id"] for row in reference_rows]
    aligned_indices = {}
    for name, (rows, _, manifest) in loaded.items():
        row_by_id = {row["program_id"]: row for row in rows}
        if set(row_by_id) != set(reference_ids):
            raise ValueError(f"Program IDs differ across models: {name}")
        for program_id, row in row_by_id.items():
            if any(row[key] != reference_by_id[program_id][key] for key in ("task_id", "algorithm_id", "language", "implementation_id")):
                raise ValueError(f"Program labels differ across models: {program_id}")
        row_index = {row["program_id"]: index for index, row in enumerate(rows)}
        aligned_indices[name] = [row_index[program_id] for program_id in reference_ids]
        if len(manifest["layers"]) != (36 if name == "granite_4_1_8b" else 30):
            raise ValueError(f"Unexpected layer count for {name}")
    groups = split_tasks(reference_rows)
    configs = []
    for name, (rows, shards, manifest) in loaded.items():
        condition_index = manifest["conditions"].index(CONDITION)
        anchor_index = manifest["anchors"].index(ANCHOR)
        for layer in manifest["layers"]:
            vectors = load_layer(shards, manifest["layers"].index(layer), condition_index, anchor_index)[aligned_indices[name]].contiguous()
            raw_global = retrieval(vectors.to("cuda"), reference_rows, groups)
            for setting in SETTINGS:
                configs.append({
                    "identity": {"model": name, "model_id": manifest["model_id"], "layer": layer, "condition": CONDITION, "anchor": ANCHOR, "dimension": WIDTH},
                    "setting": setting,
                    "vectors": vectors,
                    "raw_global": raw_global,
                })
    if len(configs) != 198:
        raise ValueError(f"Expected 198 heads, found {len(configs)}")
    print(json.dumps({"heads": len(configs), "head_batch_size": len(configs), "split": {key: len(value) for key, value in groups.items()}, "settings": SETTINGS}), flush=True)
    results, weights = fit_batch(configs, reference_rows, groups)
    output = Path("/outputs") / "algorithmic_global_probes" / dataset_key / "code_only_code_mean_256d_400steps"
    output.mkdir(parents=True, exist_ok=True)
    weight_path = output / "weights_198x4096x256.safetensors"
    save_file({"weights": weights.contiguous()}, str(weight_path))
    journal = output / "results.jsonl"
    with journal.open("w") as stream:
        for index, (config, result) in enumerate(zip(configs, results)):
            result["setting_name"] = config["setting"]["name"]
            result["weight_index"] = index
            result["weight_file"] = weight_path.name
            stream.write(json.dumps(result, separators=(",", ":")) + "\n")
            print(json.dumps({"model": result["model"], "setting": result["setting_name"], "layer": result["layer"], "best_step": result["best_step"], "validation_r7": result["global"]["validation_no_rust"]["mean_recall"], "test_rust_r7": result["global"]["test_rust_full_gallery"]["mean_recall"], "raw_rust_r7": result["raw_global"]["test_rust_full_gallery"]["mean_recall"]}), flush=True)
    summary = {
        "dataset_key": dataset_key,
        "models": {name: {"model_id": item[2]["model_id"], "revision": item[2]["model_revision"], "layers": item[2]["layers"], "hidden_size": item[2]["hidden_size"]} for name, item in loaded.items()},
        "split": groups,
        "condition": CONDITION,
        "anchor": ANCHOR,
        "dimension": WIDTH,
        "steps": STEPS,
        "checkpoint_every": CHECKPOINT_EVERY,
        "optimizer": {"name": "Adam", "learning_rate": 0.001, "initialization": "orthogonal", "input_normalization": "L2", "output_normalization": "L2"},
        "training_batch": "8 tasks x 2 algorithms x 3 languages x 2 implementations = 96 programs per update",
        "objective": "multi-positive InfoNCE with same-task same-algorithm positives, same-task other-algorithm hard negatives, and different-task soft negatives; group-mean exponential balancing",
        "settings": SETTINGS,
        "probe_count": len(configs),
        "heads_per_gpu_batch": len(configs),
        "weight_file": str(weight_path),
        "results_file": str(journal),
        "retrieval": "top-7 of all 1,599 non-self programs; seven same-task same-algorithm positives per query",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    return {"probe_count": len(configs), "results": str(journal), "weights": str(weight_path), "summary": str(output / "summary.json")}


@app.local_entrypoint()
def main(dataset_key: str = "6ae2285b805b49ad"):
    print(json.dumps(run.remote(dataset_key), indent=2), flush=True)
