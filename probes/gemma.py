from probes.evaluate import score_split, retrieval_from_similarity, retrieval, length_control
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import modal


MODEL = "gemma_4_12b"
LANGUAGES = ("python", "javascript", "cpp", "rust")
CONDITIONS = (("code_only", "code_mean"), ("code_call", "code_mean"), ("code_call", "output_query"))
DIMENSIONS = (128, 256)
FIRST_LAYER = 15
SEED = 1729
STEPS = 400
CHECKPOINT_EVERY = 25
TASKS_PER_BATCH = 8
PROBES_PER_BATCH = 100
TEMPERATURE = 0.07
HARD_WEIGHT = 1.0
SOFT_WEIGHT = 1.0

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.6.0", "safetensors==0.5.3", "numpy==2.2.6"
)
image = image.add_local_python_source("probes")
volume = modal.Volume.from_name("code-representations")
app = modal.App("algorithmic-global-retrieval-gemma")


def read_data(root):
    from safetensors import safe_open

    manifests = []
    model_root = root / "models" / MODEL
    if not model_root.exists():
        model_root = root / MODEL
    for path in sorted(model_root.glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        manifests.append((path, manifest))
    chosen = [(path, item) for path, item in manifests if item.get("selected_records") in (400, 800, 1600)]
    if sum(item["selected_records"] for _, item in chosen) != 1600:
        raise ValueError("Expected complete 1,600-program activation manifests under the dataset key")
    reference = chosen[0][1]
    if reference["model_id"] != "google/gemma-4-12B":
        raise ValueError("This runner is configured for Gemma 4 12B")
    if reference["layers"][-1] != 48 or reference["hidden_size"] != 3840:
        raise ValueError("Unexpected Gemma layer count or hidden size")
    if "code_mean" not in reference["anchors"] or "output_query" not in reference["anchors"]:
        raise ValueError("Required anchors are missing")

    shards = []
    rows = []
    calls = {}
    for manifest_path, manifest in chosen:
        for path in sorted(manifest_path.parent.glob("*.safetensors")):
            with gzip.open(path.with_suffix(".jsonl.gz"), "rt") as stream:
                entries = [json.loads(line) for line in stream]
            base = [entry for entry in entries if entry["condition"] == "code_only"]
            call = [entry for entry in entries if entry["condition"] == "code_call"]
            with safe_open(path, framework="pt", device="cpu") as stream:
                shape = stream.get_slice("activations").get_shape()
            if len(base) != shape[0] or len(call) != shape[0]:
                raise ValueError(f"Activation/metadata row mismatch in {path}")
            if [entry["row"] for entry in base] != list(range(len(base))):
                raise ValueError(f"Unexpected row ordering in {path}")
            for entry in base:
                row = {key: entry[key] for key in ("program_id", "task_id", "algorithm_id", "language", "implementation_id")}
                row["code_token_count"] = len(entry["code_tokens"])
                rows.append(row)
            for entry in call:
                calls[entry["program_id"]] = entry
            shards.append(path)

    if len(rows) != 1600 or len({row["program_id"] for row in rows}) != 1600:
        raise ValueError("Expected exactly 1,600 unique program records")
    if set(calls) != {row["program_id"] for row in rows}:
        raise ValueError("Each program must have exactly one code-call record")
    base_rows = {row["program_id"]: row for row in rows}
    for entry in calls.values():
        if entry.get("input") is None or entry.get("case_index") is None:
            raise ValueError("Code-call metadata must include input and case_index")
        base = base_rows[entry["program_id"]]
        if any(entry[key] != base[key] for key in ("task_id", "algorithm_id", "language", "implementation_id")):
            raise ValueError(f"Code-call metadata mismatch for {entry['program_id']}")
    check_inputs(rows, calls)
    return rows, calls, shards, reference


def check_inputs(rows, calls):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_id"]].append(row)
    for task_id, records in grouped.items():
        algorithms = sorted({row["algorithm_id"] for row in records})
        if len(algorithms) != 2 or len(records) != 16:
            raise ValueError(f"{task_id} must contain two algorithms and 16 programs")
        by_slot = {}
        for row in records:
            slot = (row["algorithm_id"], row["language"], row["implementation_id"])
            call = calls[row["program_id"]]
            value = json.dumps(call["input"], sort_keys=True, separators=(",", ":"))
            by_slot[slot] = value
        first, second = algorithms
        values = []
        for language in LANGUAGES:
            for implementation in ("A", "B"):
                left = by_slot[(first, language, implementation)]
                right = by_slot[(second, language, implementation)]
                if left != right:
                    raise ValueError(f"{task_id} hard-negative inputs are not matched for {language}/{implementation}")
                values.append(left)
        if len(set(values)) != 8:
            raise ValueError(f"{task_id} needs eight distinct matched input slots across languages and A/B")


def split_tasks(rows):
    tasks = sorted({row["task_id"] for row in rows})
    random.Random(SEED).shuffle(tasks)
    return {"train": tasks[:70], "validation": tasks[70:85], "test": tasks[85:]}


def load_layer(shards, layer_index):
    import torch
    from safetensors import safe_open

    blocks = []
    for path in shards:
        with safe_open(path, framework="pt", device="cpu") as stream:
            blocks.append(stream.get_slice("activations")[:, :, :, layer_index, :].float())
    result = torch.cat(blocks)
    if result.shape[0] != 1600 or not torch.isfinite(result).all():
        raise ValueError("Layer activations are incomplete or non-finite")
    return result


def index_records(rows, train_tasks, train_languages):
    lookup = {}
    algorithms = {}
    for task_id in train_tasks:
        algorithms[task_id] = sorted({row["algorithm_id"] for row in rows if row["task_id"] == task_id})
        if len(algorithms[task_id]) != 2:
            raise ValueError(f"{task_id} does not have exactly two algorithms")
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
                        raise ValueError(f"Missing balanced training example for {task_id}/{algorithm}/{language}/{implementation}")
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
    task_labels = [tasks_for_index for tasks_for_index in selected for _ in range(12)]
    algorithm_labels = [algorithm for task_id in selected for algorithm in algorithms[task_id] for _ in range(6)]
    return torch.tensor(indices, device=device), task_labels, algorithm_labels








def loss_for(embeddings, task_labels, algorithm_labels):
    import torch
    from probes.loss import loss_for as balanced_loss

    options = {"device": embeddings.device, "dtype": embeddings.dtype}
    count = (embeddings.shape[0],)
    return balanced_loss(embeddings, task_labels, algorithm_labels, torch.full(count, TEMPERATURE, **options), torch.full(count, HARD_WEIGHT, **options), torch.full(count, SOFT_WEIGHT, **options))


def fit_batch(configs, rows, groups, heldout, width, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda")
    languages = [language for language in LANGUAGES if language != heldout]
    train_tasks = groups["train"]
    lookup, algorithms = index_records(rows, train_tasks, languages)
    raw = torch.stack([item["vectors"] for item in configs]).to(device)
    hidden = raw.shape[-1]
    normalized = F.normalize(raw, dim=-1)
    del raw
    train_x = normalized
    del normalized
    weights = nn.Parameter(torch.empty(len(configs), hidden, width, device=device))
    for weight in weights:
        nn.init.orthogonal_(weight)
    optimizer = torch.optim.Adam([weights], lr=1e-3)
    generator = random.Random(seed)
    best = [None] * len(configs)
    best_weights = weights.detach().clone()
    best_steps = [0] * len(configs)
    for step in range(1, STEPS + 1):
        batch, task_labels, algorithm_labels = make_batch(generator, train_tasks, languages, lookup, algorithms, device)
        z = F.normalize(torch.bmm(train_x[:, batch], weights), dim=-1)
        loss = loss_for(z, task_labels, algorithm_labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % CHECKPOINT_EVERY == 0 or step == STEPS:
            with torch.no_grad():
                projected = F.normalize(torch.bmm(train_x, weights), dim=-1).cpu()
                for index in range(len(configs)):
                    validation = score_split(projected[index], rows, groups["validation"], languages, languages)
                    key = (validation["hard_negative_accuracy"], validation["mean_positive_minus_hard_similarity"])
                    if best[index] is None or key > best[index]:
                        best[index] = key
                        best_steps[index] = step
                        best_weights[index].copy_(weights[index].detach())
    with torch.no_grad():
        projected = F.normalize(torch.bmm(train_x, best_weights), dim=-1).cpu()
    output = []
    for index in range(len(configs)):
        test = score_split(projected[index], rows, groups["test"], [heldout], languages)
        output.append({"validation": {"hard_negative_accuracy": best[index][0], "mean_positive_minus_hard_similarity": best[index][1]}, "test": test, "best_step": best_steps[index]})
    return output, best_weights.detach().cpu()








@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=14400, volumes={"/outputs": volume})
def run(dataset_key, heldout_language, only_layer=0, only_condition="", only_anchor="", only_dimension=0):
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file

    if heldout_language not in LANGUAGES:
        raise ValueError(f"heldout_language must be one of {LANGUAGES}")
    torch.set_num_threads(4)
    volume.reload()
    data_root = Path("/outputs") / dataset_key
    rows, calls, shards, manifest = read_data(data_root)
    groups = split_tasks(rows)
    layer_numbers = [layer for layer in manifest["layers"] if layer >= FIRST_LAYER]
    anchor_index = {name: manifest["anchors"].index(name) for _, name in CONDITIONS}
    conditions = {name: manifest["conditions"].index(name) for name, _ in CONDITIONS}
    output_root = Path("/outputs") / "global_algorithm_retrieval" / dataset_key / MODEL
    output_root.mkdir(parents=True, exist_ok=True)
    journal = output_root / f"heldout_{heldout_language}.jsonl"
    completed = {tuple((item["condition"], item["anchor"], item["layer"], item["dimension"])) for item in (json.loads(line) for line in journal.read_text().splitlines())} if journal.exists() else set()
    pending = {dimension: [] for dimension in DIMENSIONS}
    if not (output_root / "length_control.json").exists():
        control = length_control(rows, groups, heldout_language, "cuda")
        (output_root / "length_control.json").write_text(json.dumps(control, indent=2) + "\n")

    def train_group(configs, dimension):
        torch.manual_seed(SEED + dimension + configs[0]["layer"])
        trained, weights = fit_batch(configs, rows, groups, heldout_language, dimension, SEED + dimension)
        filename = f"weights_{dimension}_{configs[0]['layer']}_{configs[0]['condition']}_{configs[0]['anchor']}.safetensors"
        weight_path = output_root / filename
        save_file({"weights": weights.contiguous()}, str(weight_path))
        for offset, (config, result) in enumerate(zip(configs, trained)):
            with torch.inference_mode():
                raw = F.normalize(config["vectors"].to("cuda"), dim=-1)
                projected = F.normalize(raw @ weights[offset].to("cuda"), dim=-1)
                global_result = retrieval(projected, rows, groups, heldout_language)
            record = {
                "condition": config["condition"], "anchor": config["anchor"],
                "layer": config["layer"], "dimension": dimension, **result,
                "global": global_result, "raw_global": config["raw_global"],
                "weight_file": filename, "weight_index": offset,
            }
            with journal.open("a") as stream:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            key = (record["condition"], record["anchor"], record["layer"], record["dimension"])
            completed.add(key)
            print(json.dumps({"condition": record["condition"], "anchor": record["anchor"], "layer": record["layer"], "dimension": dimension, "validation_recall": global_result["validation_no_rust"]["mean_recall"], "test_rust_recall": global_result["test_rust_full_gallery"]["mean_recall"], "raw_test_rust_recall": config["raw_global"]["test_rust_full_gallery"]["mean_recall"]}), flush=True)

    for layer in layer_numbers:
        if only_layer and layer != only_layer:
            continue
        block = load_layer(shards, manifest["layers"].index(layer))
        for condition, anchor in CONDITIONS:
            if (only_condition and condition != only_condition) or (only_anchor and anchor != only_anchor):
                continue
            vectors = block[:, conditions[condition], anchor_index[anchor], :].contiguous()
            active_dimensions = [dimension for dimension in DIMENSIONS if not only_dimension or dimension == only_dimension]
            if all((condition, anchor, layer, dimension) in completed for dimension in active_dimensions):
                continue
            with torch.inference_mode():
                raw_global = retrieval(vectors.to("cuda"), rows, groups, heldout_language)
            for dimension in active_dimensions:
                key = (condition, anchor, layer, dimension)
                if key in completed:
                    continue
                pending[dimension].append({"condition": condition, "anchor": anchor, "layer": layer, "vectors": vectors, "raw_global": raw_global})
                if len(pending[dimension]) == PROBES_PER_BATCH:
                    train_group(pending[dimension], dimension)
                    pending[dimension] = []
        del block
    for dimension in DIMENSIONS:
        if pending[dimension]:
            train_group(pending[dimension], dimension)
    summary = {
        "model_id": manifest["model_id"], "model_revision": manifest["model_revision"],
        "dataset_key": dataset_key, "heldout_language": heldout_language, "split": groups,
        "layers": layer_numbers, "condition_anchor_pairs": CONDITIONS, "dimensions": DIMENSIONS,
        "probe_fits_total": len(layer_numbers) * len(CONDITIONS) * len(DIMENSIONS),
        "probes_per_gpu_batch": PROBES_PER_BATCH,
        "gpu_batches_total": sum((len(layer_numbers) * len(CONDITIONS) + PROBES_PER_BATCH - 1) // PROBES_PER_BATCH for _ in DIMENSIONS),
        "batch": f"{TASKS_PER_BATCH} tasks x 2 algorithms x 3 training languages x 2 implementations = {TASKS_PER_BATCH * 12} programs",
        "loss": "multi-positive InfoNCE; same task+algorithm positives, same-task other-algorithm hard negatives, other-task soft negatives with per-group mean-exp balancing",
        "temperature": TEMPERATURE, "steps": STEPS, "results_file": str(journal),
        "retrieval": "top-7 from all 1599 non-self programs; validation excludes Rust and uses top-5",
        "weights": "float32 checkpoint tensors in weights_*.safetensors",
    }
    if not (only_layer or only_condition or only_anchor or only_dimension):
        (output_root / f"heldout_{heldout_language}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    volume.commit()
    return {"results_file": str(journal), "completed": len(completed), "pilot": bool(only_layer or only_condition or only_anchor or only_dimension)}


@app.function(image=image, cpu=8, memory=32768, timeout=3600, volumes={"/outputs": volume})
def run_raw_baseline(dataset_key, heldout_language):
    import torch
    import torch.nn.functional as F

    if heldout_language not in LANGUAGES:
        raise ValueError(f"heldout_language must be one of {LANGUAGES}")
    torch.set_num_threads(4)
    volume.reload()
    rows, calls, shards, manifest = read_data(Path("/outputs") / dataset_key)
    groups = split_tasks(rows)
    support = [language for language in LANGUAGES if language != heldout_language]
    results = []
    comparison = None
    for layer in (value for value in manifest["layers"] if value >= FIRST_LAYER):
        block = load_layer(shards, manifest["layers"].index(layer))
        if layer == 24:
            anchor = manifest["anchors"].index("code_mean")
            left = block[:, manifest["conditions"].index("code_only"), anchor]
            right = block[:, manifest["conditions"].index("code_call"), anchor]
            comparison = {
                "exact_fraction": float((left == right).all(dim=-1).float().mean()),
                "mean_absolute_difference": float((left - right).abs().mean()),
            }
        for condition, anchor in CONDITIONS:
            vectors = block[:, manifest["conditions"].index(condition), manifest["anchors"].index(anchor)]
            if (vectors.norm(dim=-1) == 0).any():
                raise ValueError(f"Zero activation in source data at layer {layer}, {condition}, {anchor}")
            vectors = F.normalize(vectors, dim=-1)
            results.append({
                "layer": layer, "condition": condition, "anchor": anchor,
                "validation": score_split(vectors, rows, groups["validation"], support, support),
                "test": score_split(vectors, rows, groups["test"], [heldout_language], support),
            })
        del block
    report = {
        "model_id": manifest["model_id"], "model_revision": manifest["model_revision"],
        "dataset_key": dataset_key, "run_key": manifest["run_key"],
        "heldout_language": heldout_language, "split": groups,
        "code_mean_condition_comparison": comparison, "results": results,
    }
    output = Path("/outputs") / "algorithmic_infonce" / dataset_key / MODEL / f"heldout_{heldout_language}_raw_baseline.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return {"results_file": str(output), "configurations": len(results), "code_mean_condition_comparison": comparison}


@app.local_entrypoint()
def main(dataset_key: str = "c996defb0fd44c01", heldout_language: str = "rust", only_layer: int = 0, only_condition: str = "", only_anchor: str = "", only_dimension: int = 0):
    if not dataset_key:
        raise ValueError("Pass the activation dataset key containing the revised matched-input call data")
    result = run.remote(dataset_key, heldout_language, only_layer, only_condition, only_anchor, only_dimension)
    print(json.dumps(result, indent=2), flush=True)


@app.local_entrypoint()
def baseline(dataset_key: str = "c996defb0fd44c01", heldout_language: str = "rust"):
    result = run_raw_baseline.remote(dataset_key, heldout_language)
    print(json.dumps(result, indent=2), flush=True)
