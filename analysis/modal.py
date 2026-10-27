import json
import os
import subprocess
from pathlib import Path

import modal


root = Path(__file__).resolve().parents[1]
SCRIPT = root / "analysis" / "cpca.py"
CATALOG = root / "data" / "tasks.json"
MODELS = ("gemma_4_12b", "granite_4_1_8b", "ministral_3_8b", "qwen_3_5_9b")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.2.6", "scipy==1.15.3", "torch==2.6.0", "safetensors==0.5.3")
    .add_local_python_source("analysis")
    .add_local_file(CATALOG, "/workspace/data/tasks.json")
)
volume = modal.Volume.from_name("code-representations")
app = modal.App("task-cpca-all-models")


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes={"/outputs": volume})
def run(model, first_layer=0, last_layer=0, eigen_maxiter=0):
    volume.reload()
    target = Path("/outputs/task_cpca_results")
    if first_layer:
        target = target / "chunks" / f"{model}_{first_layer}_{last_layer}"
    target.mkdir(parents=True, exist_ok=True)
    command = [
        "python", "-m", "analysis.cpca", "--root", "/workspace",
        "--activations", "/outputs", "--output", str(target), "--models", model, "--cache-shards",
    ]
    if first_layer:
        command.extend(["--first-layer", str(first_layer), "--last-layer", str(last_layer)])
    if eigen_maxiter:
        command.extend(["--eigen-maxiter", str(eigen_maxiter)])
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    subprocess.run(command, check=True, env=environment)
    volume.commit()
    return json.loads((target / f"{model}.json").read_text())


@app.local_entrypoint()
def main(models: str = "gemma_4_12b,ministral_3_8b,qwen_3_5_9b"):
    chosen = models.split(",")
    if len(set(chosen)) != len(chosen) or any(model not in MODELS for model in chosen):
        raise ValueError("Models must be distinct supported names")
    jobs = {model: run.spawn(model) for model in chosen}
    for model, job in jobs.items():
        result = job.get()
        print(json.dumps({"model": model, "conditions": list(result["results"]), "output": f"task_cpca_results/{model}.json"}), flush=True)


@app.local_entrypoint()
def chunks():
    ranges = ((9, 18), (19, 28), (29, 38), (39, 48))
    jobs = {(first, last): run.spawn("gemma_4_12b", first, last) for first, last in ranges}
    for (first, last), job in jobs.items():
        result = job.get()
        print(json.dumps({"model": "gemma_4_12b", "range": [first, last], "completed_layers": result["completed_layers"]}), flush=True)


@app.local_entrypoint()
def early():
    result = run.remote("gemma_4_12b", 9, 18, 50)
    print(json.dumps({"model": "gemma_4_12b", "range": [9, 18], "completed_layers": result["completed_layers"]}), flush=True)
