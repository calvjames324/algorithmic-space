import gzip
import hashlib
import io
import json
from pathlib import Path

import modal

from extraction.runtime import load_records


DATA = modal.Volume.from_name("code-datasets", create_if_missing=True)
MODELS = modal.Volume.from_name("huggingface-models", create_if_missing=True)
OUTPUTS = modal.Volume.from_name("code-representations", create_if_missing=True)


def upload(dataset="", call_inputs=""):
    root = Path(dataset) if dataset else Path(__file__).resolve().parents[1] / "data"
    records = load_records(root, call_inputs or None)
    content = "".join(json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records).encode()
    key = hashlib.sha256(content).hexdigest()[:16]
    with DATA.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(gzip.compress(content, mtime=0)), f"/{key}/records.jsonl.gz")
    print(f"uploaded dataset={key} records={len(records)}", flush=True)
    return key


def environment():
    return (
        modal.Image.debian_slim(python_version="3.13")
        .apt_install("gcc")
        .pip_install(
            "torch==2.14.0", "transformers==5.17.0", "accelerate==1.15.0", "flash-linear-attention==0.5.2",
            "safetensors==0.8.0", "sentencepiece==0.2.2", "mistral-common==1.12.0",
            "tokenizers==0.23.2", "pillow==12.3.0", "tree-sitter==0.26.0", "tree-sitter-python==0.25.0",
            "tree-sitter-javascript==0.25.0", "tree-sitter-cpp==0.23.4", "tree-sitter-rust==0.24.2",
        )
        .add_local_python_source("src", "extraction")
    )


def configure(name, model_id, loader, paths, gpu, batch_size):
    image = environment()
    app = modal.App(f"extract-{name.replace('_', '-')}")
    default_batch = batch_size

    @app.function(
        image=image, gpu=gpu, cpu=4, memory=65536, timeout=86400, serialized=True, name="extract",
        max_containers=1, volumes={"/data": DATA, "/models": MODELS, "/outputs": OUTPUTS},
    )
    def extract(dataset_key: str, first_layer: int = 5, batch_size: int = 0, shard_size: int = 32, condition: str = "both", max_tokens: int = 8192, smoke: bool = False, tasks: int = 0, start_task: int = 1, end_task: int = 0):
        from extraction.runtime import run

        DATA.reload()
        OUTPUTS.reload()
        return run(model_id, name, loader, paths, dataset_key, first_layer, batch_size or default_batch, shard_size, condition, max_tokens, OUTPUTS, smoke=smoke, tasks=tasks, start_task=start_task, end_task=end_task)

    return app, extract
