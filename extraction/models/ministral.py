import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from extraction.modal import configure, upload


app, extract = configure(
    "ministral_3_8b", "mistralai/Ministral-3-8B-Instruct-2512-BF16", "Mistral3ForConditionalGeneration",
    ("model.language_model", "language_model"), "L4", 1,
)


@app.local_entrypoint()
def main(dataset: str = "", dataset_key: str = "", first_layer: int = 5, batch_size: int = 0, shard_size: int = 32, condition: str = "both", max_tokens: int = 8192, smoke: bool = False, tasks: int = 0, start_task: int = 1, end_task: int = 0):
    key = dataset_key or upload(dataset)
    result = extract.remote(key, first_layer, batch_size, shard_size, condition, max_tokens, smoke, tasks, start_task, end_task)
    print(f"Saved to code-representations/{result}", flush=True)
