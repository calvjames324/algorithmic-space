import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from extraction.runtime import load_records
from extraction.modal import upload


MODELS = ("gemma_4_12b", "granite_4_1_8b", "ministral_3_8b", "qwen_3_5_9b")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--first-layer", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--tasks", type=int, default=0)
    parser.add_argument("--start-task", type=int, default=1)
    parser.add_argument("--end-task", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=32)
    parser.add_argument("--condition", choices=("both", "code_only", "code_call"), default="both")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--download", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.first_layer < 1 or args.batch_size < 0 or args.shard_size < 1 or args.max_tokens < 1 or not 0 <= args.tasks <= 100:
        parser.error("Layer, shard size and token limit must be positive; batch size must be nonnegative")
    if args.tasks and (args.start_task != 1 or args.end_task):
        parser.error("--tasks cannot be combined with a task range")
    last_task = args.tasks or args.end_task or 100
    if not 1 <= args.start_task <= last_task <= 100:
        parser.error("Task range must be within 1–100")
    if len(set(args.models)) != len(args.models):
        parser.error("Each model may be selected only once")
    if args.check:
        records = load_records(args.dataset)
        task_ids = sorted({record["task_id"] for record in records})[args.start_task - 1:last_task]
        records = [record for record in records if record["task_id"] in task_ids]
        print(f"Validated {len(records)} records across {len({record['task_id'] for record in records})} tasks; no upload or GPU launch.")
        return
    key = upload(args.dataset)
    jobs = []
    for index, model in enumerate(args.models):
        if index:
            time.sleep(15)
        script = ROOT / "extraction" / "models" / {"gemma_4_12b": "gemma.py", "granite_4_1_8b": "granite.py", "ministral_3_8b": "ministral.py", "qwen_3_5_9b": "qwen.py"}[model]
        command = [
            sys.executable, "-m", "modal", "run", str(script), "--dataset-key", key,
            "--first-layer", str(args.first_layer), "--batch-size", str(args.batch_size),
            "--shard-size", str(args.shard_size), "--condition", args.condition,
            "--max-tokens", str(args.max_tokens),
            "--tasks", str(args.tasks),
            "--start-task", str(args.start_task), "--end-task", str(args.end_task),
        ]
        if args.smoke:
            command.append("--smoke")
        jobs.append((model, subprocess.Popen(command, cwd=ROOT)))
    failures = [model for model, process in jobs if process.wait() != 0]
    if failures:
        raise SystemExit(f"Extraction failed for: {', '.join(failures)}. Completed shards are retained; rerun to resume.")
    command = [sys.executable, "-m", "modal", "volume", "get", "code-representations", key]
    if args.download:
        subprocess.run(command + [str(args.download.resolve())], check=True, cwd=ROOT)
    else:
        print(f"Download: modal volume get code-representations {key} ./activations/{key}", flush=True)


if __name__ == "__main__":
    main()
