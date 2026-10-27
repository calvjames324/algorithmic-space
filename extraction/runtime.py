import gzip
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
from functools import lru_cache
from pathlib import Path


ANCHORS = ("output_query", "return_end", "code_end", "code_mean")
SYSTEM = "Analyze the supplied function. When a function call is supplied, determine its exact return value."
CUE = "Result:"


@lru_cache(maxsize=4)
def parser(language):
    from tree_sitter import Language, Parser

    module = importlib.import_module(f"tree_sitter_{language}")
    return Parser(Language(module.language()))


def parse(code, language):
    source = code.encode()
    tree = parser(language).parse(source)
    if tree.root_node.has_error:
        raise ValueError(f"Invalid {language} syntax")
    functions = [
        node for node in tree.root_node.named_children
        if node.type in {"function_definition", "function_declaration", "function_item"}
    ]
    if len(functions) != 1:
        raise ValueError(f"Expected one {language} function")
    function = functions[0]
    body = function.child_by_field_name("body")
    parameters = function.child_by_field_name("parameters")
    if language == "cpp":
        declarator = function.child_by_field_name("declarator")
        while declarator.type != "function_declarator":
            declarator = declarator.child_by_field_name("declarator")
        parameters = declarator.child_by_field_name("parameters")
    kinds = []
    if parameters:
        for parameter in parameters.named_children:
            kind = parameter.child_by_field_name("type")
            kinds.append(kind.text.decode() if kind else "")
    skipped = {
        "function_definition", "function_declaration", "function_item",
        "lambda_expression", "lambda", "arrow_function", "closure_expression",
    }
    candidates = []
    pending = [body]
    while pending:
        node = pending.pop()
        if node.type in skipped:
            continue
        if node.type in {"return_statement", "return_expression"} and node.named_children:
            candidates.append(node.named_children[-1])
        pending.extend(node.named_children)
    if language == "rust" and body.named_children:
        tail = body.named_children[-1]
        if not tail.text.rstrip().endswith(b";") and tail.type != "let_declaration":
            candidates.append(tail)
    if not candidates:
        raise ValueError(f"No return expression in {language} function")
    endpoint = max(candidates, key=lambda node: node.end_byte).end_byte
    return len(source[:endpoint].decode()) - 1, kinds


def type_parts(kind, separator=","):
    result, depth, start = [], 0, 0
    for index, character in enumerate(kind):
        depth += character in "<(["
        depth -= character in ">)]"
        if character == separator and depth == 0:
            result.append(kind[start:index].strip())
            start = index + 1
    result.append(kind[start:].strip())
    return result


def literal(value, language, kind=""):
    if language == "python":
        return repr(value)
    if language == "javascript":
        return json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    kind = re.sub(r"\bconst\s+", "", kind).strip()
    borrowed = language == "rust" and kind.startswith("&")
    kind = re.sub(r"^&\s*(?:'\w+\s*)?(?:mut\s+)?", "", kind)
    while kind.startswith("((") and kind.endswith("))") and len(type_parts(kind[1:-1])) == 1:
        kind = kind[1:-1]
    if language == "cpp":
        kind = kind.replace("&", "").strip()
    if kind.startswith(("std::optional<", "optional<", "Option<")):
        inner = kind.split("<", 1)[1][:-1]
        if value is None:
            return "std::nullopt" if language == "cpp" else "None"
        rendered = literal(value, language, inner)
        return f"{kind}{{{rendered}}}" if language == "cpp" else f"Some({rendered})"
    if value is None:
        return "std::nullopt" if language == "cpp" else "None"
    if isinstance(value, str):
        text = json.dumps(value, ensure_ascii=language == "cpp")
        if language == "rust":
            text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda match: "\\u{" + match[1] + "}", text)
        if language == "cpp":
            return f"std::string({text})"
        return f"String::from({text})" if kind == "String" else text
    if not isinstance(value, (list, dict)):
        return str(value).lower() if isinstance(value, bool) else str(value)
    items = list(value.values()) if isinstance(value, dict) else value
    if language == "cpp":
        parts = type_parts(kind.split("<", 1)[1][:-1])
        children = parts if kind.startswith(("std::tuple<", "tuple<", "std::pair<", "pair<")) else [parts[0]] * len(items)
        if len(children) != len(items):
            raise ValueError(f"Tuple arity mismatch: {kind}")
        return kind + "{" + ", ".join(literal(item, language, child) for item, child in zip(items, children)) + "}"
    if kind.startswith("("):
        children = type_parts(kind[1:-1])
        if len(children) != len(items):
            raise ValueError(f"Tuple arity mismatch: {kind}")
        rendered = "(" + ", ".join(literal(item, language, child) for item, child in zip(items, children)) + ("," if len(items) == 1 else "") + ")"
    else:
        parts = type_parts(kind[1:-1], ";") if kind.startswith("[") else []
        inner = kind[4:-1] if kind.startswith("Vec<") else parts[0]
        prefix = "[" if kind.startswith("[") else "vec!["
        rendered = prefix + ", ".join(literal(item, language, inner) for item in items) + "]"
    return "&" + rendered if borrowed else rendered


def load_records(root, call_inputs_path=None):
    root = Path(root)
    tasks = {task["task_id"]: task for task in json.loads((root / "tasks.json").read_text())["tasks"]}
    call_inputs_path = Path(call_inputs_path) if call_inputs_path else root / "call_inputs.json"
    call_inputs = json.loads(call_inputs_path.read_text()) if call_inputs_path.exists() else None
    records = []
    for path in sorted((root / "programs").glob("*/*/*/*.json")):
        record = json.loads(path.read_text())
        task = tasks[record["task_id"]]
        cases = task["verified_examples"]
        if call_inputs is None:
            case_index = max(range(len(cases)), key=lambda index: len(json.dumps(cases[index]["input"])))
            case = cases[case_index]
        else:
            slot = f"{record['language']}_{record['implementation_id']}"
            selected = call_inputs["tasks"][record["task_id"]]["slots"][slot]
            case_index = selected["case_index"]
            case = {"input": selected["input"], "output": selected["output"]}
        endpoint, kinds = parse(record["code"], record["language"])
        values = [case["input"][kind.split(":", 1)[0].strip()] for kind in task["input_types"]]
        if len(kinds) != len(values):
            raise ValueError(f"Parameter count mismatch: {record['program_id']}")
        call = "solve(" + ", ".join(literal(value, record["language"], kind) for value, kind in zip(values, kinds)) + ")"
        if record["language"] in {"javascript", "cpp", "rust"}:
            call += ";"
        records.append({
            "program_id": record["program_id"], "task_id": record["task_id"],
            "algorithm_id": record["algorithm_id"], "language": record["language"],
            "implementation_id": record["implementation_id"], "code": record["code"],
            "call": call, "case_index": case_index, "input": case["input"],
            "expected_output": case["output"], "return_character": endpoint,
        })
    if len(records) != 1600 or len(tasks) != 100 or len({record["program_id"] for record in records}) != 1600:
        raise ValueError("Expected 100 tasks and 1,600 unique programs")
    for task_id in tasks:
        group = [record for record in records if record["task_id"] == task_id]
        if len(group) != 16 or len({record["algorithm_id"] for record in group}) != 2:
            raise ValueError(f"Incomplete task: {task_id}")
        for algorithm in {record["algorithm_id"] for record in group}:
            pairs = {(record["language"], record["implementation_id"]) for record in group if record["algorithm_id"] == algorithm}
            if pairs != {(language, variant) for language in ("python", "javascript", "cpp", "rust") for variant in ("A", "B")}:
                raise ValueError(f"Incomplete algorithm: {algorithm}")
    return records


def encode(tokenizer, record, condition, template):
    code = record["code"].rstrip()
    body = f"Read this {record['language']} function.\n\n```{record['language']}\n{code}\n```"
    if condition == "code_call":
        body += f"\n\nEvaluate this call:\n```{record['language']}\n{record['call']}\n```"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": body},
        {"role": "assistant", "content": CUE},
    ]
    chat = bool(getattr(tokenizer, "chat_template", None)) or type(tokenizer).__name__ == "MistralCommonBackend"
    fast = getattr(tokenizer, "is_fast", False)
    if chat:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, continue_final_message=True, **template)
        ids = list(encoded["input_ids"])
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, continue_final_message=True, **template) if fast else tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if fast:
            aligned = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
            if list(aligned["input_ids"]) != ids:
                raise ValueError("Native chat token IDs differ from offset token IDs")
    else:
        prompt = SYSTEM + "\n\n" + body + "\n\n" + CUE
        aligned = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True) if fast else tokenizer(prompt, add_special_tokens=True)
        ids = list(aligned["input_ids"])
        if not fast:
            prompt = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if fast:
        offsets = aligned["offset_mapping"]
    else:
        pieces = [tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False) for token in ids]
        if "".join(pieces) != prompt:
            raise ValueError("Native tokens do not exactly reconstruct the prompt; exact offsets unavailable")
        offsets, cursor = [], 0
        for piece in pieces:
            offsets.append((cursor, cursor + len(piece)))
            cursor += len(piece)
    start = prompt.index(code)
    stop = start + len(code)
    characters = [prompt.rindex(CUE) + len(CUE) - 1, start + record["return_character"], stop - 1]
    anchors = []
    for character in characters:
        matches = [index for index, (left, right) in enumerate(offsets) if left <= character < right]
        if not matches:
            raise ValueError(f"No native token covers anchor character {character}")
        anchors.append(matches[-1])
    pool = [
        index for index, (left, right) in enumerate(offsets)
        if left < stop and right > start and prompt[max(left, start):min(right, stop)].strip()
    ]
    if not pool:
        raise ValueError("Code pooling span is empty")
    return {
        "program_id": record["program_id"], "task_id": record["task_id"],
        "algorithm_id": record["algorithm_id"], "language": record["language"],
        "implementation_id": record["implementation_id"], "condition": condition,
        "prompt_format": "native_chat" if chat else "base_completion",
        "input_ids": ids, "token_count": len(ids), "anchor_indices": dict(zip(ANCHORS[:3], anchors)),
        "anchor_characters": dict(zip(ANCHORS[:3], characters)),
        "anchor_offsets": dict(zip(ANCHORS[:3], [offsets[index] for index in anchors])),
        "anchor_tokens": dict(zip(ANCHORS[:3], [tokenizer.decode([ids[index]], skip_special_tokens=False, clean_up_tokenization_spaces=False) for index in anchors])),
        "code_tokens": pool, "code_span": [start, stop],
        "call": record["call"] if condition == "code_call" else None,
        "case_index": record["case_index"] if condition == "code_call" else None,
        "input": record["input"] if condition == "code_call" else None,
        "expected_output": record["expected_output"] if condition == "code_call" else None,
        "code_hash": hashlib.sha256(record["code"].encode()).hexdigest(),
        "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
    }


def load_tokenizer(model_id, revision, cache):
    import transformers

    token = os.environ.get("HF_TOKEN")
    return transformers.AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=cache, token=token)


def load_model(model_id, loader, paths, cache):
    import torch
    import transformers
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    revision = HfApi(token=token).model_info(model_id).sha
    tokenizer = load_tokenizer(model_id, revision, cache)
    model = getattr(transformers, loader).from_pretrained(
        model_id, revision=revision, cache_dir=cache, token=token,
        dtype=torch.bfloat16, device_map={"": "cpu"}, attn_implementation="sdpa",
    )
    for path in paths:
        try:
            decoder = model.get_submodule(path)
            if hasattr(decoder, "layers") and hasattr(decoder, "embed_tokens"):
                break
        except AttributeError:
            continue
    else:
        raise ValueError("Main language decoder not found")
    del model
    decoder.eval().to("cuda")
    decoder.config.use_cache = False
    return tokenizer, decoder, revision, path


def capture(depth, states, samples):
    def hook(module, inputs, output):
        import torch

        hidden = output[0] if isinstance(output, (tuple, list)) else output
        if depth in states:
            raise ValueError(f"Layer {depth} was captured more than once")
        rows = torch.arange(len(samples), device=hidden.device)
        positions = torch.tensor([list(sample["anchor_indices"].values()) for sample in samples], device=hidden.device)
        points = hidden[rows[:, None], positions]
        pooled = torch.stack([
            hidden[index, sample["code_tokens"]].mean(dim=0, dtype=torch.float32).to(hidden.dtype)
            for index, sample in enumerate(samples)
        ])
        states[depth] = torch.cat((points, pooled[:, None]), dim=1).detach().to(device="cpu", dtype=torch.bfloat16)
    return hook


def infer(decoder, tokenizer, samples, layers, device="cuda"):
    import torch

    width = max(sample["token_count"] for sample in samples)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Native tokenizer has no padding or EOS token")
    ids = torch.full((len(samples), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for index, sample in enumerate(samples):
        count = sample["token_count"]
        ids[index, :count] = torch.tensor(sample["input_ids"], device=device)
        mask[index, :count] = 1
    states, handles = {}, []
    try:
        for layer in layers:
            handles.append(decoder.layers[layer - 1].register_forward_hook(capture(layer, states, samples)))
        with torch.inference_mode():
            decoder(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=False, output_attentions=False, return_dict=True)
        if set(states) != set(layers):
            raise ValueError("Missing decoder-layer activations")
        values = torch.stack([states[layer] for layer in layers], dim=2)
        if not torch.isfinite(values).all() or (values.float().norm(dim=-1) == 0).any():
            raise ValueError("Nonfinite or zero activation vector")
        return values
    finally:
        for handle in handles:
            handle.remove()


def run(model_id, name, loader, paths, dataset_key, first_layer, batch_size, shard_size, condition, max_tokens, volume, data_root="/data", output_root="/outputs", smoke=False, tasks=0, start_task=1, end_task=0):
    import torch
    import transformers
    from safetensors import safe_open
    from safetensors.torch import save_file

    with gzip.open(Path(data_root) / dataset_key / "records.jsonl.gz", "rt") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != 1600 or shard_size < 1 or batch_size < 1 or max_tokens < 1:
        raise ValueError("Invalid dataset or extraction settings")
    task_ids = sorted({record["task_id"] for record in records})
    if tasks and (start_task != 1 or end_task):
        raise ValueError("Task count and task range cannot be combined")
    last_task = tasks or end_task or len(task_ids)
    if not 1 <= start_task <= last_task <= len(task_ids):
        raise ValueError("Task range is outside the dataset")
    selected_tasks = task_ids[start_task - 1:last_task]
    records = [record for record in records if record["task_id"] in selected_tasks]
    tokenizer, decoder, revision, decoder_path = load_model(model_id, loader, paths, "/models")
    if not 1 <= first_layer <= len(decoder.layers):
        raise ValueError("First layer is outside the decoder")
    layers = list(range(first_layer, len(decoder.layers) + 1))
    conditions = ["code_only", "code_call"] if condition == "both" else [condition]
    limit = min(shard_size, len(records)) if smoke else len(records)
    if any(value not in {"code_only", "code_call"} for value in conditions):
        raise ValueError("Unknown prompt condition")
    template = {"enable_thinking": False} if "Qwen3.5" in model_id or "gemma-4" in model_id else {}
    settings = {
        "dataset_key": dataset_key, "model_id": model_id, "model_revision": revision,
        "decoder_path": decoder_path, "layers": layers, "conditions": conditions,
        "anchors": list(ANCHORS), "shard_size": shard_size, "max_tokens": max_tokens,
        "dtype": "bfloat16", "shape": "record,condition,anchor,layer,hidden",
        "layer_numbering": "one-based decoder blocks; layer 5 is the fifth block",
        "residual_location": "decoder block output before the model final normalization",
        "hidden_size": decoder.config.hidden_size, "records": 1600,
        "smoke": smoke, "selected_records": limit, "selected_task_ids": selected_tasks,
        "initial_batch_size": batch_size,
        "pool_rule": "mean of non-whitespace native tokens overlapping only the source-code span",
        "return_rule": "last syntactic outer-function return expression or Rust tail expression",
        "system_prompt": SYSTEM, "assistant_prefix": CUE, "template_options": template,
        "prompt_format": "native_chat" if getattr(tokenizer, "chat_template", None) or type(tokenizer).__name__ == "MistralCommonBackend" else "base_completion",
        "tokenizer": type(tokenizer).__name__, "transformers_version": transformers.__version__,
        "tokenizers_version": importlib.metadata.version("tokenizers"),
        "mistral_common_version": importlib.metadata.version("mistral-common") if type(tokenizer).__name__ == "MistralCommonBackend" else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__, "runtime_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "kernel_packages": {name: importlib.metadata.version(name) for name in ("flash-linear-attention",) if importlib.util.find_spec("fla")},
    }
    run_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    root = Path(output_root) / dataset_key / name / run_key
    root.mkdir(parents=True, exist_ok=True)
    print(f"model={name} revision={revision} layers={layers[0]}-{layers[-1]} output={root}", flush=True)
    for start in range(0, limit, shard_size):
        group = records[start:min(start + shard_size, limit)]
        stem = f"{start:04d}-{start + len(group) - 1:04d}"
        tensor_path, metadata_path = root / f"{stem}.safetensors", root / f"{stem}.jsonl.gz"
        shape = (len(group), len(conditions), len(ANCHORS), len(layers), settings["hidden_size"])
        if tensor_path.exists() and metadata_path.exists():
            with safe_open(tensor_path, framework="pt") as stored:
                valid = stored.get_slice("activations").get_shape() == list(shape)
                valid = valid and stored.metadata().get("run_key") == run_key
            with gzip.open(metadata_path, "rt") as stream:
                metadata = [json.loads(line) for line in stream]
            expected = [(record["program_id"], value) for record in group for value in conditions]
            valid = valid and [(item["program_id"], item["condition"]) for item in metadata] == expected
            if not valid:
                raise ValueError(f"Invalid existing shard: {stem}")
            print(f"resume model={name} shard={stem}", flush=True)
            continue
        samples = []
        for row, record in enumerate(group):
            for condition_index, value in enumerate(conditions):
                sample = encode(tokenizer, record, value, template)
                sample.update(row=row, record_index=start + row, condition_index=condition_index, model_id=model_id, selected_layers=layers)
                if sample["token_count"] > max_tokens:
                    raise ValueError(f"{sample['program_id']} exceeds {max_tokens} tokens; no truncation is permitted")
                samples.append(sample)
        ordered = sorted(samples, key=lambda sample: sample["token_count"])
        values = torch.empty(shape, dtype=torch.bfloat16)
        position, size = 0, batch_size
        while position < len(ordered):
            batch = ordered[position:position + size]
            try:
                captured = infer(decoder, tokenizer, batch, layers)
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                size = max(1, size // 2)
                torch.cuda.empty_cache()
                print(f"reduce model={name} batch_size={size}", flush=True)
                continue
            for sample, activation in zip(batch, captured):
                values[sample["row"], sample["condition_index"]] = activation
                sample["batch_size"] = len(batch)
            position += len(batch)
            print(f"model={name} shard={stem} prompts={position}/{len(ordered)} batch_size={len(batch)}", flush=True)
        save_file({"activations": values}, str(tensor_path) + ".tmp", metadata={"run_key": run_key, "model_id": model_id})
        with gzip.open(str(metadata_path) + ".tmp", "wt") as stream:
            for sample in samples:
                stream.write(json.dumps(sample, separators=(",", ":")) + "\n")
        os.replace(str(tensor_path) + ".tmp", tensor_path)
        os.replace(str(metadata_path) + ".tmp", metadata_path)
        volume.commit()
    manifest = dict(settings, complete=not smoke and len(records) == 1600, selection_complete=True, processed_records=limit, run_key=run_key, normalized_depth=[layer / len(decoder.layers) for layer in layers], peak_gpu_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0)
    temporary = root / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(root / "manifest.json")
    volume.commit()
    status = "smoke_complete" if smoke else "complete"
    print(f"{status} model={name} records={limit}/1600 prompts={limit * len(conditions)} output={root}", flush=True)
    return str(root.relative_to(output_root))
