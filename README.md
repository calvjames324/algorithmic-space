# Algorithmic Space

Experiments on whether language-model residual states contain shared information about the algorithm used by programs written in different languages. This repository contains the code behind the research report, the saved analysis results, and the original probe procedures. The actual dataset is not distributed in this repository.

The operational hypothesis is that implementations of the same task **and the same algorithm** can be identified across languages and control-flow changes through raw geometry or a compact linear readout. A second analysis asks whether different algorithms for the same task share task information. These are different hypotheses and use different evaluations.

The current evidence is correlational. Successful retrieval does not establish that these directions cause model behavior, that algorithm labels define exact computational equivalence, or that surface statistics have been eliminated.

Start with the [report and figure index](reports/index.html), or open the [complete research report](reports/experiment_report.html). The repository includes saved figures, measurements and experiment/research HTML reports. Figures remain beside their experiment measurements in `results/`; the index links them without duplicating them.

## Layout

```text
data/          local-only task contracts, programs and matched calls; ignored by Git
activations/   BF16 tensors, compressed metadata, manifests; ignored by Git
src/           copied callable hook/trace library, model adapters and core
extraction/    prompt/anchor logic, Modal model entrypoints, download and audit
analysis/      cosine, CKA, RSA, PCA, cPCA, retrieval, nulls and plotting
probes/        shared loss/evaluation, historical training runs and plotting
results/       saved JSON/JSONL measurements and figures
reports/       report/figure index, self-contained research report and refresh script
experiments.json  recorded revisions, activation runs, splits and settings
```

## Environment

Use Python 3.13 and uv from this repository root:

```sh
uv sync --frozen
uv run python -m extraction.run --check
```

`uv.lock` pins the local environment. Modal containers retain their own original dependency pins: native extraction uses Python 3.13, Torch 2.14.0, Transformers 5.17.0, Safetensors 0.8.0 and the four Tree-sitter grammars; the metric/probe containers use Python 3.12, Torch 2.6.0 and Safetensors 0.5.3. Local analysis uses Torch 2.13.0 and Transformers 5.13.1. Cloud dependencies are declared in the corresponding runner modules.

Modal authentication uses your existing local Modal profile (`uv run modal profile current`). No credentials or model weights are included in Git. Gated model access may require `HF_TOKEN` in the Modal execution environment. Extraction resolves a Hugging Face revision at startup and saves its SHA; historical revision SHAs are recorded in `experiments.json` and manifests. Resolving the latest checkpoint can produce a different run if upstream weights change.

## Dataset

The dataset itself is excluded from Git and is not included in repository downloads. The following describes the local data layout expected by the scripts. To rerun extraction, supply the task contracts, selected program records and call inputs under `data/`. Saved-result plotting does not require these source records.

In the local experiment, `data/tasks.json` contains 100 contracts. `data/programs/<task>/<algorithm>/<language>/<A|B>.json` contains the selected programs:

```text
100 tasks × 2 algorithms × 4 languages × 2 implementations = 1,600 programs
```

The languages are Python, JavaScript, C++ and Rust. Each task has 16 programs; each task/algorithm group has eight programs. A/B changes control flow while aiming to preserve the algorithm. Different algorithms target the same task behavior; for example, duplicate detection by pairwise comparisons versus sorting followed by adjacent comparisons.

Task descriptions, algorithm labels and complexity annotations are excluded from activation prompts. Every function has the neutral name `solve`. User-defined argument/local names are unrelated nine-letter strings, disjoint across realizations within a task. These controls reduce naming shortcuts; they do not equalize token counts, operators, APIs, AST structure or complexity.

`data/call_inputs.json` defines eight distinct input slots per task, one per language/A-B combination. Both algorithms receive the same input in a corresponding slot. Positives across slots therefore have different inputs, while a corresponding algorithm contrast has matched input. Examples and targeted oracle checks support program correctness; exhaustive equivalence is not established.

The supplied calls are ready for extraction. Regenerating them with `extraction/prepare_calls.py` additionally requires Node.js, `g++` with C++17 support, and `rustc` with the 2021 edition; uv manages the Python dependencies only. A one-task preparation run was verified during migration.

## Activation extraction

| Model key | Checkpoint | Blocks | Hidden width | Default GPU |
|---|---|---:|---:|---|
| `gemma_4_12b` | `google/gemma-4-12B` | 48 | 3,840 | L40S |
| `granite_4_1_8b` | `ibm-granite/granite-4.1-8b` | 40 | 4,096 | L4 |
| `ministral_3_8b` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | 34 | 4,096 | L4 |
| `qwen_3_5_9b` | `Qwen/Qwen3.5-9B` | 32 | 4,096 | L4 |

The native tokenizer determines token IDs and boundaries. Gemma is a base checkpoint using completion formatting; the other models use native chat templates. Qwen thinking is disabled. This prompt difference is a factor when comparing models.

Each record has `code_only` and `code_call` prompts. Prefill forwards run with BF16 weights under inference mode. The language decoder is called directly; no answer generation, LM-head logits, KV cache or attention weights are stored. Hooks capture post-residual decoder-block outputs from **block 5 through the final block**, before the final normalization. Block numbers are one-based.

The saved anchor order is:

1. `output_query`: native token covering the colon in the final assistant `Result:` cue.
2. `return_end`: token covering the last character of the final syntactic outer-function return expression, or Rust tail expression. It is not selected by executing a branch.
3. `code_end`: final non-whitespace source-code character's token.
4. `code_mean`: FP32 mean over native token states overlapping non-whitespace source code, subsequently saved in BF16.

The call follows the source code. Consequently the source-based summaries (`return_end`, `code_end`, `code_mean`) cannot read it; `output_query` can. Near-identical code means across prompt conditions are a causal-prefix control, not independent call-conditioned reasoning evidence. Boundary tokens can overlap a code-span edge.

Each shard has at most 32 programs. Its tensor is:

```text
activations[program, condition=2, anchor=4, saved_layer, hidden]
```

For the complete 1,600-program dataset, saved-layer counts are 44 / 36 / 30 / 28 for Gemma / Granite / Ministral / Qwen. JSONL.gz metadata stores program/task/algorithm/language/A-B IDs, row order, exact input IDs, token counts, anchor indices and offsets, pooling indices, hashes, and call/input/output information. Expected outputs are metadata only. Manifests record checkpoint revision, tokenizer/runtime, shapes and completion state. Hooks slice/pool immediately, transfer only selected summaries to CPU, and are removed after the forward.

```sh
uv run python -m extraction.run --check
uv run python -m extraction.run --models granite_4_1_8b --tasks 1 --smoke
uv run python -m extraction.run --models gemma_4_12b granite_4_1_8b ministral_3_8b qwen_3_5_9b --batch-size 20
uv run python -m extraction.download --list
uv run python -m extraction.download --models gemma_4_12b
uv run python -m extraction.audit --repair
```

`extraction/run.py` uploads the dataset once and launches model entrypoints. The final command prints its download command. Existing canonical volumes are `code-datasets`, `huggingface-models`, and `code-representations`. Completed shards are resumed, and overlong prompts fail rather than truncate. OOM retries reduce batch size. GPU execution incurs Modal charges.

The copied historical runs retain their original IDs. Dataset key `6ae2285b805b49ad` contains the original four-model extraction, whose call condition reused one task input across its programs; `c996defb0fd44c01` contains Gemma's revised eight-slot call design. The code is identical across these sets. Task-cPCA historically used the original extraction. The later Gemma probes and structural analyses use revised Gemma activations; Granite/Ministral code-mean analyses use the original extraction. The later call tokens cannot affect preceding code states. Local paths normalize all runs to `activations/<dataset_key>/models/<model>/<run>/` without rewriting their metadata.

## Callable extraction library

`src/hooks.py` provides `HookPoint`: a callable receives a tensor and hook point, and can record it or return a replacement. `src/trace.py` provides `ActivationTrace` for collection, optional transformation, detach/clone and CPU transfer. `src/models/` and `src/core/` preserve the existing model profiles and library dependencies. This library is copied as a package, including adapters excluded by the old repository's broad ignore rule.

The production native-Hugging-Face extraction path is `extraction/runtime.py`: `encode` identifies native-token anchors, `capture` builds the hook callable, and `infer` registers it on selected decoder blocks and removes it in a `finally` block. These native hooks preserve model-specific residual updates and embedding injections. The copied custom model implementation is not substituted for the native Hugging Face decoder during these experiments.

## Direct metrics

All analysis modules are in `analysis/`. Calculation, orchestration and plotting are separate.

| Module | Calculation |
|---|---|
| `cosine.py` | L2 normalization and normalized within-task algorithm differences |
| `cka.py` | Centered linear Gram matrices and kernel alignment |
| `rsa.py` | Ranked pairwise cosine-distance geometry for Spearman RSA |
| `pca.py` | Alpha-zero PCA controls using the same foreground definitions |
| `cpca.py` | Task-cPCA and algorithm-contrast cPCA; two distinct procedures |
| `retrieval.py` | Conditional algorithm choice and 20-way task retrieval |
| `structure.py` | Modal/local structural analysis across layers |
| `raw.py` | All-task, cross-language raw algorithm discrimination |
| `null.py`, `bootstrap.py`, `controls.py` | Shuffled grouping and task-level bootstrap |
| `plot.py`, `plot_structure.py`, `plot_raw.py`, `plot_cpca.py` | Saved-result figures |

**Algorithm-contrast structure.** For each task/language, average A/B per algorithm, subtract algorithm 2 from algorithm 1, and normalize. Cross-language cosine compares these contrast directions. CKA compares centered 100-task Gram matrices across language pairs. RSA correlates the ranked distances across those task contrasts. There are six language pairs. The null shuffles task alignment across languages 64 times. A/B reliability is reported separately. The structural curves use all 100 tasks descriptively.

**Algorithm-contrast cPCA.** Foreground is variation in algorithm contrasts. Background is language and A/B variation within algorithms. The original procedure uses 16 dimensions, alpha 1, and a 70/15/15 task split. Alpha-zero is the corresponding PCA control. Evaluation asks which of two algorithms supplied for the same task has higher mean cross-language similarity.

**Raw conditional discrimination.** Each of 1,600 programs is compared with six same-algorithm examples in the other three languages and six other-algorithm examples of the same task. A query succeeds when mean positive cosine exceeds mean hard-negative cosine. Chance is about 50%; peaks on the all-100-task layer curves are exploratory.

**Task-cPCA.** A separate 60/20/20 split is stratified by input/output signatures. Normalize vectors, subtract training-only language means and then the training global mean. Learn directions from between-training-task covariance minus alpha times within-task covariance, scaling alpha by a trace ratio. Search dimensions 8/16/32/48 and alpha 0/.25/1/4. Validation selects exact-type top-1, then unrestricted top-1 and lower dimension. For each held-out query, prototypes use six opposite-algorithm programs in the other three languages; retrieve its task among 20 candidates. There are 320 queries and 20 independent test tasks. Report unrestricted top-1, MRR and signature-restricted retrieval. Code-mean controls include task-mean PCA and shuffled training-task groups.

These metrics answer different questions. Two-way accuracy, 20-way task top-1 and global Recall@7 are not interchangeable.

```sh
uv run python -m analysis.run --metric structure --models gemma_4_12b granite_4_1_8b ministral_3_8b
uv run python -m analysis.run --metric raw --models gemma_4_12b granite_4_1_8b ministral_3_8b
uv run python -m analysis.run --metric cpca --models gemma_4_12b granite_4_1_8b ministral_3_8b qwen_3_5_9b
uv run python -m analysis.run --metric structure --backend local --models granite_4_1_8b
uv run python -m analysis.controls bootstrap --models granite_4_1_8b
uv run python -m analysis.controls null --models granite_4_1_8b
uv run python -m analysis.plot
```

`structure`, `raw` and cPCA have Modal execution paths. Local full-data analysis can be CPU-intensive. `analysis.plot` only reads saved measurements, so it can reproduce the report figures without loading all activations.

## Probe method

Each head is a bias-free matrix `W[hidden, output]`. Inputs and outputs are L2-normalized:

```text
u_i = h_i / ||h_i||
z_i = (u_i W) / ||u_i W||
s_ij = dot(z_i, z_j) / temperature

P_i = sum exp(s_ij) over positives
H_i = hard_weight * mean exp(s_ij) over same-task other-algorithm examples
S_i = soft_weight * mean exp(s_ij) over other-task examples
loss_i = log(P_i + H_i + S_i) - log(P_i)
```

`probes/loss.py` implements the stable log-sum-exp form. The loss averages over queries and sums independent head losses for batched optimization. This is the original **group-balanced multi-positive objective**: positives are summed, negative groups averaged. It is not standard per-positive supervised InfoNCE. It rewards positive-pool mass and does not independently force every positive to be close. No orthogonality penalty, unit-sphere penalty, PCA preprocessing or learned preprocessing probe is used. L2 normalization already puts output vectors on the unit sphere; no affine bias is trained.

Tasks are shuffled with seed 1729 and split 70 train / 15 validation / 15 test, as recorded in `experiments.json`. Rust is excluded from both fitting and validation. Each update samples eight training tasks and all Python/JavaScript/C++ A/B examples of both algorithms: **96 programs**, drawn repeatedly from **840 distinct training programs**. Per query: five positives, six hard negatives, 84 soft negatives. The model never sees the test task programs as training examples.

Matrices use orthogonal initialization and Adam at learning rate 0.001 for 400 updates. Checkpoints are selected by non-Rust validation two-way algorithm accuracy, with positive-minus-hard similarity breaking ties. Global-retrieval reports choose layer/setting using non-Rust validation Recall@5. Raw baselines select their own layer using validation. Individual runner modules preserve the original batching and random-seed behavior; the latest replication runner did not explicitly seed Torch initialization, so exact rerun weights are not guaranteed.

| Run | Representations | Layers | Widths | Fits | Validation cadence |
|---|---|---|---|---:|---|
| Gemma initial pairwise | code-only/mean, code-call/mean, code-call/Result | 15–48 | 128, 256 | 204 | 25 steps |
| Gemma full-gallery run | same three families | 15–48 | 128, 256 | 204 | 25 steps |
| Granite replication | code-only/mean | 5–40 | 256 | 108 | 50 steps |
| Ministral replication | code-only/mean | 5–34 | 256 | 90 | 50 steps |

Gemma batches up to 100 heads together, grouped by output width. The latest replication batches all 198 heads together on L40S. Its three settings are `(temperature=.07, hard_weight=1)`, `(.05, 1)`, and `(.07, 2)`; soft weight is 1. Qwen does not have a probe run in this report.

**Evaluation.** The two-way test uses 60 Rust queries: 15 unseen tasks × two algorithms × A/B. A query succeeds if mean cosine to six same-algorithm non-Rust supports exceeds mean cosine to the six same-task other-algorithm supports. The task is supplied through its labeled candidate groups.

The stricter global test ranks **all 1,599 other programs** for each Rust query. Its seven positives are the other programs with the same task and algorithm, including the other Rust A/B realization. Recall@7 is `positive hits in top 7 / 7`, averaged over queries; it is not binary accuracy. Also report hit-count histograms, 6/7-or-better rate, all-7 rate, positive/hard/soft cosine dissimilarity `1-cosine`, and hard-pair AUC. Uncertainty resamples the 15 tasks, not the 60 dependent queries. A token-length baseline is available for Gemma.

```sh
uv run modal run probes/gemma_pairwise.py --dataset-key c996defb0fd44c01 --heldout-language rust
uv run modal run probes/gemma.py --dataset-key c996defb0fd44c01 --heldout-language rust
uv run modal run probes/train.py --dataset-key 6ae2285b805b49ad

uv run python -m probes.plot_gemma --journal results/algorithmic_infonce_gemma4_12b/trained.jsonl --baseline results/algorithmic_infonce_gemma4_12b/raw_baseline.json --summary results/algorithmic_infonce_gemma4_12b/run_summary.json
uv run python -m probes.plot_retrieval results/algorithmic_global_retrieval_gemma4_12b/heldout_rust.jsonl results/algorithmic_global_retrieval_gemma4_12b/length_control.json results/algorithmic_global_retrieval_gemma4_12b
uv run python -m probes.plot results/algorithmic_global_probes_granite_ministral/results.jsonl results/algorithmic_global_probes_granite_ministral
uv run python -m probes.plot_combined
uv run python reports/build.py
```

The original first Gemma pairwise run did not save fitted matrices. The later Gemma global run and latest 8B replication save matrices on the `code-representations` Modal volume; the local results include their weight-file references. Weights are excluded from Git if downloaded to `weights/`.

## Report and verification

Open `reports/experiment_report.html`; it embeds all figures. Plotting scripts recompute figures from recorded metrics; `reports/build.py` refreshes the embedded figures while preserving the historical prose. Update that prose when interpreting a new run.

`results/migration/` records the port verification, Modal run links and activation checksums. Temporary smoke tests cover extraction/callable hooks, metrics, GPU optimization/evaluation, serialization and plotting. They are removed after successful execution as requested. Tiny tests establish that the new paths and workflows execute; they do not prove every full model, dataset sample or hyperparameter run correct.

An earlier local Gemma download contained zeroed activation rows. The migration checked all 254 canonical tensor shards (18.5 GB decimal), confirmed finite and nonzero vectors throughout, and compared local tensor/metadata SHA-256 values. Eleven damaged Gemma shards in this repository were replaced from Modal. Real-layer raw discrimination, CKA and RSA then matched the saved measurements for all three main models. Original source files are retained. Activation files and virtual environments stay out of Git; reports and measurements remain tracked.
