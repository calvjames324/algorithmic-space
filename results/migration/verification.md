# Port verification — 16 October 2026

The repository was copied into `/Users/calvinjames/projects/personal/algorithmic-space` and tested from that root using its uv-managed Python 3.13 environment.

## Completed checks

- Dataset loader: 100 task contracts and 1,600 unique programs; every program byte-identical to its selected source record. Aggregate digest of sorted program paths/content: `5841ce9a78ae05e59b4ecb0a14f515d06ed8fcfa4cc4acae9ca92ffd3a14a3cb`.
- Extraction and callable API: Modal L4, tiny native Gemma/Granite/Mistral/Qwen decoders; four anchors at blocks 5–6, BF16 tensor shape `[2,4,2,32]`; hook removal, prompt alignment, four-language parsing and Safetensors round trip passed. [Modal run](https://modal.com/apps/d4js2468/main/ap-g480axAA4sBO69eMxiQSGA).
- Metrics: Modal CPU checks for cosine, CKA, RSA, both PCA/cPCA basis families, conditional algorithm discrimination and 20-way task retrieval passed. [Modal run](https://modal.com/apps/d4js2468/main/ap-X8gCnfmix4nyycfIlWcULQ).
- Assembled structural metrics and all-language raw discrimination also passed in the expanded fixture. [Modal run](https://modal.com/apps/d4js2468/main/ap-vvAKvP9iyt1M5DiXsofGbE).
- Task-cPCA image/path check: the production Modal image loaded 100 contracts from `/workspace/data/tasks.json`, located 1,600 canonical Granite metadata rows across 51 shards, and executed `python -m analysis.cpca --help`. [Modal run](https://modal.com/apps/d4js2468/main/ap-AtvUoDlULKyX8E1pqL0wGd).
- Probe training: Modal L4, two optimizer steps through each of the original Gemma pairwise, Gemma global and Granite/Ministral training paths; finite gradients, 60 held-out Rust queries, weight shape `[1,32,8]`, checkpoint round trip passed. The all-equal-score loss was `0.3364715576`, matching `log(1.4)`. [Modal run](https://modal.com/apps/d4js2468/main/ap-s0zAaJQK9iGPffHdiUUke8).
- Plotting: all analysis plots, initial Gemma probe plots, Gemma global retrieval plots, Granite/Ministral plots and combined three-model comparisons regenerated from copied JSON/JSONL outputs.
- Regenerated saved JSON summaries equal the original summaries. No full probe retraining or full pretrained-model extraction was needed for these checks.
- Direct comparisons against the original functions passed for normalization, CKA, RSA, the algorithm-cPCA subspace, the probe loss and its gradients.
- Call preparation executed all four language implementations for task_001 and validated eight distinct input slots.
- Real activation regression: raw discrimination, CKA and RSA matched the recorded measurements at Gemma layer 28, Granite layer 27 and Ministral layer 21. See `real_slice_regression.json`.
- Activation integrity: all 254 canonical tensor shards (18,507,412,328 bytes) contained finite, nonzero vectors. Local tensor and metadata hashes matched after replacing 11 damaged revised-Gemma tensor shards. See `activation_integrity.json`. [Modal audit](https://modal.com/apps/d4js2468/main/ap-mwjDpEr5v6QcBVLEor9BWa).

The checks found and corrected a missing cPCA seed after function relocation, a temporary fixture's incorrect assumption about the original pairwise return value, same-file copy errors in plotting entrypoints, and a pre-existing bound-method comparison bug in callable hook removal.

Canonical activation hashes and any repaired local downloads are recorded separately in `activation_integrity.json`. The original residual-lens repository and its files are retained.

Temporary `test.py` files are removed after verification as requested. Passing small smoke checks verifies the transferred execution paths; it does not exhaustively verify all program semantics or guarantee full-scale GPU execution for every configuration.
