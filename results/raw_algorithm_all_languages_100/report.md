# Raw algorithm signal across four languages

**100 tasks · 1,600 programs per model · Gemma 4 12B, Granite 4.1 8B, and Ministral 3 8B**

This is an **untrained raw-activation analysis**. It uses code-mean residual vectors at every extracted decoder layer, comparing code-only and code-plus-call prompts. Every program acts as a query. For each query, the six A/B implementations of its algorithm in the **other three languages** are its positive supports; the six implementations of the other algorithm for the **same task** are its hard-negative supports. The query is correct when its mean cosine to positives exceeds its mean cosine to hard negatives. Thus there are **1,600 four-language queries per model per layer**, and each of the 12 directed language comparisons has 400 queries. Chance for the conditional two-algorithm choice is approximately 50%.

![All-language accuracy across layers](figures/accuracy.svg)

*Figure 1. Overall raw-vector accuracy over all 100 tasks. Shading is a 95% bootstrap interval obtained by resampling tasks, not individual queries. The vertical marker is layer 29, selected in the earlier Gemma validation analysis. The models have different decoder depths: 48, 40, and 34 layers. Highest points on these full-data curves are exploratory.*

![Accuracy by query language across layers](figures/query_languages.svg)

*Figure 2. Code-plus-call/code-mean accuracy broken out by query language, with the other three languages pooled as support. Each line uses 400 queries per layer. Rust is included on equal footing with Python, JavaScript, and C++.*

![Directional language pair accuracy](figures/language_matrix.svg)

*Figure 3. At fixed layer 29 in the code-plus-call condition, each cell uses one query language and one different support language (two A/B programs for each candidate algorithm); 400 queries per non-diagonal cell. Blank cells are same-language comparisons, which this cross-language analysis excludes.*

## Scores

| Model | Prompt condition | Accuracy at fixed layer 29 | Exploratory best layer · accuracy |
| --- | --- | ---: | ---: |
| Gemma 4 12B | Code only | 94.63% (1514/1600) | 29 · 94.63% |
| Gemma 4 12B | Code + call | 94.56% (1513/1600) | 28 · 94.75% |
| Granite 4.1 8B | Code only | 92.00% (1472/1600) | 28 · 92.81% |
| Granite 4.1 8B | Code + call | 92.00% (1472/1600) | 28 · 92.75% |
| Ministral 3 8B | Code only | 88.38% (1414/1600) | 21 · 94.50% |
| Ministral 3 8B | Code + call | 88.38% (1414/1600) | 21 · 94.44% |

For the **code-plus-call/code-mean** category at fixed layer 29, Gemma scores **94.56%**, Granite **92.00%**, and Ministral **88.38%**. That fixed layer is near the end of Ministral's shorter decoder. Its full-data curve instead peaks at **layer 21, 94.44%** (exploratory, selected on the same 100 tasks). This is why comparing only layer 29 would understate Ministral's available raw signal. The code-only and code-plus-call curves nearly coincide: their largest accuracy differences at any layer are **0.38**, **0.25**, and **0.19** percentage points for Gemma, Granite, and Ministral. The pooled code tokens occur *before* the call in the causal prompt, so they cannot encode the later input. These conditions are not independent evidence of call-conditioned algorithm reasoning.

The Gemma calculation reproduces the previous 15-task Rust baseline exactly: **54/60 = 90%** at layer 29 for either code-mean condition. All 1,600 program source hashes match across the three models. All Modal runs checked for finite, nonzero vectors at every layer and condition. Gemma used the canonical matched-input activation set; Granite and Ministral used the earlier complete 100-task extraction. Their code is identical, and differences in later call inputs cannot causally affect the earlier code-mean tokens. Prompt formats and model tokenizers differ, so compare **ranking accuracy**, not raw cosine-margin magnitudes, across models.

This is a conditional comparison with the task and its two candidate algorithms supplied as labeled support. It does **not** prove a dedicated algorithm-equivalence subspace. Both algorithms can differ in length, operators, complexity, and library calls; raw similarity could use these correlates. The all-100-task curves are descriptive, not a fresh held-out test, and the 1,600 queries share only 100 independent tasks.

Source data: [Gemma results](gemma_4_12b.json), [Granite results](granite_4_1_8b.json), [Ministral results](ministral_3_8b.json). Computation: [raw_language_matrix.py](../../analysis/raw.py). [Gemma/Granite Modal run](https://modal.com/apps/d4js2468/main/ap-oTlbfvMduNzw90ylxVZ0CM), [Ministral Modal run](https://modal.com/apps/d4js2468/main/ap-4Mfoid0zJfQRmGnLO4bK0X).
