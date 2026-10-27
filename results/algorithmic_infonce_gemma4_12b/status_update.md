> **Migration update, 16 October 2026:** algorithmic-space activations were hash-verified and 11 damaged Gemma shards replaced. Older local-copy warnings refer to the source repository. See [verification](../migration/verification.md).

# Algorithm identity across programming languages

**Status update · Gemma 4 12B · held-out Rust test**

This experiment asks whether a linear readout of Gemma's hidden states can identify **which algorithm** a program uses, even when the program is written in another language or with different control flow. The trained heads distinguish algorithms on unseen tasks. The corrected raw baseline also performs strongly, so much of the signal is already accessible before training.

> **Raw baseline independently rerun on 11 October 2026.** The fresh run read the canonical Modal activation volume and checked for zero vectors in all **102 layer/condition/anchor configurations**. Selecting layers on validation, raw code-mean vectors scored **54/60 (90.0%)** on held-out Rust, both with and without the call; the raw Result: anchor scored **39/60 (65.0%)**. The newly downloaded JSON is byte-for-byte identical to the earlier corrected baseline, so the plotted raw curves did not change. An older comparison used a damaged local activation download and understated raw performance; the trained heads used the intact Modal data. The damaged local bundle still needs replacement.

## Dataset and model

The selected corpus has **100 coding tasks** and **1,600 programs**. Each task has two algorithms that satisfy the same input/output contract; each algorithm has an A and B control-flow variant in **Python, JavaScript, C++, and Rust**. That is 2 algorithms × 2 implementations × 4 languages = **16 programs per task**, or **8 per algorithm**. For example, the duplicate-detection task pairs a pairwise comparison algorithm with sorting followed by an adjacent comparison. The tasks span arrays, strings, searching, counting, and related computations.

**Controls against easy grouping.** The generation prompts omitted algorithm labels and meaningful argument names. Instead, argument and local names were drawn from separate banks of meaningless nine-letter strings, such as `qmivuvlkc` and `kbaxvgqed`. An audit of the selected records found no overlap in recorded user-defined names among the 16 programs within a task; all 15,736 recorded non-built-in identifier instances have nine letters. The function name is deliberately **not** randomized: every program uses the same neutral `solve`, so that word cannot distinguish either algorithm. The activation prompts contain the program and, in the call condition, its call—not the task description, algorithm label, complexity annotation, or dataset metadata. Thus two same-algorithm programs do not get to match merely by sharing revealing variable names or a written algorithm label.

Each task has eight distinct call inputs, one per language/implementation slot. The two algorithms receive **the same input in the corresponding slot**, while positive examples across slots use different inputs. In the test, the hard-negative support programs also solve **the same task**, with the same input/output contract and the same set of languages as positive support. Task wording, signature, language membership, and a repeated call input therefore cannot by themselves separate the two candidate algorithms. A/B variants were curated to vary control flow, and cross-language positives vary syntax substantially. These controls do **not** equalize source length, operators, library calls, or other algorithm-correlated surface patterns.

The program records carry example-level validation, supplemented by targeted oracle checks; their correctness is **not proven for every possible input**.

The model is **google/gemma-4-12B**, revision **023679ed352de9bb66cc873c9009ce3482585c08**, run unquantized in BF16. The extracted residual stream has width **3,840**. This is the base checkpoint: the prompt is a plain completion with an instruction prefix and a final **Result:** cue, not a native chat template. Extraction was teacher-forced prefill; it did not generate an answer.

### One task, several realizations

Task task_001 asks: *Determine whether an integer array repeats a value.* The first three snippets implement the same pairwise scan with different syntax and control flow. The fourth solves the same task by sorting a copy first, so it is a hard negative for the pairwise group.

**Pairwise scan · Python A**

<pre><code>def solve(qmivuvlkc):
    for kbaxvgqed in range(len(qmivuvlkc)):
        for vggkfoeba in range(kbaxvgqed + 1, len(qmivuvlkc)):
            if qmivuvlkc[kbaxvgqed] == qmivuvlkc[vggkfoeba]:
                return True
    return False
</code></pre>

**Pairwise scan · Python B**

<pre><code>def solve(siwzgpawm):
    ibciqoezu = 0
    while ibciqoezu &lt; len(siwzgpawm):
        sbnwlvtms = ibciqoezu + 1
        while sbnwlvtms &lt; len(siwzgpawm):
            if siwzgpawm[ibciqoezu] == siwzgpawm[sbnwlvtms]:
                return True
            sbnwlvtms += 1
        ibciqoezu += 1
    return False</code></pre>

**Pairwise scan · Rust A**

<pre><code>fn solve(seirszblv: &amp;[i64]) -&gt; bool {
    seirszblv.iter().enumerate().any(|(glubpvvnp, &amp;feqeuddam)| {
        seirszblv[glubpvvnp + 1..]
            .iter()
            .any(|&amp;hqctggbyg| feqeuddam == hqctggbyg)
    })
}</code></pre>

**Sort adjacent · Python A**

<pre><code>def solve(shgxhltco):
    jjxugmpwr = sorted(shgxhltco)
    for unemagbvn in range(len(jjxugmpwr) - 1):
        if jjxugmpwr[unemagbvn] == jjxugmpwr[unemagbvn + 1]:
            return True
    return False</code></pre>


The full pairwise positive set contains Python A/B, JavaScript A/B, C++ A/B, and Rust A/B. One matched call slot is Python A with **solve([3, 1, 3])**; another is Rust A with **solve(&[4, 2, 4]);**. These inputs differ between slots but are reused for the sorting algorithm within each slot. The calls illustrate the dataset structure; this example task belongs to validation, not the held-out test tasks.

## Activations and anchors

The extraction saved the output of every main decoder block from **layer 5 through 48**, before the final model normalization. Each record has two prompt conditions: code alone, or code followed by one function call. The native Gemma tokenizer determined all token positions.

Four anchors were saved: **output_query**, the token covering the colon in Result:; **return_end**, the last token of the outer function's final return expression; **code_end**, the final non-whitespace code token; and **code_mean**, the mean over non-whitespace model tokens overlapping the source code. This probe experiment used only three condition/anchor pairs: **code-only/code-mean**, **code-plus-call/code-mean**, and **code-plus-call/output-query**. Return-end and code-end were available but were not trained here.

The code-mean token positions precede the optional call. In a causal decoder, they cannot contain information from that later call. The two code-mean conditions are therefore closely related measurements, not independent evidence of call-conditioned reasoning. In the canonical data at layer 24, **47.4%** of paired code-mean vectors are exactly equal, and their mean absolute coordinate difference is **0.0010**.

## Probe objective and training

Each head is a **linear matrix without bias**. It maps the 3,840-dimensional activation to either **128 or 256 dimensions**. The bottleneck asks whether a compact linear readout can retain the algorithm distinction and discard some unrelated variation. It does not, by itself, prove the head found a semantic circuit. There are **491,520** trainable values in a 128D head and **983,040** in a 256D head.

Both input activations and projected vectors are L2-normalized. For every query in a training batch, the other **5** programs of the same task and algorithm are positives. The **6** programs of the same task using the other algorithm are hard negatives. The **84** programs from the other seven tasks are soft negatives. Rust is held out, so each training algorithm contributes **6**, rather than all eight, realizations: three languages × A/B.

<pre><code>u_i = h_i / ||h_i||
z_i = (u_i W) / ||u_i W||
score(i,j) = dot(z_i, z_j) / 0.07

P_i = sum over 5 positives of exp(score(i,j))
H_i = mean over 6 hard negatives of exp(score(i,j))
S_i = mean over 84 soft negatives of exp(score(i,j))

loss_i = log(P_i + H_i + S_i) - log(P_i)</code></pre>

The implemented loss averages **loss_i** over the 96 queries in the batch, then sums independent head losses for batched optimization. Hard and soft terms each have weight **1.0**. The positive term is a **sum**, whereas each negative pool is a **mean**; this gives the two negative pools similar overall scale despite their different sizes. Because the five positive terms are summed, this is not a standard per-positive InfoNCE loss. No orthogonality, norm, or other learned preprocessing penalty was used.

Tasks were shuffled with seed **1729** and split **70 training / 15 validation / 15 test** by task. Rust was excluded from fitting and validation. Every step sampled **8 of the 70 training tasks**, then included every Python, JavaScript, and C++ implementation of both algorithms for those tasks: 8 × 2 × 3 × 2 = **96 programs**. This uses **840 distinct training programs** over repeated batches.

Every head began with an **orthogonally initialized 3,840 × 128 or 3,840 × 256 matrix**. Optimization used **Adam, learning rate 0.001, 400 steps**, and temperature **0.07**. The code checked validation every **25 steps** and retained each head's checkpoint with the highest validation accuracy, breaking ties by positive-minus-hard similarity. Heads were vectorized in groups of at most **100**.

The sweep is **34 layers (15–48) × 3 condition/anchor pairs × 2 output widths = 204 trained heads**. Each width has 102 heads, executed in GPU groups of 100 and 2. The model itself was frozen throughout.

## Validation and test rule

Validation used the **15 validation tasks** and queries in Python, JavaScript, and C++. For each query, support came from the other two training languages: **4 same-algorithm** and **4 other-algorithm** programs. There were **180 validation queries** per head. Validation selected checkpoints and, for the comparisons below, the reported layer separately for each method.

The test used **15 entirely unseen tasks**. For each task, the **4 Rust programs**—two algorithms × A/B—became queries, giving **60 queries** total. For a Rust query, the score for each candidate algorithm is the average cosine similarity to its **6 Python/JavaScript/C++ programs** from the same task. A query is correct when the mean similarity to its own algorithm is **strictly greater** than the mean similarity to the other algorithm; ties are wrong. For example, means of 0.72 to six pairwise-scan programs and 0.54 to six sorting programs would count as correct for a Rust pairwise-scan query. These numbers are illustrative.

The exact held-out test tasks are: **task_020** (Minimum swaps to sorted order), **task_027** (Longest common subsequence length), **task_037** (Longest common prefix), **task_047** (Binomial coefficient), **task_067** (Clockwise spiral traversal), **task_038** (Subsequence test), **task_024** (Longest substring without repeats), **task_008** (Sliding-window maxima), **task_086** (Nonnegative weighted directed distances), **task_022** (Normalized palindrome test), **task_059** (Binary-grid island count), **task_065** (Largest all-one rectangle), **task_053** (Positive divisor count), **task_006** (Canonical maximum subarray), **task_084** (Lexicographically smallest topological order).

The test supplies the task's two labeled candidate groups as support. It measures **within-task algorithm discrimination across languages**; it does not ask the head to retrieve the task from 100 candidates. A random choice between the two algorithms would score about **50%**.

## Results

The raw baseline L2-normalizes the original 3,840D activations and applies the **same scoring rule**. It selects its own best layer using validation. The heads select their own layer and checkpoint using validation. Every percentage below is the score on the held-out Rust test.

| Condition / anchor | Raw baseline: layer · test | 128D head: layer · test | 256D head: layer · test |
| --- | ---: | ---: | ---: |
| Code only · code mean | 29 · 90.0% | 24 · 91.7% | 24 · 95.0% |
| Code + call · code mean | 29 · 90.0% | 23 · 91.7% | 24 · 96.7% |
| Code + call · Result: | 23 · 65.0% | 24 · 83.3% | 24 · 75.0% |

For code-only/code-mean, the raw baseline correctly ranks **54/60** Rust queries; the 128D and 256D heads rank **55/60** and **57/60**. For code-plus-call/code-mean, the counts are **54/60**, **55/60**, and **58/60**. The output-query baseline scores **39/60**, versus **50/60** at 128D and **45/60** at 256D.

![Held-out test accuracy across layers](figures/accuracy.svg)

*Figure 1. Every measured layer from 15 to 48. Dots mark each method's validation-selected layer. The dashed line is the 50% two-way reference. Lines join layer-wise scores; they are not time trajectories.*

![Difference in similarity to positive and hard-negative supports](figures/margin.svg)

*Figure 2. Mean cosine to same-algorithm support minus mean cosine to other-algorithm support. Above zero means the desired ranking on average. Raw-vector margins are small even where raw accuracy is high; the projection expands the gap.*

![Validation-selected comparison](figures/selected.svg)

*Figure 3. Validation-selected layer for each method. Raw and trained methods may select different layers. The same 60 Rust queries are used in every comparison.*

![Heatmap of all trained heads](figures/heatmap.svg)

*Figure 4. Six probe families across 34 layers. The dashed column is layer 24; middle layers tend to score higher than the deepest layers. Each cell is one trained head's test accuracy.*

![Validation against held-out test](figures/generalization.svg)

*Figure 5. Each point is one of the 204 trained heads. Horizontal position is validation accuracy in the three training languages; vertical position is test accuracy in Rust on unseen tasks. The diagonal indicates equal accuracy.*

### Interpretation

Code-mean activations carry a strong algorithm distinction **before training**: their best raw baseline reaches **90.0%** on this test. The compact linear heads improve this to **91.7–96.7%**, depending on condition and width. This is evidence that algorithm-related information is readable across these languages and held-out tasks. The improvement over a strong raw baseline is more modest than an earlier, invalid local-baseline comparison suggested.

The output-query anchor is weaker for this objective: **65.0% raw**, **83.3% with 128D**, and **75.0% with 256D** at validation-selected layers. The 256D head helps code-mean more than 128D, but does not help output-query here. Stronger scores around layers **23–29**, followed by deterioration in late layers, suggest a useful middle-layer readout rather than a monotonic increase toward the final block.

### Limits on the claim

1. The test contains **15 independent tasks**. Its 60 Rust queries share tasks and supports, so they are not 60 independent replications. We need task-level uncertainty and repeated task splits.
2. The probe may exploit **code length, operators, keywords, library calls, or algorithm-specific syntax**. Disjoint meaningless identifiers, matched within-task candidates, and cross-language testing remove several easy cues, but they do not remove these remaining ones. The two algorithms often have different complexity and code structure.
3. Each head has many more parameters than independent training tasks. A 256D head has **983,040 weights** but is fitted from **70 task labels** and 840 distinct training programs. High held-out accuracy helps, yet this remains a small-data readout experiment.
4. The A/B labels and the two-algorithm distinction rely on curated code and example-level/targeted validation. Some pairs could be too similar or have correctness gaps on unseen inputs.
5. This is a **conditional two-way test** with the task's candidate groups supplied. It does not show that an unknown task or algorithm can be retrieved from a broad pool, nor that the feature causes model behavior.
6. The run saved aggregate metrics per head, **not the learned matrices or per-query scores**. That prevents retrospective error analysis, task-level confidence intervals for trained heads, and causal intervention with these exact fitted heads.
7. Code-only and code-plus-call code-mean pool a prefix before the call. Their agreement mostly reflects shared code tokens and causal position; it is not two independent demonstrations of call-conditioned algorithm understanding.
8. The initial local activation download was corrupted. The canonical Modal volume passed the raw-baseline nonzero audit for all 102 layer/condition/anchor combinations, but the local copy must be replaced and verified by checksums before further local analyses.
9. The custom loss makes the positive pool five times larger than either negative pool when all pairwise scores are equal. It may therefore create less discriminative pressure than a conventional per-positive contrastive loss. This should be ablated before attributing the gains to the intended training signal.

## Next experiments

1. **Lock down the data:** verify hashes and nonzero norms after download, replace the damaged local copy, and store the fitted matrices plus per-query scores in the next probe run.
2. **Measure uncertainty:** bootstrap by task and repeat task splits and random seeds. Rotate the entirely held-out language among Python, JavaScript, C++, and Rust.
3. **Test shortcuts:** add length-only, untrained random-projection, and shuffled-algorithm-label controls; then match or stratify hard negatives by length, operators, and surface structure. Keep the same task-held-out evaluation.
4. **Broaden the corpus:** grow beyond 100 independently authored tasks, add more algorithms per task and languages with different syntax, and check A/B diversity and semantic correctness with stronger tests. Preserve matched inputs across algorithms.
5. **Raise the bar:** test retrieval among many candidate algorithms or entirely new task families. Once a readout transfers, use stored head directions for ablation or activation patching and measure whether behavior changes as predicted.

## Provenance

The training code is [algorithmic_infonce.py](../../probes/gemma_pairwise.py). The selected task contracts are [task_contracts_100.json](../../data/tasks.json). This report includes snapshots of [trained results](trained.jsonl), [freshly rerun raw baseline](raw_baseline.json), and [run summary](run_summary.json). The [fresh Modal baseline run](https://modal.com/apps/d4js2468/main/ap-Va0H6zFzj3eqzAOWEX81Jh) completed successfully. The canonical activation dataset key is **c996defb0fd44c01** and the held-out language is **rust**.
