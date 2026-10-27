import numpy as np

from analysis.cosine import normalize

LANGUAGES = ("python", "javascript", "cpp", "rust")


def algorithm_choice(vectors, tasks, basis=None):
    import numpy as np

    subset = vectors[tasks]
    if basis is not None:
        subset = normalize(subset @ basis)
    scores = []
    for query_language in range(4):
        supports = [language for language in range(4) if language != query_language]
        for algorithm in range(2):
            queries = subset[:, algorithm, query_language]
            positive = subset[:, algorithm, supports].reshape(len(tasks), 6, -1).mean(axis=1)
            negative = subset[:, 1 - algorithm, supports].reshape(len(tasks), 6, -1).mean(axis=1)
            margin = np.einsum("tvd,td->tv", queries, positive - negative)
            scores.append(margin > 0)
    correct = np.stack(scores)
    return {"accuracy": float(correct.mean()), "correct": int(correct.sum()), "queries": int(correct.size)}



def evaluator(rows, task_ids, signatures):
    tasks = sorted(task_ids)
    selected = [index for index, row in enumerate(rows) if row["task_id"] in task_ids]
    algorithms = {task: sorted({rows[index]["algorithm_id"] for index in selected if rows[index]["task_id"] == task}) for task in tasks}
    assert all(len(pair) == 2 for pair in algorithms.values())
    groups = []
    for language in LANGUAGES:
        for slot in (0, 1):
            queries = np.array([index for index in selected if rows[index]["language"] == language and rows[index]["algorithm_id"] == algorithms[rows[index]["task_id"]][slot]])
            supports = np.array([[index for index in selected if rows[index]["task_id"] == task and rows[index]["language"] != language and rows[index]["algorithm_id"] == algorithms[task][1 - slot]] for task in tasks])
            assert queries.shape == (40,) and supports.shape == (20, 6)
            truth = np.array([tasks.index(rows[index]["task_id"]) for index in queries])
            groups.append((queries, supports, truth))
    signature_mask = np.array([[signatures[left] == signatures[right] for right in tasks] for left in tasks])
    output_mask = np.array([[signatures[left][-1] == signatures[right][-1] for right in tasks] for left in tasks])
    return groups, signature_mask, output_mask



def evaluate(vectors, setup):
    groups, signature_mask, output_mask = setup
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    total = np.zeros(3, dtype=np.float64)
    matched = np.zeros(2, dtype=np.float64)
    for queries, supports, truth in groups:
        prototypes = vectors[supports].mean(axis=1)
        prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
        scores = vectors[queries] @ prototypes.T
        better = scores > scores[np.arange(len(queries)), truth][:, None]
        ranks = 1 + better.sum(axis=1)
        total += ((ranks == 1).sum(), (1 / ranks).sum(), len(ranks))
        for column, mask in enumerate((signature_mask, output_mask)):
            candidates = mask[truth]
            eligible = candidates.sum(axis=1) > 1
            matched[column] += np.sum(eligible & ~np.any(better & candidates, axis=1))
    return {"top1": float(total[0] / total[2]), "mrr": float(total[1] / total[2]), "type_matched_top1": float(matched[0] / total[2]), "output_matched_top1": float(matched[1] / total[2]), "queries": int(total[2])}

