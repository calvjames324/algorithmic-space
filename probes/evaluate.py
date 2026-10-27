from collections import defaultdict

LANGUAGES = ("python", "javascript", "cpp", "rust")


def score_split(vectors, rows, task_ids, query_languages, support_languages):
    lookup = defaultdict(list)
    by_task = defaultdict(set)
    for index, row in enumerate(rows):
        lookup[(row["task_id"], row["language"], row["algorithm_id"])].append(index)
        by_task[row["task_id"]].add(row["algorithm_id"])
    correct = []
    margins = []
    for index, query in enumerate(rows):
        if query["task_id"] not in task_ids or query["language"] not in query_languages:
            continue
        other_algorithm = next(algorithm for algorithm in by_task[query["task_id"]] if algorithm != query["algorithm_id"])
        support = [other for language in support_languages if language != query["language"] for other in lookup[(query["task_id"], language, query["algorithm_id"])] ]
        hard = [other for language in support_languages if language != query["language"] for other in lookup[(query["task_id"], language, other_algorithm)]]
        if not support or not hard:
            continue
        positive_score = float((vectors[index] * vectors[support]).sum(dim=-1).mean())
        hard_score = float((vectors[index] * vectors[hard]).sum(dim=-1).mean())
        margins.append(positive_score - hard_score)
        correct.append(float(positive_score > hard_score))
    if not correct:
        raise ValueError("No valid same-task, cross-language evaluation pairs")
    return {"hard_negative_accuracy": sum(correct) / len(correct), "mean_positive_minus_hard_similarity": sum(margins) / len(margins), "queries": len(correct)}



def retrieval_from_similarity(similarity, rows, groups, heldout):
    import torch

    device = similarity.device
    count = len(rows)
    if similarity.shape != (count, count) or not torch.isfinite(similarity).all():
        raise ValueError("Invalid similarity matrix")
    tasks = {value: index for index, value in enumerate(sorted({row["task_id"] for row in rows}))}
    algorithms = {value: index for index, value in enumerate(sorted({row["algorithm_id"] for row in rows}))}
    task = torch.tensor([tasks[row["task_id"]] for row in rows], device=device)
    algorithm = torch.tensor([algorithms[row["algorithm_id"]] for row in rows], device=device)
    language = torch.tensor([LANGUAGES.index(row["language"]) for row in rows], device=device)
    identity = torch.eye(count, dtype=torch.bool, device=device)
    positive = (task[:, None] == task[None, :]) & (algorithm[:, None] == algorithm[None, :]) & ~identity
    hard = (task[:, None] == task[None, :]) & ~positive & ~identity
    test = torch.tensor([row["task_id"] in groups["test"] for row in rows], device=device)
    validation = torch.tensor([row["task_id"] in groups["validation"] for row in rows], device=device)
    nonrust = language != LANGUAGES.index(heldout)
    rust = language == LANGUAGES.index(heldout)
    all_gallery = torch.ones(count, dtype=torch.bool, device=device)

    def measure(name, query_mask, gallery_mask, expected_positives, task_detail=False):
        query = torch.where(query_mask)[0]
        scores = similarity[query].masked_fill(~gallery_mask[None, :], float("-inf"))
        scores = scores.masked_fill(identity[query], float("-inf"))
        pos = positive[query] & gallery_mask[None, :]
        neg_hard = hard[query] & gallery_mask[None, :]
        neg_soft = (task[query, None] != task[None, :]) & gallery_mask[None, :]
        if not (pos.sum(dim=1) == expected_positives).all():
            raise ValueError(f"Wrong positive count for {name}")
        top = scores.topk(expected_positives, dim=1).indices
        hits = pos.gather(1, top).sum(dim=1)
        positive_values = scores.masked_select(pos).reshape(len(query), expected_positives)
        hard_values = scores.masked_select(neg_hard).reshape(len(query), -1)
        soft_values = scores.masked_select(neg_soft).reshape(len(query), -1)
        farthest_positive = positive_values.min(dim=1).values
        hard_gap = farthest_positive - hard_values.max(dim=1).values
        soft_best = soft_values.max(dim=1).values if soft_values.shape[1] else torch.full_like(hard_gap, float("-inf"))
        all_gap = farthest_positive - torch.maximum(hard_values.max(dim=1).values, soft_best)
        auc = ((positive_values[:, :, None] > hard_values[:, None, :]).float() + 0.5 * (positive_values[:, :, None] == hard_values[:, None, :]).float()).mean(dim=(1, 2))
        histogram = torch.bincount(hits, minlength=expected_positives + 1).cpu().tolist()
        output = {
            "queries": len(query),
            "positives_per_query": expected_positives,
            "mean_recall": float(hits.float().mean() / expected_positives),
            "perfect_rate": float((hits == expected_positives).float().mean()),
            "near_perfect_rate": float((hits >= expected_positives - 1).float().mean()),
            "histogram": histogram,
            "mean_positive_distance": float((1 - positive_values).mean()),
            "mean_hard_distance": float((1 - hard_values).mean()),
            "mean_soft_distance": float((1 - soft_values).mean()) if soft_values.shape[1] else None,
            "mean_hard_gap": float(hard_gap.mean()),
            "mean_global_gap": float(all_gap.mean()),
            "hard_pair_auc": float(auc.mean()),
            "mean_hard_intrusions": float(neg_hard.gather(1, top).sum(dim=1).float().mean()),
            "mean_soft_intrusions": float(neg_soft.gather(1, top).sum(dim=1).float().mean()),
        }
        if task_detail:
            task_values = task[query].cpu().tolist()
            hit_values = hits.cpu().tolist()
            names = {code: name for name, code in tasks.items()}
            output["task_recall"] = {
                names[code]: sum(hit / expected_positives for hit, selected in zip(hit_values, task_values) if selected == code) / task_values.count(code)
                for code in sorted(set(task_values))
            }
            output["task_perfect"] = {
                names[code]: sum(hit == expected_positives for hit, selected in zip(hit_values, task_values) if selected == code) / task_values.count(code)
                for code in sorted(set(task_values))
            }
        if abs(output["mean_recall"] - sum(index * total for index, total in enumerate(histogram)) / (len(query) * expected_positives)) > 1e-5:
            raise ValueError("Histogram and mean recall disagree")
        return output

    return {
        "validation_no_rust": measure("validation_no_rust", validation & nonrust, nonrust, 5),
        "test_rust_full_gallery": measure("test_rust_full_gallery", test & rust, all_gallery, 7, True),
        "test_all_full_gallery": measure("test_all_full_gallery", test, all_gallery, 7, True),
        "test_only_gallery": measure("test_only_gallery", test, test, 7),
        "all_1600_descriptive": measure("all_1600_descriptive", all_gallery, all_gallery, 7),
        "test_rust_cross_language": measure("test_rust_cross_language", test & rust, nonrust, 6),
    }



def retrieval(vectors, rows, groups, heldout):
    import torch
    import torch.nn.functional as F

    if not torch.isfinite(vectors).all() or (vectors.norm(dim=-1) == 0).any():
        raise ValueError("Non-finite or zero retrieval vector")
    normalized = F.normalize(vectors.float(), dim=-1)
    return retrieval_from_similarity(normalized @ normalized.T, rows, groups, heldout)



def length_control(rows, groups, heldout, device):
    import torch

    values = torch.log1p(torch.tensor([row["code_token_count"] for row in rows], dtype=torch.float32, device=device))
    scaled = values.clone()
    for language in LANGUAGES:
        indices = torch.tensor([row["language"] == language for row in rows], device=device)
        train = torch.tensor([row["task_id"] in groups["train"] for row in rows], device=device)
        reference = values[indices & train]
        scaled[indices] = (values[indices] - reference.mean()) / reference.std().clamp_min(1e-6)
    return retrieval_from_similarity(-(scaled[:, None] - scaled[None, :]).abs(), rows, groups, heldout)



def replication_scores(similarity, rows, groups):
    import torch

    count = len(rows)
    task_names = sorted({row["task_id"] for row in rows})
    task_ids = {name: index for index, name in enumerate(task_names)}
    task = torch.tensor([task_ids[row["task_id"]] for row in rows], device=similarity.device)
    algorithm_names = sorted({row["algorithm_id"] for row in rows})
    algorithm_ids = {name: index for index, name in enumerate(algorithm_names)}
    algorithm = torch.tensor([algorithm_ids[row["algorithm_id"]] for row in rows], device=similarity.device)
    language = torch.tensor([LANGUAGES.index(row["language"]) for row in rows], device=similarity.device)
    identity = torch.eye(count, dtype=torch.bool, device=similarity.device)
    positive = (task[:, None] == task[None, :]) & (algorithm[:, None] == algorithm[None, :]) & ~identity
    hard = (task[:, None] == task[None, :]) & ~positive & ~identity
    test = torch.tensor([row["task_id"] in groups["test"] for row in rows], device=similarity.device)
    validation = torch.tensor([row["task_id"] in groups["validation"] for row in rows], device=similarity.device)
    rust = language == LANGUAGES.index("rust")
    nonrust = ~rust
    gallery = torch.ones(count, dtype=torch.bool, device=similarity.device)

    def measure(queries, allowed, k, details=False):
        indices = torch.where(queries)[0]
        ranked = similarity[indices].masked_fill(~allowed[None, :], float("-inf"))
        ranked = ranked.masked_fill(identity[indices], float("-inf"))
        matches = positive[indices] & allowed[None, :]
        hard_matches = hard[indices] & allowed[None, :]
        if not (matches.sum(dim=1) == k).all():
            raise ValueError("Unexpected positive count in retrieval gallery")
        top = ranked.topk(k, dim=1).indices
        hits = matches.gather(1, top).sum(dim=1)
        pos_values = ranked.masked_select(matches).reshape(len(indices), k)
        hard_values = ranked.masked_select(hard_matches).reshape(len(indices), -1)
        soft_matches = task[indices, None] != task[None, :]
        soft_values = ranked.masked_select(soft_matches & allowed[None, :]).reshape(len(indices), -1)
        pair_auc = ((pos_values[:, :, None] > hard_values[:, None, :]).float() + 0.5 * (pos_values[:, :, None] == hard_values[:, None, :]).float()).mean()
        hist = torch.bincount(hits, minlength=k + 1).cpu().tolist()
        result = {
            "queries": len(indices), "positives_per_query": k,
            "mean_recall": float(hits.float().mean() / k),
            "perfect_rate": float((hits == k).float().mean()),
            "near_perfect_rate": float((hits >= k - 1).float().mean()),
            "histogram": hist, "hard_pair_auc": float(pair_auc),
            "mean_positive_distance": float((1 - pos_values).mean()),
            "mean_hard_distance": float((1 - hard_values).mean()),
            "mean_soft_distance": float((1 - soft_values).mean()),
            "mean_hard_intrusions": float(hard_matches.gather(1, top).sum(dim=1).float().mean()),
            "mean_soft_intrusions": float((soft_matches & allowed[None, :]).gather(1, top).sum(dim=1).float().mean()),
        }
        if details:
            query_tasks = task[indices].cpu().tolist()
            hit_rows = hits.cpu().tolist()
            result["task_recall"] = {name: sum(hit / k for hit, task_id in zip(hit_rows, query_tasks) if task_id == task_ids[name]) / query_tasks.count(task_ids[name]) for name in sorted(set(task_names[task_id] for task_id in query_tasks))}
        return result

    return {
        "validation_no_rust": measure(validation & nonrust, nonrust, 5),
        "test_rust_full_gallery": measure(test & rust, gallery, 7, True),
        "test_all_full_gallery": measure(test, gallery, 7, True),
        "test_only_gallery": measure(test, test, 7),
        "all_1600_descriptive": measure(gallery, gallery, 7),
        "test_rust_cross_language": measure(test & rust, nonrust, 6),
    }

