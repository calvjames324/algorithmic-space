def loss_for(embeddings, task_labels, algorithm_labels, temperatures, hard_weights, soft_weights):
    import torch

    scores = torch.bmm(embeddings, embeddings.transpose(1, 2)) / temperatures[:, None, None]
    task_ids = {value: index for index, value in enumerate(dict.fromkeys(task_labels))}
    algorithm_ids = {value: index for index, value in enumerate(dict.fromkeys(algorithm_labels))}
    task = torch.tensor([task_ids[value] for value in task_labels], device=embeddings.device)
    algorithm = torch.tensor([algorithm_ids[value] for value in algorithm_labels], device=embeddings.device)
    same_task = task[:, None] == task[None, :]
    same_algorithm = algorithm[:, None] == algorithm[None, :]
    eye = torch.eye(len(task_labels), device=embeddings.device, dtype=torch.bool)
    positive = (same_task & same_algorithm & ~eye).unsqueeze(0)
    hard = (same_task & ~same_algorithm).unsqueeze(0)
    soft = (~same_task).unsqueeze(0)
    pos_sum = torch.logsumexp(scores.masked_fill(~positive, float("-inf")), dim=-1)
    hard_mean = torch.logsumexp(scores.masked_fill(~hard, float("-inf")), dim=-1) - hard.sum(dim=-1).float().log()
    hard_mean = hard_mean + hard_weights.log()[:, None]
    soft_mean = torch.logsumexp(scores.masked_fill(~soft, float("-inf")), dim=-1) - soft.sum(dim=-1).float().log()
    soft_mean = soft_mean + soft_weights.log()[:, None]
    denominator = torch.logsumexp(torch.stack((pos_sum, hard_mean, soft_mean), dim=-1), dim=-1)
    return (denominator - pos_sum).mean(dim=-1).sum()

