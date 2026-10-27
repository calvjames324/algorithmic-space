def rsa_ranks(matrix):
    import numpy as np
    from scipy.stats import rankdata

    similarity = matrix @ matrix.T
    upper = np.triu_indices(len(matrix), 1)
    ranks = rankdata(1 - similarity[upper]).astype(np.float32)
    ranks = (ranks - ranks.mean()) / np.linalg.norm(ranks - ranks.mean())
    result = np.zeros_like(similarity)
    result[upper] = ranks
    result[(upper[1], upper[0])] = ranks
    return result


def rsa(left, right):
    import numpy as np

    upper = np.triu_indices(len(left), 1)
    return float(np.sum(rsa_ranks(left)[upper] * rsa_ranks(right)[upper]))
