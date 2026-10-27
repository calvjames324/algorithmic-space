def normalize(vectors):
    import numpy as np

    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError("Non-finite or zero activation")
    return vectors / norms


def contrast(vectors):
    import numpy as np

    means = vectors.mean(axis=3)
    differences = means[:, 0] - means[:, 1]
    return normalize(differences), differences

