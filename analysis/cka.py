def cka_gram(matrix):
    import numpy as np

    kernel = matrix @ matrix.T
    kernel -= kernel.mean(axis=0, keepdims=True)
    kernel -= kernel.mean(axis=1, keepdims=True)
    kernel += kernel.mean()
    return kernel / np.linalg.norm(kernel)


def linear_cka(left, right):
    import numpy as np

    return float(np.sum(cka_gram(left) * cka_gram(right)))
