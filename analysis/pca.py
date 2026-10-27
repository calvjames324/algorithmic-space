from analysis.cpca import basis, contrast_basis


def task_basis(means, residuals, scale, maxiter=None):
    return basis(means, residuals, 0.0, scale, maxiter)


def algorithm_basis(vectors, tasks, dimensions):
    return contrast_basis(vectors, tasks, 0.0, dimensions)
