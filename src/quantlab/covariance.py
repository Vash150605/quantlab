"""Covariance estimators and the Marchenko-Pastur distribution."""
import numpy as np


def sample_cov(X):
    """The usual sample covariance matrix (rows = observations, columns = assets)."""
    X = np.asarray(X, dtype=float)
    return np.atleast_2d(np.cov(X, rowvar=False, ddof=1))


def ledoit_wolf_loop(X):
    """Ledoit-Wolf covariance, written with a loop so each step is visible.

    The sample covariance is pulled towards a diagonal target. This makes the
    estimate more stable when the number of assets is large.
    Returns (shrunk matrix, shrinkage between 0 and 1).
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape

    X_centred = X - X.mean(axis=0)
    sample_matrix = X_centred.T @ X_centred / n          # Ledoit-Wolf divides by n, not n-1

    # target: same average variance on the diagonal, zeros elsewhere
    average_variance = np.trace(sample_matrix) / p
    target = average_variance * np.eye(p)

    # how far the sample matrix is from the target
    distance = np.sum((sample_matrix - target) ** 2) / p
    if distance < 1e-14:
        return target, 1.0

    # how noisy the sample matrix is: look at one observation at a time
    total = 0.0
    for row in X_centred:
        difference = np.outer(row, row) - sample_matrix
        total += np.sum(difference ** 2)
    noise = total / (n ** 2 * p)

    shrinkage = np.clip(noise / distance, 0.0, 1.0)
    shrunk = (1 - shrinkage) * sample_matrix + shrinkage * target
    return shrunk, float(shrinkage)


def ledoit_wolf(X):
    """Ledoit-Wolf covariance without the Python loop (same answer, faster)."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape

    X_centred = X - X.mean(axis=0)
    sample_matrix = X_centred.T @ X_centred / n

    average_variance = np.trace(sample_matrix) / p
    target = average_variance * np.eye(p)

    distance = np.sum((sample_matrix - target) ** 2) / p
    if distance < 1e-14:
        return target, 1.0

    # the loop above, written as one line: sum of (row.row)^2 minus n * sum(S^2)
    row_sizes = np.sum(X_centred ** 2, axis=1)
    noise = (np.sum(row_sizes ** 2) - n * np.sum(sample_matrix ** 2)) / (n ** 2 * p)

    shrinkage = np.clip(noise / distance, 0.0, 1.0)
    shrunk = (1 - shrinkage) * sample_matrix + shrinkage * target
    return shrunk, float(shrinkage)


def ewma_cov(X, lam=0.94, init=30):
    """Exponentially weighted covariance: recent rows count more than old rows.

    The first `init` rows give the starting matrix. After that each new row r updates it:
        S = lam * S + (1 - lam) * r r'
    """
    X = np.asarray(X, dtype=float)
    if not 0 <= lam < 1:
        raise ValueError("lam must be at least 0 and less than 1")
    if init < 2 or init > len(X):
        raise ValueError("init must be between 2 and the number of rows in X")

    X_centred = X - X.mean(axis=0)

    # starting matrix from the first `init` rows
    first_rows = X_centred[:init] - X_centred[:init].mean(axis=0)
    S = first_rows.T @ first_rows / (init - 1)

    for t in range(init, len(X_centred)):
        row = X_centred[t]
        S = lam * S + (1 - lam) * np.outer(row, row)
    return S


def mp_edges(n, p, sigma2=1.0):
    """Lower and upper Marchenko-Pastur limits for the eigenvalues of pure noise."""
    if n <= 0 or p <= 0 or sigma2 <= 0:
        raise ValueError("n, p and sigma2 must all be positive")
    q = p / n
    lower = sigma2 * (1 - np.sqrt(q)) ** 2
    upper = sigma2 * (1 + np.sqrt(q)) ** 2
    return lower, upper


def mp_density(x, n, p, sigma2=1.0):
    """Marchenko-Pastur density at the values x (zero outside the two limits)."""
    lower, upper = mp_edges(n, p, sigma2)
    q = p / n

    x = np.asarray(x, dtype=float)
    density = np.zeros_like(x)
    inside = (x > lower) & (x < upper)
    density[inside] = np.sqrt((upper - x[inside]) * (x[inside] - lower)) / (
        2 * np.pi * sigma2 * q * x[inside]
    )
    return density