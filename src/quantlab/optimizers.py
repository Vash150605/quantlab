"""Portfolio weights. Weights add up to 1; negative weights (short selling) are
allowed unless the function says long-only."""
import numpy as np
from scipy.optimize import minimize


def min_variance_weights(cov):
    """Global minimum-variance portfolio: weights = cov^-1 1, scaled to add up to 1."""
    cov = np.asarray(cov, dtype=float)
    ones = np.ones(len(cov))

    weights = np.linalg.solve(cov, ones)     # better than calculating inv(cov)
    return weights / weights.sum()


def target_return_weights(mu, cov, target_return):
    """Lowest-risk weights that add up to 1 and give the chosen expected return."""
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    ones = np.ones(len(mu))

    cov_inv_ones = np.linalg.solve(cov, ones)
    cov_inv_mu = np.linalg.solve(cov, mu)

    # the three numbers in the Markowitz formula
    A = ones @ cov_inv_ones
    B = ones @ cov_inv_mu
    C = mu @ cov_inv_mu
    D = A * C - B ** 2
    if abs(D) < 1e-14:
        raise ValueError("no unique solution for these inputs")

    lam = (C - B * target_return) / D
    gam = (A * target_return - B) / D
    return lam * cov_inv_ones + gam * cov_inv_mu


def tangency_weights(mu, cov, risk_free_rate=0.0):
    """Maximum-Sharpe portfolio: weights = cov^-1 (mu - rf), scaled to add up to 1."""
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)

    weights = np.linalg.solve(cov, mu - risk_free_rate)
    total = weights.sum()
    if abs(total) < 1e-14:
        raise ValueError("weights cannot be scaled to add up to 1")
    return weights / total


def solve_numeric(mu, cov, target_return, long_only=False):
    """Same problem as target_return_weights, solved by SciPy. Used as a check.

    With long_only=True every weight is kept between 0 and 1.
    """
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    p = len(mu)

    constraints = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0},
        {"type": "eq", "fun": lambda w: w @ mu - target_return},
    ]
    bounds = [(0.0, 1.0)] * p if long_only else None

    result = minimize(
        lambda w: w @ cov @ w,               # portfolio variance
        np.ones(p) / p,                      # start from equal weights
        constraints=constraints,
        bounds=bounds,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"solver failed: {result.message}")
    return result.x


def min_variance_long_only(cov):
    """Minimum variance with weights between 0 and 1. No formula, so SciPy solves it."""
    cov = np.asarray(cov, dtype=float)
    p = len(cov)

    result = minimize(
        lambda w: w @ cov @ w,
        np.ones(p) / p,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        bounds=[(0.0, 1.0)] * p,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"solver failed: {result.message}")

    weights = np.clip(result.x, 0.0, None)   # remove tiny negative rounding errors
    return weights / weights.sum()


def portfolio_stats(weights, mu, cov):
    """Expected return and volatility of a portfolio."""
    expected_return = float(weights @ mu)
    volatility = float(np.sqrt(weights @ cov @ weights))
    return expected_return, volatility


def frontier(mu, cov, targets):
    """Efficient frontier: minimum-variance weights for each target return.

    Returns (vols, weights); weights has one row per target.
    """
    weights = np.array([target_return_weights(mu, cov, m) for m in targets])
    vols = np.sqrt(np.sum((weights @ cov) * weights, axis=1))
    return vols, weights