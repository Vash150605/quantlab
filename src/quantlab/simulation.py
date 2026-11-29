"""Simulation to compare covariance estimators when the true covariance is known."""
import numpy as np
import pandas as pd

from quantlab.covariance import ewma_cov, ledoit_wolf, sample_cov
from quantlab.optimizers import min_variance_weights

# each name is linked to a function that takes returns and gives a covariance matrix
ESTIMATORS = {
    "sample": sample_cov,
    "ledoit_wolf": lambda X: ledoit_wolf(X)[0],     # [0] = the matrix, without the shrinkage
    "ewma": ewma_cov,
}


def one_factor_cov(p=25, seed=0, factor_vol=0.01):
    """A covariance matrix with one common factor plus independent noise per asset."""
    rng = np.random.default_rng(seed)

    betas = rng.uniform(0.5, 1.5, p)                  # sensitivity to the common factor
    asset_vol = rng.uniform(0.008, 0.015, p)          # each asset's own volatility

    common_part = factor_vol ** 2 * np.outer(betas, betas)
    own_part = np.diag(asset_vol ** 2)
    return common_part + own_part


def excess_variance_study(true_cov, ns=(60, 120, 250, 500, 1000), reps=500, seed=0):
    """Compare estimators using simulated returns from a known covariance matrix.

    frob  : size of the error between the estimate and the true matrix
    cond  : condition number of the estimate (large = unstable)
    ratio : true risk of the estimated portfolio / true risk of the best portfolio
            (1 is perfect, larger is worse)
    """
    true_cov = np.asarray(true_cov, dtype=float)
    p = len(true_cov)
    if reps < 2:
        raise ValueError("reps must be at least 2")

    # the best possible portfolio, which needs the true matrix
    best_weights = min_variance_weights(true_cov)
    best_variance = best_weights @ true_cov @ best_weights

    rng = np.random.default_rng(seed)
    rows = []

    for n in ns:
        # collect the results of every repetition for each estimator
        results = {name: {"frob": [], "cond": [], "ratio": []} for name in ESTIMATORS}

        for _ in range(reps):
            returns = rng.multivariate_normal(np.zeros(p), true_cov, size=n)

            for name, estimator in ESTIMATORS.items():
                estimated_cov = estimator(returns)
                weights = min_variance_weights(estimated_cov)

                results[name]["frob"].append(np.linalg.norm(estimated_cov - true_cov))
                results[name]["cond"].append(np.linalg.cond(estimated_cov))
                results[name]["ratio"].append(weights @ true_cov @ weights / best_variance)

        # average over the repetitions
        for name, values in results.items():
            ratios = np.array(values["ratio"])
            rows.append(
                {
                    "n": n,
                    "estimator": name,
                    "frob": np.mean(values["frob"]),
                    "cond": np.mean(values["cond"]),
                    "ratio": ratios.mean(),
                    "ratio_se": ratios.std(ddof=1) / np.sqrt(reps),
                }
            )

    return pd.DataFrame(rows)