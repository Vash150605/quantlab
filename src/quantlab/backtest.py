"""Walk-forward backtest with transaction costs. No look-ahead.

The returns passed in are SIMPLE returns, so a portfolio's return is the
weighted sum of the asset returns.
"""
import numpy as np
import pandas as pd

from quantlab.covariance import ledoit_wolf, sample_cov
from quantlab.optimizers import min_variance_long_only, min_variance_weights


def walk_forward(returns, weight_fn, window=252, rebalance=21, cost=0.001):
    """Run a strategy through history, one day at a time.

    weight_fn(X) gives the weights (adding up to 1) from X, the last `window` days of returns.
    On a rebalance day t the weights use only rows t-window .. t-1 (never day t itself).
    Between rebalances the weights drift with the market. At a rebalance:
        turnover = sum of |new weights - drifted weights|
        cost paid = cost x turnover, taken off that day's return.

    Returns a table (one row per day, starting after the first window):
        ret = after costs, gross = before costs, turnover, cost
    """
    R = returns.to_numpy()
    n = len(R)

    gross = np.full(n, np.nan)
    net = np.full(n, np.nan)
    turnover = np.zeros(n)
    weights = None

    for t in range(window, n):
        # rebalance on the first day and then every `rebalance` days
        if (t - window) % rebalance == 0:
            new_weights = weight_fn(R[t - window : t])        # past data only
            old_weights = 0.0 if weights is None else weights  # first time: coming from cash
            turnover[t] = np.abs(new_weights - old_weights).sum()
            weights = new_weights

        gross[t] = weights @ R[t]
        net[t] = gross[t] - cost * turnover[t]

        # weights drift: assets that did well become a bigger part of the portfolio
        weights = weights * (1 + R[t])
        weights = weights / weights.sum()

    out = pd.DataFrame(
        {"ret": net, "gross": gross, "turnover": turnover, "cost": cost * turnover},
        index=returns.index,
    )
    return out.iloc[window:]


# ---- strategies: each takes (window x assets) returns and gives weights ----

def equal_weight(X):
    """1/N: the same weight for every asset, no estimation."""
    p = X.shape[1]
    return np.ones(p) / p


def minvar_sample(X):
    """Minimum variance using the sample covariance (short selling allowed)."""
    return min_variance_weights(sample_cov(X))


def minvar_lw(X):
    """Minimum variance using the Ledoit-Wolf covariance (short selling allowed)."""
    return min_variance_weights(ledoit_wolf(X)[0])


def minvar_lw_long_only(X):
    """Minimum variance using the Ledoit-Wolf covariance, no short selling."""
    return min_variance_long_only(ledoit_wolf(X)[0])


def make_shrunk_mv(k=0.5, rf=0.0, max_gross=3.0):
    """Build a max-Sharpe strategy that uses shrunk average returns.

    Average returns are pulled towards their overall average:
        mu_shrunk = (1 - k) * mu + k * mean(mu)
    The weights are not always usable, so the strategy falls back to minimum variance when
      - the weights cannot be scaled to add up to 1 (their raw sum is not positive), or
      - the total size of the positions, sum |w|, is above max_gross.
    The function it returns counts its calls and fallbacks in `.stats`.
    """
    stats = {"calls": 0, "fallbacks": 0}

    def shrunk_mv(X):
        stats["calls"] += 1
        cov = ledoit_wolf(X)[0]
        mu = X.mean(axis=0)
        mu_shrunk = (1 - k) * mu + k * mu.mean()

        raw = np.linalg.solve(cov, mu_shrunk - rf)
        if raw.sum() > 0:
            weights = raw / raw.sum()
            if np.abs(weights).sum() <= max_gross:
                return weights

        stats["fallbacks"] += 1
        return min_variance_weights(cov)

    shrunk_mv.stats = stats
    return shrunk_mv