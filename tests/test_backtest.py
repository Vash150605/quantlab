import numpy as np
import pandas as pd

from quantlab.backtest import (
    equal_weight,
    make_shrunk_mv,
    minvar_lw,
    minvar_lw_long_only,
    minvar_sample,
    walk_forward,
)
from quantlab.covariance import ledoit_wolf
from quantlab.metrics import ann_return, ann_vol, drawdown, max_drawdown, sharpe, summary, wealth
from quantlab.optimizers import min_variance_weights


def make_returns(n=300, p=4, seed=0):
    """Fake daily returns for p assets."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n)
    values = rng.normal(0.0004, 0.01, (n, p))
    return pd.DataFrame(values, index=dates, columns=[f"A{i}" for i in range(p)])


# ---------- backtest.py ----------

def test_output_shape_and_start():
    r = make_returns()
    out = walk_forward(r, equal_weight, window=60, rebalance=20)

    assert len(out) == len(r) - 60                  # the first 60 days are only used for estimation
    assert out.index[0] == r.index[60]
    assert not out.isna().any().any()


def test_first_day_by_hand_with_costs():
    r = make_returns(n=100, p=2)
    out = walk_forward(r, equal_weight, window=10, rebalance=1000, cost=0.01)

    day = r.iloc[10].mean()                         # equal weights: the average of the two returns
    assert np.isclose(out["gross"].iloc[0], day)
    assert np.isclose(out["turnover"].iloc[0], 1.0)   # from cash into a fully invested portfolio
    assert np.isclose(out["ret"].iloc[0], day - 0.01)
    assert out["turnover"].iloc[1:].sum() == 0        # no more rebalancing, so no more turnover


def test_weights_drift_between_rebalances():
    r = make_returns(n=50, p=2, seed=1)
    out = walk_forward(r, equal_weight, window=10, rebalance=1000, cost=0.0)

    R = r.to_numpy()
    weights = np.array([0.5, 0.5]) * (1 + R[10])    # after day 10 the weights have drifted
    weights = weights / weights.sum()

    assert np.isclose(out["gross"].iloc[1], weights @ R[11])


def test_costs_lower_net_returns():
    r = make_returns()
    free = walk_forward(r, minvar_lw, window=60, rebalance=20, cost=0.0)
    costly = walk_forward(r, minvar_lw, window=60, rebalance=20, cost=0.002)

    assert np.allclose(free["gross"], costly["gross"])    # costs do not change the gross return
    assert costly["ret"].sum() < free["ret"].sum()


def test_weight_function_sees_only_the_past():
    r = make_returns(n=120, p=3, seed=3)
    R = r.to_numpy()
    seen = []

    def spy(X):
        seen.append(X.copy())
        return np.ones(X.shape[1]) / X.shape[1]

    walk_forward(r, spy, window=30, rebalance=15)

    for k, X in enumerate(seen):
        t = 30 + 15 * k
        np.testing.assert_array_equal(X, R[t - 30 : t])    # rows t-30 .. t-1, never row t


def test_no_look_ahead():
    r = make_returns(n=200, p=4, seed=4)
    t0 = 150
    changed = r.copy()
    changed.iloc[t0] = changed.iloc[t0] + 0.5               # a big shock on one day

    for strategy in (equal_weight, minvar_sample, minvar_lw, make_shrunk_mv()):
        a = walk_forward(r, strategy, window=60, rebalance=10)
        b = walk_forward(changed, strategy, window=60, rebalance=10)

        before = a.index < r.index[t0]
        pd.testing.assert_frame_equal(a[before], b[before])          # the past did not change
        assert not np.isclose(a["gross"].loc[r.index[t0]], b["gross"].loc[r.index[t0]])


def test_strategies_give_valid_weights():
    X = make_returns(n=120, p=5, seed=5).to_numpy()

    for strategy in (equal_weight, minvar_sample, minvar_lw, minvar_lw_long_only, make_shrunk_mv()):
        assert np.isclose(strategy(X).sum(), 1.0)
    assert minvar_lw_long_only(X).min() >= -1e-12


def test_shrunk_mv_falls_back_to_min_variance():
    rng = np.random.default_rng(6)
    X = rng.normal(-0.01, 0.01, (200, 4))                  # strongly negative average returns
    expected = min_variance_weights(ledoit_wolf(X)[0])

    strategy = make_shrunk_mv()
    np.testing.assert_allclose(strategy(X), expected)
    assert strategy.stats == {"calls": 1, "fallbacks": 1}


def test_shrunk_mv_gross_cap_triggers_fallback():
    X = make_returns(n=200, p=5, seed=7).to_numpy()
    strategy = make_shrunk_mv(max_gross=0.5)               # total position size is never below 1

    np.testing.assert_allclose(strategy(X), minvar_lw(X))
    assert strategy.stats["fallbacks"] == 1


# ---------- metrics.py ----------

def test_max_drawdown_by_hand():
    r = pd.Series([0.1, -0.5, 0.2])

    assert np.isclose(max_drawdown(r), -0.5)
    np.testing.assert_allclose(drawdown(r).to_numpy(), [0.0, -0.5, 0.66 / 1.1 - 1])
    assert max_drawdown(pd.Series([0.01, 0.02, 0.03])) == 0.0      # always rising: no drawdown


def test_sharpe_by_hand():
    r = pd.Series([0.02, 0.0])

    assert np.isclose(sharpe(r), np.sqrt(252) * 0.01 / np.std([0.02, 0.0], ddof=1))
    assert np.isclose(sharpe(pd.Series([0.01, -0.01] * 5)), 0.0)   # mean zero, Sharpe zero


def test_return_vol_and_wealth():
    assert np.isclose(ann_return(pd.Series([0.1, 0.1]), periods=1), 0.1)
    assert np.isclose(wealth(pd.Series([0.1, 0.1])).iloc[-1], 1.21)

    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 500))
    assert np.isclose(ann_vol(r), r.std(ddof=1) * np.sqrt(252))


def test_summary():
    df = pd.DataFrame(
        {
            "ret": [0.01, 0.0, 0.01, 0.0],
            "gross": [0.011, 0.0, 0.011, 0.0],
            "turnover": [1.0, 0, 0, 0],
        }
    )
    out = summary({"s": df})

    assert list(out.columns) == [
        "ann_return", "ann_vol", "sharpe", "max_drawdown",
        "turnover_per_year", "ann_return_gross", "sharpe_gross",
    ]
    assert np.isclose(out.loc["s", "turnover_per_year"], 1.0 / 4 * 252)
    assert out.loc["s", "ann_return_gross"] > out.loc["s", "ann_return"]