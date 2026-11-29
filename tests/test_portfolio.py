import numpy as np
import pytest
from sklearn.covariance import LedoitWolf

from quantlab.covariance import (
    ewma_cov,
    ledoit_wolf,
    ledoit_wolf_loop,
    mp_density,
    mp_edges,
    sample_cov,
)
from quantlab.optimizers import (
    frontier,
    min_variance_long_only,
    min_variance_weights,
    portfolio_stats,
    solve_numeric,
    tangency_weights,
    target_return_weights,
)
from quantlab.simulation import excess_variance_study, one_factor_cov


# ---------- helpers ----------

def make_problem(p=6, seed=0):
    """Expected returns and a valid (positive-definite) covariance matrix."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    cov = A @ A.T / p + 0.1 * np.eye(p)
    mu = rng.uniform(0.02, 0.15, p)
    return mu, cov


def make_data(n=200, p=8, seed=0):
    """Fake returns for the covariance tests."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, p)) @ rng.standard_normal((p, p))


# ---------- optimizers.py ----------

def test_min_variance_by_hand():
    weights = min_variance_weights(np.diag([0.04, 0.01]))

    np.testing.assert_allclose(weights, [0.2, 0.8])      # less weight on the riskier asset


def test_min_variance_adds_to_one():
    _, cov = make_problem()

    assert np.isclose(min_variance_weights(cov).sum(), 1.0)


def test_target_return_constraints():
    mu, cov = make_problem()
    weights = target_return_weights(mu, cov, 0.08)

    assert np.isclose(weights.sum(), 1.0)
    assert np.isclose(weights @ mu, 0.08)


def test_formula_matches_numeric_solver():
    for seed in [0, 1, 2, 3]:
        mu, cov = make_problem(seed=seed)
        target = float(np.median(mu))

        formula = target_return_weights(mu, cov, target)
        numeric = solve_numeric(mu, cov, target)

        np.testing.assert_allclose(formula, numeric, atol=1e-5)


def test_min_variance_is_the_left_end_of_the_frontier():
    mu, cov = make_problem()
    weights = min_variance_weights(cov)
    target = weights @ mu

    np.testing.assert_allclose(target_return_weights(mu, cov, target), weights)

    vols, all_weights = frontier(mu, cov, np.linspace(target - 0.05, target + 0.05, 21))

    assert np.isclose(vols.min(), np.sqrt(weights @ cov @ weights), atol=1e-6)
    assert all_weights.shape == (21, len(mu))


def test_tangency_has_the_highest_sharpe_ratio():
    mu, cov = make_problem()
    rf = 0.01
    best = tangency_weights(mu, cov, rf)

    def sharpe(w):
        return (w @ mu - rf) / np.sqrt(w @ cov @ w)

    rng = np.random.default_rng(5)
    for _ in range(200):
        other = rng.standard_normal(len(mu))
        other = other / other.sum()
        assert sharpe(best) >= sharpe(other) - 1e-9


def test_long_only_has_no_negative_weights():
    mu, cov = make_problem()
    target = float(np.median(mu))

    for weights in (solve_numeric(mu, cov, target, long_only=True), min_variance_long_only(cov)):
        assert weights.min() >= -1e-8
        assert np.isclose(weights.sum(), 1.0)


def test_singular_covariance_raises():
    cov = np.array([[1.0, 1.0], [1.0, 1.0]])             # two identical assets

    with pytest.raises(np.linalg.LinAlgError):
        min_variance_weights(cov)


def test_portfolio_stats():
    mu, vol = portfolio_stats(np.array([0.5, 0.5]), np.array([0.10, 0.20]), np.diag([0.04, 0.04]))

    assert np.isclose(mu, 0.15)
    assert np.isclose(vol, np.sqrt(0.02))


# ---------- covariance.py ----------

def test_ledoit_wolf_loop_matches_fast_version():
    X = make_data()
    S_loop, shrink_loop = ledoit_wolf_loop(X)
    S_fast, shrink_fast = ledoit_wolf(X)

    np.testing.assert_allclose(S_loop, S_fast, atol=1e-12)
    assert np.isclose(shrink_loop, shrink_fast)


def test_ledoit_wolf_matches_sklearn():
    X = make_data(seed=1)
    reference = LedoitWolf().fit(X)
    S, shrinkage = ledoit_wolf(X)

    np.testing.assert_allclose(S, reference.covariance_, atol=1e-8)
    assert np.isclose(shrinkage, reference.shrinkage_, atol=1e-8)


def test_ledoit_wolf_is_valid_and_better_conditioned():
    X = make_data(n=40, p=30, seed=3)             # few rows, many assets
    S, shrinkage = ledoit_wolf(X)

    assert 0 <= shrinkage <= 1
    assert np.linalg.eigvalsh(S).min() > 0
    assert np.linalg.cond(S) < np.linalg.cond(sample_cov(X))


def test_ewma_matches_manual_calculation():
    X = make_data(n=80, p=4, seed=4)
    lam, init = 0.94, 30

    centred = X - X.mean(axis=0)
    first = centred[:init] - centred[:init].mean(axis=0)
    expected = first.T @ first / (init - 1)
    for t in range(init, len(centred)):
        expected = lam * expected + (1 - lam) * np.outer(centred[t], centred[t])

    np.testing.assert_allclose(ewma_cov(X, lam, init), expected)


def test_ewma_reacts_to_recent_volatility():
    rng = np.random.default_rng(5)
    quiet = rng.standard_normal((300, 3)) * 0.01
    wild = rng.standard_normal((30, 3)) * 0.05
    X = np.vstack([quiet, wild])

    assert np.trace(ewma_cov(X)) > 2 * np.trace(sample_cov(X))


def test_mp_edges():
    lower, upper = mp_edges(250, 25)

    assert np.isclose(lower, (1 - np.sqrt(0.1)) ** 2)
    assert np.isclose(upper, (1 + np.sqrt(0.1)) ** 2)
    np.testing.assert_allclose(mp_edges(250, 25, sigma2=4.0), 4 * np.array([lower, upper]))


def test_mp_density_integrates_to_one():
    n, p = 1000, 250
    lower, upper = mp_edges(n, p)
    x = np.linspace(lower, upper, 20001)
    density = mp_density(x, n, p)

    area = np.sum((density[1:] + density[:-1]) / 2 * np.diff(x))     # trapezium rule

    assert np.isclose(area, 1.0, atol=1e-3)


def test_noise_eigenvalues_sit_inside_mp_edges():
    n, p = 2000, 50
    X = np.random.default_rng(7).standard_normal((n, p))
    eigenvalues = np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))
    lower, upper = mp_edges(n, p)

    assert eigenvalues.min() > lower * 0.95
    assert eigenvalues.max() < upper * 1.05


# ---------- simulation.py ----------

def test_one_factor_cov_is_valid():
    S = one_factor_cov(p=10, seed=1)

    np.testing.assert_allclose(S, S.T)
    assert np.linalg.eigvalsh(S).min() > 0


def test_simulation_is_repeatable_and_ratio_at_least_one():
    S = one_factor_cov(p=8, seed=2)
    first = excess_variance_study(S, ns=(60,), reps=20, seed=3)
    second = excess_variance_study(S, ns=(60,), reps=20, seed=3)

    assert first.equals(second)                          # same seed, same result
    assert (first["ratio"] >= 1 - 1e-9).all()            # nothing beats the true best portfolio