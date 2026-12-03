"""Make the four figures used in report/writeup.tex and save them in report/figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # draw into files, do not open a window
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf

from quantlab.backtest import (
    equal_weight,
    make_shrunk_mv,
    minvar_lw,
    minvar_lw_long_only,
    minvar_sample,
    walk_forward,
)
from quantlab.covariance import mp_density, mp_edges
from quantlab.data_loader import load_prices
from quantlab.diagnostics import fit_t
from quantlab.metrics import drawdown, wealth
from quantlab.returns import log_returns, simple_returns

SAVE_OPTIONS = dict(dpi=200, bbox_inches="tight")


def fig_qq(returns, out_folder):
    """Figure 1: S&P 500 returns against a Normal and against a Student-t."""
    x = returns["^GSPC"]
    df = fit_t(returns[["^GSPC"]]).loc["^GSPC", "df"]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    stats.probplot(x, dist="norm", plot=axes[0])
    axes[0].set_title("S&P 500 vs Normal")
    stats.probplot(x, dist=stats.t, sparams=(df,), plot=axes[1])
    axes[1].set_title(f"S&P 500 vs Student-t (df = {df:.1f})")

    fig.tight_layout()
    fig.savefig(out_folder / "fig1_qq.png", **SAVE_OPTIONS)
    plt.close(fig)


def fig_clustering(returns, out_folder):
    """Figure 2: volatility changes over time, and big moves follow big moves."""
    x = returns["^GSPC"]
    rolling_vol = x.rolling(21).std() * np.sqrt(252)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    axes[0].plot(rolling_vol, linewidth=0.8)
    axes[0].set_title("S&P 500 rolling 21-day volatility (annualised)")
    plot_acf(x.abs(), lags=40, ax=axes[1], title="ACF of |r|")

    fig.tight_layout()
    fig.savefig(out_folder / "fig2_clustering.png", **SAVE_OPTIONS)
    plt.close(fig)


def fig_mp(stock_returns, out_folder):
    """Figure 3: correlation eigenvalues against what pure noise would give."""
    n, p = stock_returns.shape
    eigenvalues = np.linalg.eigvalsh(np.corrcoef(stock_returns.to_numpy(), rowvar=False))
    lower, upper = mp_edges(n, p)
    grid = np.linspace(lower, upper, 400)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(eigenvalues, bins=40, density=True, alpha=0.6, label="sample eigenvalues")
    ax.plot(grid, mp_density(grid, n, p), "r", label="Marchenko-Pastur (noise)")
    ax.axvline(upper, color="k", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 3)
    ax.set_title(f"Correlation eigenvalues, n = {n}, p = {p} (largest {eigenvalues.max():.1f} off-scale)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_folder / "fig3_mp.png", **SAVE_OPTIONS)
    plt.close(fig)


def fig_backtest(simple_rets, out_folder):
    """Figure 4: growth of 1 and drawdown for each strategy, after costs."""
    strategies = {
        "1/N": equal_weight,
        "MinVar sample": minvar_sample,
        "MinVar LW": minvar_lw,
        "MinVar LW long-only": minvar_lw_long_only,
        "Shrunk MV": make_shrunk_mv(k=0.5),
    }

    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for name, strategy in strategies.items():
        result = walk_forward(simple_rets, strategy, window=504, rebalance=21, cost=0.001)
        axes[0].plot(wealth(result["ret"]), label=name, linewidth=1)
        axes[1].plot(drawdown(result["ret"]), label=name, linewidth=1)

    axes[0].set_yscale("log")
    axes[0].set_title("Growth of 1, net of 10 bps costs (log scale)")
    axes[1].set_title("Drawdown")
    axes[0].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_folder / "fig4_backtest.png", **SAVE_OPTIONS)
    plt.close(fig)


def build(prices, out_folder):
    """Make all four figures from a table of prices."""
    out_folder.mkdir(parents=True, exist_ok=True)

    log_rets = log_returns(prices)                              # for the statistics
    stock_log_rets = log_rets.drop(columns="^GSPC")             # stocks only, no index
    stock_simple_rets = simple_returns(prices).drop(columns="^GSPC")   # for the portfolios

    fig_qq(log_rets, out_folder)
    fig_clustering(log_rets, out_folder)
    fig_mp(stock_log_rets, out_folder)
    fig_backtest(stock_simple_rets, out_folder)
    print("saved:", sorted(f.name for f in out_folder.glob("*.png")))


if __name__ == "__main__":
    build(load_prices(), Path("report/figures"))