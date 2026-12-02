"""Performance statistics for a series of simple daily returns."""
import numpy as np
import pandas as pd


def wealth(r: pd.Series) -> pd.Series:
    """Growth of 1 unit of money: the running product of (1 + r)."""
    return (1 + r).cumprod()


def drawdown(r: pd.Series) -> pd.Series:
    """How far wealth is below its highest value so far (a negative number, 0 at a new high)."""
    w = wealth(r)
    peak = w.cummax()
    return w / peak - 1


def max_drawdown(r: pd.Series) -> float:
    """Worst fall from a peak. Example: r = [0.1, -0.5, 0.2] gives -0.5."""
    return float(drawdown(r).min())


def ann_return(r: pd.Series, periods: int = 252) -> float:
    """Compound annual growth rate: (product of (1 + r)) ** (periods / n) - 1."""
    total_growth = (1 + r).prod()
    return float(total_growth ** (periods / len(r)) - 1)


def ann_vol(r: pd.Series, periods: int = 252) -> float:
    """Annualised volatility: daily standard deviation x sqrt(periods)."""
    return float(r.std(ddof=1) * np.sqrt(periods))


def sharpe(r: pd.Series, periods: int = 252) -> float:
    """Annualised Sharpe ratio (risk-free rate 0): sqrt(periods) x mean / standard deviation."""
    return float(np.sqrt(periods) * r.mean() / r.std(ddof=1))


def summary(results: dict, periods: int = 252) -> pd.DataFrame:
    """One row per strategy. `results` maps a name to the output of walk_forward."""
    rows = {}
    for name, df in results.items():
        rows[name] = {
            "ann_return": ann_return(df["ret"], periods),
            "ann_vol": ann_vol(df["ret"], periods),
            "sharpe": sharpe(df["ret"], periods),
            "max_drawdown": max_drawdown(df["ret"]),
            "turnover_per_year": df["turnover"].sum() / len(df) * periods,
            "ann_return_gross": ann_return(df["gross"], periods),
            "sharpe_gross": sharpe(df["gross"], periods),
        }
    return pd.DataFrame.from_dict(rows, orient="index")