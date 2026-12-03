"""Run the project from one place.

    python run.py check      download the data (first time only) and print the data checks
    python run.py figures    make the four report figures in report/figures
    python run.py all        both of the above
"""
import sys
from pathlib import Path

from quantlab.data_loader import load_prices
from quantlab.returns import annualise, log_returns
from quantlab.validation import calendar_gaps, extreme_moves, first_valid_dates, stale_runs


def check():
    """Load the prices and print the checks on them."""
    prices = load_prices()
    returns = log_returns(prices)

    print("Prices:", prices.shape)
    print(prices.tail())

    print("\nAnnualised mean and volatility:")
    print(annualise(returns).round(3))

    print("\nLargest daily moves:")
    print(returns.abs().max().sort_values(ascending=False).head(5))

    print("\nExtreme moves (|log return| > 0.20):")
    print(extreme_moves(returns).to_string(index=False))

    print("\nStale runs:")
    print(stale_runs(returns))

    print("\nCalendar gaps (more than 5 days):")
    print(calendar_gaps(prices).to_string(index=False))

    print("\nFirst valid date and missing fraction:")
    print(first_valid_dates(prices))


def figures():
    """Make the report figures."""
    from make_figures import build         # imported here so `check` does not need matplotlib

    build(load_prices(), Path("report/figures"))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""

    if command == "check":
        check()
    elif command == "figures":
        figures()
    elif command == "all":
        check()
        figures()
    else:
        print(__doc__)