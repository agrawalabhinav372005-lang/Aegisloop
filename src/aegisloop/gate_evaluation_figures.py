"""Development-only visuals for the frozen gate and matched comparators."""

import numpy as np
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from scipy.special import xlogy

from aegisloop.baseline_figures import first_week
from aegisloop.ridge_figures import plot_hourly
from aegisloop.windows import STEP

LABELS = {"ridge": "Ridge", "mlp": "MLP", "uniform": "Uniform", "inner_constant": "Inner static",
          "phase34_constant": "3.4 static", "dynamic": "Gate", "persistence": "Persistence",
          "seasonal_naive": "Seasonal"}


def _dates(ax):
    locator = AutoDateLocator(minticks=4, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))


def plot_client(out, client, raw, frozen, results, curves, counts):
    t = frozen["target_timestamps"]
    week = first_week(t)
    mask = (t >= week) & (t < week + 168*STEP)
    if mask.sum() != 168 or np.any(np.diff(t[mask]) != STEP):
        raise ValueError("Incomplete comparison week")
    fig = Figure(figsize=(15, 13), layout="constrained")
    grid = fig.add_gridspec(4, 2)
    ax = fig.add_subplot(grid[0, :])
    q = frozen["quantiles_kw"][mask]
    for i, j, level, alpha in ((0, 3, 90, .15), (1, 2, 50, .30)):
        ax.fill_between(t[mask], q[:,i], q[:,j], color="tab:blue", alpha=alpha, label=f"{level}% interval")
    plot_hourly(ax, t[mask], raw[mask], "Observed")
    plot_hourly(ax, t[mask], frozen["mean_kw"][mask], "Gate mean")
    ax.set(ylabel="Demand (kW)", title=f"First complete midnight-start week from {str(week)[:10]}")
    _dates(ax)
    ax.legend(ncol=4)
    ax = fig.add_subplot(grid[1, 0])
    weights = frozen["weights"]
    plot_hourly(ax, t, weights[:,0], "Ridge")
    plot_hourly(ax, t, weights[:,1], "MLP")
    ax.set(ylabel="Expert weight", ylim=(0, 1))
    ax.legend()
    _dates(ax)
    ax = fig.add_subplot(grid[1, 1])
    plot_hourly(ax, t, -xlogy(weights, weights).sum(1), "Entropy")
    sat = weights.max(1) >= .99
    ax.scatter(t[sat], np.zeros(sat.sum()), color="tab:red", s=5, label="Max weight ≥ 0.99")
    ax.set(ylabel="Entropy (nats)", ylim=(-.04, .74))
    ax.legend()
    _dates(ax)
    ax = fig.add_subplot(grid[2, :])
    warm = counts < 168
    ax.axvspan(t[0], t[warm][-1], color="gray", alpha=.17, label="Warm-up (<168 hours)")
    for name in ("ridge", "mlp", "inner_constant", "phase34_constant", "dynamic"):
        plot_hourly(ax, t, curves[name], LABELS[name])
    _dates(ax)
    ax.set(ylabel="Trailing 168 h normalized CRPS")
    ax.legend(ncol=3)
    names = list(results)
    labels = [LABELS[n] for n in names]
    ax = fig.add_subplot(grid[3, 0])
    ax.barh(labels, [results[n]["crps_z"] for n in names], color=["tab:blue" if n=="dynamic" else "gray" for n in names])
    ax.invert_yaxis()
    ax.set(xlabel="Mean normalized CRPS")
    ax = fig.add_subplot(grid[3, 1])
    for name, row in results.items():
        ax.plot([row["width50_kw"],row["width90_kw"]], [row["picp50"],row["picp90"]], "o-", label=LABELS[name])
    for coverage in (.5, .9):
        ax.axhline(coverage, color="gray", ls=":", lw=.8)
    ax.set(xlabel="Mean interval width (kW)", ylabel="Coverage at nominal 50% and 90%")
    ax.legend(fontsize=8, ncol=2)
    fig.suptitle(f"{client} | Frozen gate · development validation")
    fig.savefig(out / f"{client}_evaluation.png", dpi=140)
