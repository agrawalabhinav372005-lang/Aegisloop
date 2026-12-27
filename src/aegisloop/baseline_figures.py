"""Validation diagnostics on the original nominal hourly time axis."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from aegisloop.baselines import CLIENTS, MODELS
from aegisloop.windows import STEP


def first_week(times: np.ndarray) -> np.datetime64:
    """Earliest 168 consecutive shared validation targets starting at midnight."""
    for i in np.flatnonzero(times == times.astype("datetime64[D]")):
        if i + 167 < len(times) and times[i + 167] - times[i] == 167 * STEP:
            return times[i]
    raise ValueError("no complete shared validation week")


def plot_validation(out: Path, data: dict, comparison: list[dict]) -> np.datetime64:
    shared = data[CLIENTS[0]][0]
    for t, _, _ in data.values():
        shared = np.intersect1d(shared, t)
    start = first_week(shared)
    for metric in ("MAE", "RMSE"):
        fig = Figure(figsize=(7, 4), layout="constrained")
        ax = fig.subplots()
        for j, model in enumerate(MODELS):
            values = [row[metric + "_kW"] for row in comparison
                      if row["partition"] == "expert_validation" and row["baseline_name"] == model]
            ax.bar(np.arange(4) + (j - .5) * .35, values, width=.35, label=model)
        ax.set(xticks=np.arange(4), xticklabels=CLIENTS, ylabel=f"{metric} (kW)", title="Expert validation")
        ax.legend()
        fig.savefig(out / f"validation_{metric}.png", dpi=150)

    for kind in ("week", "histograms", "signed_residuals"):
        fig = Figure(figsize=(11, 8), layout="constrained")
        axes = fig.subplots(2, 2)
        for ax, (client, (times, a, preds)) in zip(axes.flat, data.items(), strict=True):
            ax.set_title(client)
            if kind == "week":
                mask = (times >= start) & (times < start + 168 * STEP)
                ax.plot(times[mask], a[mask], color="black", label="actual", linewidth=1.5)
                for model, p in preds.items():
                    ax.plot(times[mask], p[mask], label=model, linewidth=.9, alpha=.8)
                ax.set_ylabel("Demand (kW)")
            elif kind == "histograms":
                bins = np.histogram_bin_edges(np.concatenate([a-p for p in preds.values()]), bins=50)
                for model, p in preds.items():
                    ax.hist(a-p, bins=bins, histtype="step", label=model)
                ax.set(xlabel="Actual minus predicted (kW)", ylabel="Forecast count", yscale="log")
            else:
                for model, p in preds.items():
                    ax.scatter(times, a-p, s=2, alpha=.5, label=model)
                ax.axhline(0, color="black", linewidth=.6)
                ax.set_ylabel("Actual minus predicted (kW)")
            if kind != "histograms":
                ax.tick_params(axis="x", labelrotation=25)
            ax.legend(fontsize=8)
        fig.savefig(out / f"validation_{kind}.png", dpi=150)
    return start
