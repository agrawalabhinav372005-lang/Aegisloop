"""Descriptive statistics and figures from expert-fit hours only."""

from pathlib import Path

import matplotlib
import numpy as np

from aegisloop.windows import STEP, Series, write_table


def pearson(left: np.ndarray, right: np.ndarray) -> tuple[float, int]:
    """Use only paired finite observations and keep undefined correlations missing."""
    keep = np.isfinite(left) & np.isfinite(right)
    x, y = left[keep], right[keep]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, len(x)
    return float(np.corrcoef(x, y)[0, 1]), len(x)


def trailing_sd(values: np.ndarray, width: int) -> np.ndarray:
    """Population SD over complete trailing windows ending at the current label."""
    result = np.full(len(values), np.nan)
    if len(values) >= width:
        windows = np.lib.stride_tricks.sliding_window_view(values, width)
        valid = np.isfinite(windows).all(axis=1)
        result[np.flatnonzero(valid) + width - 1] = windows[valid].std(axis=1)
    return result


def representative_week(times: np.ndarray, values: np.ndarray) -> slice:
    """Choose a Monday-start week by coverage, proximity to fit mean, then date."""
    days = times.astype("datetime64[D]")
    weekday = (days.astype(int) + 3) % 7
    starts = np.flatnonzero((weekday == 0) & (times == days))
    starts = starts[starts + 168 <= len(times)]
    # A short fixture may contain no complete calendar week.
    if not len(starts):
        return slice(0, min(len(values), 168))
    fit_mean = np.nanmean(values)

    def score(start: int) -> tuple:
        week = values[start:start + 168]
        valid = week[np.isfinite(week)]
        return (-len(valid), abs(valid.mean() - fit_mean) if len(valid) else np.inf, start)

    first = int(min(starts, key=score))
    return slice(first, first + 168)


def save_eda(directory: Path, expert_fit: dict[str, Series]) -> None:
    """Save eight per-client panels, an aligned heatmap and the underlying summaries."""
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    clients = list(expert_fit)
    grid = expert_fit[clients[0]].timestamps
    if not len(grid) or np.any(np.diff(grid) != STEP):
        raise ValueError("EDA requires a regular expert-fit grid")
    if any(not np.array_equal(series.timestamps, grid) or np.any(series.partitions != "expert_fit")
           for series in expert_fit.values()):
        raise ValueError("EDA accepts only aligned expert_fit observations")

    descriptions, lags, profiles, captions = [], [], [], []
    hour = grid.astype("datetime64[h]").astype(int) % 24
    weekday = (grid.astype("datetime64[D]").astype(int) + 3) % 7
    day_names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    line_color = "#22577a"

    def date_axis(axis) -> None:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    def save(figure, name: str, caption: str) -> None:
        figure.savefig(directory / name, dpi=170)
        plt.close(figure)
        captions.append({"figure": name, "caption": caption})

    for client, series in expert_fit.items():
        values = series.demand
        valid = values[np.isfinite(values)]
        if not len(valid):
            raise ValueError(f"no valid expert-fit demand for {client}")
        mean, sd = valid.mean(), valid.std()
        quantiles = np.quantile(valid, [0, .05, .25, .50, .75, .95, 1])
        zero_count = int(np.count_nonzero(valid == 0))
        correlations = []
        for lag in range(1, 169):
            r, pairs = pearson(values[:-lag], values[lag:]) if lag < len(values) else (np.nan, 0)
            correlations.append(r)
            lags.append({"client_id": client, "lag_hours": lag, "pearson": r, "valid_pairs": pairs})
        week = representative_week(grid, values)
        sd24, sd168 = (trailing_sd(values, width) for width in (24, 168))
        descriptions.append({
            "client_id": client, "valid_hours": len(valid), "invalid_hours": len(values) - len(valid),
            "valid_zeros": zero_count, "zero_fraction": zero_count / len(valid),
            "mean_kw": mean, "median_kw": quantiles[3], "sd_kw": sd, "cv": sd / mean if mean else np.nan,
            "min_kw": quantiles[0], "p05_kw": quantiles[1], "p25_kw": quantiles[2],
            "p75_kw": quantiles[4], "p95_kw": quantiles[5], "max_kw": quantiles[6],
            "skewness": np.mean(((valid - mean) / sd) ** 3) if sd else np.nan,
            "lag1": correlations[0], "lag24": correlations[23], "lag48": correlations[47],
            "lag168": correlations[167], "week_start": str(grid[week][0]), "week_end": str(grid[week][-1]),
            "median_trailing_sd24_kw": np.median(sd24[np.isfinite(sd24)]) if np.isfinite(sd24).any() else np.nan,
            "median_trailing_sd168_kw": np.median(sd168[np.isfinite(sd168)]) if np.isfinite(sd168).any() else np.nan,
        })

        fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
        fig.suptitle(f"{client} | Expert-fit time series and variability")
        for axis, stamps, demand, title, unit in (
            (axes[0, 0], grid, values, "Full fitting period", "Demand (kW)"),
            (axes[0, 1], grid[week], values[week], "Representative seven days", "Demand (kW)"),
            (axes[1, 0], grid, sd24, "Trailing 24-hour variability", "Population SD (kW)"),
            (axes[1, 1], grid, sd168, "Trailing 168-hour variability", "Population SD (kW)"),
        ):
            axis.plot(stamps, demand, color=line_color, linewidth=.75)
            axis.set(title=title, ylabel=unit, xlabel="Nominal local hour end")
            axis.grid(alpha=.22)
            date_axis(axis)
        save(fig, f"{client}_series.png",
             f"{client} expert-fit demand and trailing variability. Gaps mark unavailable values or incomplete trailing windows.")

        fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
        fig.suptitle(f"{client} | Expert-fit distribution and recurrence")
        histogram = axes[0, 0]
        histogram.hist(valid, bins=40, color=line_color, log=True)
        histogram.set(title="Hourly demand distribution", xlabel="Demand (kW)", ylabel="Hours (log scale)")
        histogram.text(.98, .94, f"Valid zeros: {zero_count:,} ({zero_count / len(valid):.1%})",
                       transform=histogram.transAxes, ha="right", va="top",
                       bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none"})
        for axis, groups, size, label in ((axes[0, 1], hour, 24, "Hour of day"),
                                           (axes[1, 0], weekday, 7, "Day of week")):
            means = []
            for bucket in range(size):
                matches = values[(groups == bucket) & np.isfinite(values)]
                average = matches.mean() if len(matches) else np.nan
                means.append(average)
                profiles.append({"client_id": client, "group": label, "bin": bucket if size == 24
                                 else day_names[bucket], "valid_hours": len(matches), "mean_kw": average})
            axis.plot(range(size), means, marker="o", markersize=3, color=line_color)
            axis.set(title=f"{label} mean", xlabel=label, ylabel="Mean demand (kW)")
            if size == 7:
                axis.set_xticks(range(7), labels=day_names)
            else:
                axis.set_xticks(range(0, 24, 3))
            axis.grid(alpha=.22)
        acf = axes[1, 1]
        acf.plot(range(1, 169), correlations, color=line_color)
        for lag in (24, 168):
            acf.axvline(lag, color="#717171", linestyle="--", linewidth=.8)
        acf.axhline(0, color="#717171", linewidth=.8)
        acf.set(title="Timestamp-aligned autocorrelation", xlabel="Lag (hours)", ylabel="Pearson r",
                xlim=(1, 169), ylim=(-1.02, 1.02))
        save(fig, f"{client}_profiles.png",
             f"{client} expert-fit histogram with zeros included, calendar means, and valid-pair lag correlations.")

    matrix = np.empty((len(clients), len(clients)))
    pairs = []
    for i, first in enumerate(clients):
        for j, second in enumerate(clients):
            r, count = pearson(expert_fit[first].demand, expert_fit[second].demand)
            matrix[i, j] = r
            if i <= j:
                pairs.append({"client_a": first, "client_b": second, "pearson": r, "valid_pairs": count})
    fig, axis = plt.subplots(figsize=(6.0, 5.1), layout="constrained")
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set(title="Expert-fit client correlation")
    axis.set_xticks(range(len(clients)), labels=clients)
    axis.set_yticks(range(len(clients)), labels=clients)
    for (i, j), value in np.ndenumerate(matrix):
        axis.text(j, i, f"{value:.2f}" if np.isfinite(value) else "NA",
                  ha="center", va="center", color="white" if abs(value) > .62 else "black")
    fig.colorbar(image, ax=axis, label="Aligned Pearson r")
    save(fig, "client_correlation.png", "Pairwise Pearson correlation over shared valid expert-fit hour endings.")
    for filename, table in (("eda_summary.csv", descriptions), ("eda_lags.csv", lags),
                            ("eda_calendar_profiles.csv", profiles), ("eda_pairwise.csv", pairs),
                            ("figure_captions.csv", captions)):
        write_table(directory / filename, table)
