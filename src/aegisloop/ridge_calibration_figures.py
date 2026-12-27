"""Descriptive in-sample calibration plots for the frozen Ridge point forecast."""

from matplotlib.figure import Figure
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
import numpy as np
from scipy.special import ndtr

from aegisloop.baseline_figures import first_week
from aegisloop.gaussian import interval90
from aegisloop.ridge_figures import plot_hourly
from aegisloop.windows import STEP


def plot_client(out, client, t, y, mu, sd, rows):
    week = first_week(t)
    mask = (t >= week) & (t < week + 168*STEP)
    fig = Figure(figsize=(12,8), layout="constrained")
    grid = fig.add_gridspec(3,4)
    ax = fig.add_subplot(grid[0,:])
    lo, hi = interval90(mu[mask],sd[mask])
    ax.fill_between(t[mask], lo, hi, alpha=.2, label="Central 90%")
    plot_hourly(ax,t[mask],y[mask],"Observed")
    plot_hourly(ax,t[mask],mu[mask],"Issued mean")
    ax.set(ylabel="Demand (kW)",title=f"First complete midnight-start week from {str(week)[:10]}")
    locator = AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    ax.legend(ncol=3)
    ax = fig.add_subplot(grid[1,:2])
    ax.hist(ndtr((y-mu)/sd),bins=np.linspace(0,1,11))
    ax.axhline(len(y)/10,color="black",linestyle=":")
    ax.set(xlabel="Predictive CDF at observed demand (PIT)",ylabel="Count")
    ax = fig.add_subplot(grid[1,2:])
    ax.plot([.5,.9],[.5,.9],color="black",linestyle=":")
    for row in rows:
        ax.plot([.5,.8,.9],[row[f"coverage{n}"] for n in (50,80,90)],"o-",label=row["model"])
    ax.set(xlabel="Nominal central coverage",ylabel="Empirical coverage")
    ax.legend()
    ax = fig.add_subplot(grid[2,:2])
    ax.hist(y-mu,bins=45)
    ax.set(xlabel="Observed minus issued mean (kW)",ylabel="Count")
    ax = fig.add_subplot(grid[2,2:])
    ax.bar([r["model"] for r in rows],[r["normalized_crps"] for r in rows])
    ax.set_ylabel("Mean CRPS / training SD")
    fig.suptitle(f"{client} | In-sample expert calibration")
    fig.savefig(out/f"{client}_diagnostics.png",dpi=150)
