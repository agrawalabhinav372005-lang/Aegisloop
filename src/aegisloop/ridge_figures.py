"""Nine development diagnostics per selected Ridge model."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.dates import ConciseDateFormatter, AutoDateLocator

from aegisloop.windows import STEP


def plot_hourly(axis, times, values, label):
    """Insert line breaks at discontinuities without dropping valid endpoints."""
    breaks = np.flatnonzero(np.diff(times) != STEP) + 1
    axis.plot(np.insert(times, breaks, np.datetime64("NaT", "s")),
              np.insert(np.asarray(values, dtype=float), breaks, np.nan),
              linewidth=.9, label=label)


def diagnostics(out: Path, client, sweep, curve, model, blocks, acf, times, actual, pred, week):
    fig = Figure(figsize=(15, 11), layout="constrained")
    axes = fig.subplots(3,3).flatten()
    fig.suptitle(f"{client} | Ridge development diagnostics | selected alpha {model.alpha:g}")
    for part, label in (("expert_fit","Fit"), ("expert_validation","Validation")):
        rows = [r for r in sweep if r["partition"] == part and r["alpha"]>0]
        logs = np.log10([r["alpha"] for r in rows])
        axes[0].plot(logs,[r["RMSE_kW"] for r in rows],"o-",label=label)
        sizes = [r for r in curve if r["partition"] == part]
        axes[2].plot([r["fit_n"] for r in sizes],[r["RMSE_kW"] for r in sizes],"o-",label=label)
    axes[0].set(xlabel="log10(alpha)",ylabel="RMSE (kW)",title="Regularization")
    axes[0].axvline(np.log10(model.alpha),color="gray",linestyle=":")
    axes[0].legend()
    path = [r for r in sweep if r["partition"] == "expert_fit" and r["alpha"] > 0]
    axes[1].plot(np.log10([r["alpha"] for r in path]), [r["norm"] for r in path], "o-")
    axes[1].set(xlabel="log10(alpha)",ylabel="L2 norm",title="Coefficient shrinkage")
    axes[2].set(xlabel="Earliest fitting samples",ylabel="RMSE (kW)",title="Post-selection learning curve")
    axes[2].legend()
    axes[3].bar(np.arange(48,0,-1),model.coefficients)
    axes[3].set(xlabel="Lag (hours before target)",ylabel="Standardized coefficient",title="Fitted coefficients")
    mask = (times>=week)&(times<week+168*STEP)
    for values,label in ((actual,"Actual"),(pred,"Ridge")):
        plot_hourly(axes[4], times[mask], values[mask], label)
    locator = AutoDateLocator(minticks=3,maxticks=6)
    axes[4].xaxis.set_major_locator(locator)
    axes[4].xaxis.set_major_formatter(ConciseDateFormatter(locator))
    axes[4].set(title="Fixed validation week",ylabel="Demand (kW)")
    axes[4].legend()
    errors = actual-pred
    axes[5].hist(errors,bins=45)
    axes[5].set(xlabel="Actual minus predicted (kW)",ylabel="Forecast count",title="Validation residuals")
    axes[6].plot([r["lag"] for r in acf],[r["pearson"] for r in acf])
    axes[6].set(xlabel="Elapsed lag (h)",ylabel="Pearson r",title="Validation residual autocorrelation")
    for method in ("ridge","persistence","seasonal_naive"):
        b = [r for r in blocks if r["model"]==method]
        axes[7].plot([r["block"] for r in b],[r["RMSE_kW"] for r in b],"o-",label=method)
    axes[7].set(xlabel="Validation block",ylabel="RMSE (kW)",title="Chronological stability",xticks=[1,2,3,4])
    axes[7].legend()
    axes[8].scatter(actual,pred,s=3,alpha=.35)
    bounds = [min(actual.min(),pred.min()),max(actual.max(),pred.max())]
    axes[8].plot(bounds,bounds,color="gray",linestyle="--")
    axes[8].set(xlabel="Actual (kW)",ylabel="Ridge (kW)",title="Validation predictions")
    fig.savefig(out/f"{client}_diagnostics.png",dpi=150)
