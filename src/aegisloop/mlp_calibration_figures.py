"""Calibration-period distributions and conditional sharpness diagnostics."""

import numpy as np
from matplotlib.figure import Figure
from scipy.special import ndtr

from aegisloop.baseline_figures import first_week
from aegisloop.gaussian import interval90
from aegisloop.ridge_figures import plot_hourly
from aegisloop.windows import STEP


def plot(out,client,t,raw,mean,sd,c,records,groups):
    week = first_week(t)
    mask = (t>=week)&(t<week+168*STEP)
    if mask.sum()!=168 or not np.all(np.diff(t[mask])==STEP):
        raise ValueError("Incomplete calibration week")
    fig = Figure(figsize=(15,12),layout="constrained")
    grid = fig.add_gridspec(4,3)
    week_ax = fig.add_subplot(grid[0,:])
    axes = [fig.add_subplot(grid[i//3+1,i%3]) for i in range(9)]
    colors = {"original":"tab:blue","selected":"tab:orange"}
    for name,k in (("original",1.),("selected",c)):
        color = colors[name]
        lo,hi = interval90(mean[mask],k*sd[mask])
        week_ax.fill_between(t[mask],lo,hi,color=color,alpha=.14)
        week_ax.plot(t[mask],hi,color=color,lw=.8,label=f"{name} 90%")
        week_ax.plot(t[mask],lo,color=color,lw=.8)
        z = (raw-mean)/(k*sd)
        axes[0].hist(ndtr(z),bins=np.linspace(0,1,11),histtype="step",label=name,color=color)
        axes[1].ecdf(k*sd,label=name,color=color)
        axes[2].ecdf(z,label=name,color=color)
        r = next(r for r in records if r["model"]==name)
        levels = [50,80,90]
        coverage = [r[f"coverage{i}"] for i in levels]
        axes[3].plot(np.array(levels)/100,coverage,"o-",label=name,color=color)
        axes[4].plot([r[f"width{i}_kw"] for i in levels],coverage,"o-",label=name,color=color)
    plot_hourly(week_ax,t[mask],raw[mask],"Observed")
    plot_hourly(week_ax,t[mask],mean[mask],"Shared forecast mean")
    week_ax.set_ylabel("Demand (kW)")
    week_ax.legend(ncol=4)
    axes[0].set(xlabel="Predictive CDF at observation",ylabel="PIT bin count")
    axes[1].set(xlabel="Predictive SD (kW)",ylabel="Cumulative fraction")
    axes[2].set(xlabel="Standardized residual",ylabel="Cumulative fraction")
    axes[3].plot([.5,.9],[.5,.9],":",color="gray")
    axes[3].set(xlabel="Nominal coverage",ylabel="Observed coverage")
    axes[4].set(xlabel="Interval width (kW)",ylabel="Observed coverage")
    for ax in axes[:5]:
        ax.legend(fontsize=8)
    methods = [r for r in records if r["model"]!="unconstrained"]
    for ax,key in zip(axes[5:7],("crps_z","nll_z")):
        ax.bar([r["model"] for r in methods],[r[key] for r in methods])
        ax.tick_params(axis="x",labelrotation=20)
        ax.set_ylabel("Normalized "+key.split("_")[0].upper())
    if groups:
        for ax,key in zip(axes[7:],("coverage90","width90_kw")):
            for name in colors:
                group = [r for r in groups if r["model"]==name]
                ax.plot([r["group"] for r in group],[r[key] for r in group],"o",label=name)
            ax.set_ylabel("90% coverage" if key=="coverage90" else "90% width (kW)")
            ax.tick_params(axis="x",labelrotation=20)
            ax.legend()
    else:
        for ax in axes[7:]:
            ax.set_visible(False)
    fig.suptitle(f"{client} | In-sample calibration diagnostics")
    fig.savefig(out/f"{client}_calibration.png",dpi=145)
