"""Development diagnostics for the CRPS-selected MLP checkpoint."""

import json

import numpy as np
from matplotlib.figure import Figure
from scipy.special import ndtr

from aegisloop import baselines
from aegisloop.gaussian import interval90
from aegisloop.ridge_calibration import scores, verified_point
from aegisloop.ridge_figures import plot_hourly
from aegisloop.ridge_training import PARTS, aligned_acf, matched_baseline
from aegisloop.windows import STEP, write_table


def sustained_zero_summary(previous, actual, mean, sd, scaler, floor):
    """Describe validation forecasts following at least six completed zero hours."""
    mask = (previous[:, -6:] == 0).all(axis=1)
    row = dict(history_hours=6, count=int(mask.sum()))
    if mask.any():
        row.update(scores(actual[mask], mean[mask], sd[mask], scaler.sd))
        row.update(baselines._scores(actual[mask], mean[mask], scaler.sd))
        row.update(sd_z_mean=sd[mask].mean()/scaler.sd, near_floor=(sd[mask]/scaler.sd <= 2*floor).mean())
    return row


def diagnose(out,model,rows,meta,scaler,validation,previous,t,origins,manifest,ridge_dir,ridge_meta,naive):
    x,y,actual = validation
    mu,sd = model.predict_distribution(x)
    m,s = scaler.inverse_mean(mu),scaler.inverse_sd(sd)
    np.savez_compressed(out/"validation.npz",forecast_origins=origins,target_timestamps=t,
                        mean_z=mu,sd_z=sd,mean_kw=m,sd_kw=s)
    client = scaler.client_id
    source = meta["inputs"]
    point = verified_point(ridge_dir/f"{client}_selected.json",client,manifest["clients"][client]["scaler"],
                           source["manifest"],source["archive"])
    ridge = point.predict_kw(x,scaler)
    with np.load(ridge_dir/f"{client}_issued.npz") as issued:
        for key,expected in (("forecast_origins",origins),("target_timestamps",t)):
            if not np.array_equal(issued[key][12005:],expected):
                raise ValueError("Ridge timestamp mismatch")
        if not np.allclose(issued[str(point.alpha)][12005:],ridge,rtol=1e-13,atol=1e-10):
            raise ValueError("Ridge point prediction mismatch")
        ridge = issued[str(point.alpha)][12005:]
    methods = {"mlp":m,"ridge":ridge}
    for method in baselines.MODELS:
        subset = [r for r in naive if r["client_id"]==client and r["baseline_name"]==method]
        methods[method] = matched_baseline(subset,origins,t,actual)
    write_table(out/"point_comparison.csv",[dict(model=k,**baselines._scores(actual,v,scaler.sd))
                                           for k,v in methods.items()])
    masks = {"all":np.ones(len(t),dtype=bool)}
    block = next(b for b in manifest["development_blocks"] if b["name"]==PARTS[1])
    start,end = [np.datetime64(block[k],"s") for k in ("start","end_exclusive")]
    for i in range(4):
        masks[f"block_{i+1}"] = (t>=start+(end-start)*i/4)&(t<start+(end-start)*(i+1)/4)
    if client=="MT_131":
        write_table(out/"sustained_zero.csv", [sustained_zero_summary(previous,actual,m,s,scaler,model.floor)])
        masks.update(zero=actual==0,positive=actual>0,all_48_inputs_zero=(previous==0).all(axis=1),
                     entering_zero=(previous[:,-1]>0)&(actual==0),leaving_zero=(previous[:,-1]==0)&(actual>0))
    diagnostics = []
    for name,mask in masks.items():
        if mask.any():
            diag = dict(**scores(actual[mask],m[mask],s[mask],scaler.sd),
                        **baselines._scores(actual[mask],m[mask],scaler.sd),
                        sd_z_mean=sd[mask].mean(),near_floor=(sd[mask]<=2*model.floor).mean())
        else:
            diag = dict(count=0)
        diagnostics.append(dict(group=name,**diag))
    write_table(out/"validation_groups.csv",diagnostics)
    residual = actual-m
    acf = []
    for lag in range(1,169):
        r,n = aligned_acf(t,residual,lag)
        acf.append(dict(lag=lag,r=r,pairs=n))
    write_table(out/"residual_acf.csv",acf)

    fig = Figure(figsize=(15,10),layout="constrained")
    axes = fig.subplots(2,3).flatten()
    for part in PARTS:
        history = [r for r in rows if r["partition"]==part]
        epochs = [r["epoch"] for r in history]
        for ax,key in zip(axes,("nll_z","crps_z","MAE_kW","RMSE_kW")):
            ax.plot(epochs,[r[key] for r in history],label=part)
            ax.set(xlabel="Epoch",ylabel=key)
    for ax in axes[:4]:
        ax.axvline(meta["best_epoch"],color="green",ls=":",label="Selected")
        ax.axvline(meta["stopping_epoch"],color="gray",ls="--",label="Stop")
        ax.legend(fontsize=8)
    axes[4].plot(epochs,[r["grad_mean"] for r in history],label="Mean")
    axes[4].plot(epochs,[r["grad_max"] for r in history],label="Maximum")
    axes[4].set(xlabel="Epoch",ylabel="Pre-clip gradient norm",yscale="log")
    axes[4].legend()
    axes[5].plot(epochs,[r["clipped_fraction"] for r in history])
    axes[5].set(xlabel="Epoch",ylabel="Fraction of minibatches clipped",ylim=(0,1.05))
    fig.suptitle(f"{client} | Optimization and checkpoint selection")
    fig.savefig(out/"training.png",dpi=130)

    fig = Figure(figsize=(14,10),layout="constrained")
    grid = fig.add_gridspec(3,3)
    ax = fig.add_subplot(grid[0,:])
    start = np.datetime64(ridge_meta["week_start"])
    week = (t>=start)&(t<start+168*STEP)
    if week.sum()!=168 or np.any(np.diff(t[week])!=STEP):
        raise ValueError("incomplete fixed comparison week")
    lo,hi = interval90(m[week],s[week])
    ax.fill_between(t[week],lo,hi,alpha=.22,label="90% interval")
    plot_hourly(ax,t[week],actual[week],"Observed")
    plot_hourly(ax,t[week],m[week],"MLP")
    ax.set_ylabel("Demand (kW)")
    ax.legend(ncol=3)
    ax = fig.add_subplot(grid[1,0])
    ax.hist(sd,bins=40)
    ax.set(xlabel="Predicted SD (normalized)",ylabel="Count")
    ax = fig.add_subplot(grid[1,1])
    ax.hist(ndtr((actual-m)/s),bins=np.linspace(0,1,11))
    ax.axhline(len(t)/10,ls=":",color="black")
    ax.set(xlabel="Predictive CDF at observation",ylabel="Count")
    ax = fig.add_subplot(grid[1,2])
    ax.plot([.5,.8,.9],[diagnostics[0][f"coverage{k}"] for k in (50,80,90)],"o-")
    ax.plot([.5,.9],[.5,.9],":")
    ax.set(xlabel="Nominal coverage",ylabel="Observed coverage")
    ax = fig.add_subplot(grid[2,0])
    ax.hist(residual,bins=45)
    ax.set(xlabel="Actual minus mean (kW)",ylabel="Count")
    ax = fig.add_subplot(grid[2,1])
    ax.plot([r["lag"] for r in acf],[r["r"] for r in acf])
    ax.set(xlabel="Elapsed lag (h)",ylabel="Residual Pearson r")
    ax = fig.add_subplot(grid[2,2])
    ax.bar(range(1,5),[r["RMSE_kW"] for r in diagnostics[1:5]])
    ax.set(xlabel="Chronological validation block",ylabel="RMSE (kW)")
    fig.suptitle(f"{client} | Model-selection validation diagnostics")
    fig.savefig(out/"validation.png",dpi=130)
