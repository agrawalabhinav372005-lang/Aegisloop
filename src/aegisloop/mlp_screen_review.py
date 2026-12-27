"""Score restored screen checkpoints on the original fitting and selection rows."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from aegisloop.baselines import CLIENTS, _scores
from aegisloop.gaussian import gaussian_scores, interval90
from aegisloop.mlp_screen import context, inventory, read, save
from aegisloop.mlp_training import load_model
from aegisloop.ridge_calibration import scores
from aegisloop.ridge_training import PARTS, aligned_acf
from aegisloop.windows import write_table


def select(client, rows):
    """Apply fixed thresholds to full-precision validation scores."""
    valid = [r for r in rows if all(np.isfinite(r[k]) for k in ("crps_z", "nll_z", "RMSE_kW"))]
    original = next(r for r in rows if r["candidate"] == "original")
    if client == "MT_131":
        eligible = [r for r in valid if r is not original and
                    r["nll_z"] <= .75 * original["nll_z"] and
                    r["transition_coverage"] >= original["transition_coverage"] + .10 and
                    r["crps_z"] <= 1.05 * original["crps_z"]]
        return min(eligible, key=lambda r: (r["crps_z"], r["candidate"]), default=None)
    best = min(valid, key=lambda r: (r["crps_z"], r["candidate"]))
    close = [r for r in valid if r["crps_z"] <= 1.01 * best["crps_z"] and
             r["nll_z"] <= best["nll_z"] and r["RMSE_kW"] <= best["RMSE_kW"]]
    return min(close, key=lambda r: (r["parameters"], r["crps_z"], r["candidate"]))


def metrics(y, raw, mu, sd, scaler):
    m, s = scaler.inverse_mean(mu), scaler.inverse_sd(sd)
    nll, crps = gaussian_scores(y, mu, sd)
    z = (raw - m) / s
    result = dict(**scores(raw, m, s, scaler.sd), **_scores(raw, m, scaler.sd),
                  nll_z=nll.mean(), crps_z=crps.mean(), z_mean=z.mean(), z_max=z.max(),
                  abs_z_max=np.abs(z).max(), nll_z_p99=np.quantile(nll,.99),
                  nll_z_p999=np.quantile(nll,.999), nll_z_max=nll.max())
    return result


def group_masks(raw, previous):
    return dict(zero=raw==0, positive=raw>0, entering_zero=(previous[:,-1]>0)&(raw==0),
                leaving_zero=(previous[:,-1]==0)&(raw>0), all_48_inputs_zero=(previous==0).all(axis=1),
                last_six_zero=(previous[:,-6:]==0).all(axis=1))


def review(out: Path):
    plan = read(out / "protocol.json")
    before = read(out / "original_hashes.json")
    if inventory(plan) != before:
        raise ValueError("Reference inventory changed")
    torch.set_num_threads(1)
    tables = defaultdict(list)
    for client in CLIENTS:
        original, ref, _, scaler, manifest, (data,t,origins,previous) = context(plan, client)
        changes = plan["candidates"].get(client, {})
        traces = {}
        rows = []
        block = next(b for b in manifest["development_blocks"] if b["name"] == PARTS[1])
        a,b = (np.datetime64(block[k],"s") for k in ("start","end_exclusive"))
        blocks = [(t>=a+(b-a)*i/4)&(t<a+(b-a)*(i+1)/4) for i in range(4)]
        with np.load(original/"validation.npz") as issued:
            np.testing.assert_array_equal(t, issued["target_timestamps"])
            np.testing.assert_array_equal(origins, issued["forecast_origins"])
        raw = data[PARTS[1]][2]
        if client == "MT_161":
            from aegisloop.ridge import RidgeExpert
            ridge_dir = Path("runs") / plan["ridge"]
            ridge = RidgeExpert.load(ridge_dir/f"{client}_selected.json")
            ridge_kw = ridge.predict_kw(data[PARTS[1]][0], scaler)
            with np.load(ridge_dir/f"{client}_issued.npz") as issued:
                np.testing.assert_array_equal(t, issued["target_timestamps"][12005:])
                np.testing.assert_array_equal(origins, issued["forecast_origins"][12005:])
                np.testing.assert_allclose(ridge_kw, issued[str(ridge.alpha)][12005:], rtol=1e-13, atol=1e-10)
            for i, mask in enumerate([np.ones(len(t), bool), *blocks]):
                tables["ridge_comparison"].append(dict(client=client, candidate="ridge", block=i,
                                                       **_scores(raw[mask], ridge_kw[mask], scaler.sd)))
        for name, change in {"original":{}, **changes}.items():
            directory = original if name == "original" else out/client/name
            model, loaded_scaler = load_model(directory)
            meta = read(directory/"model.json")
            nparam = sum(p.numel() for p in model.parameters())
            if (meta["settings"] != plan["base_settings"] | change or loaded_scaler != scaler
                    or meta["inputs"] != ref["inputs"] or nparam != meta["parameters"]
                    or nparam != (2130 if name == "C1" else 5282)):
                raise ValueError("Unexpected candidate configuration")
            with (directory/"epochs.csv").open() as f:
                history = [{k: (v if k=="partition" else float(v)) for k,v in r.items()}
                           for r in csv.DictReader(f)]
            if not all(np.isfinite(v) for r in history for k,v in r.items() if k!="partition"):
                raise ValueError("Nonfinite training history")
            val = [r for r in history if r["partition"]==PARTS[1]]
            best = min(val, key=lambda r:r["crps_z"])
            if (best["epoch"],best["crps_z"],len(val)) != (meta["best_epoch"],meta["best_crps"],meta["stopping_epoch"]):
                raise ValueError("Checkpoint selection mismatch")
            key = dict(client=client,candidate=name)
            for r in val:
                tables["gradient_diagnostics"].append(dict(**key, **{k:r[k] for k in
                    ("epoch","batch_nll","grad_min","grad_mean","grad_max","clipped_fraction")}))
            trajectory = np.array([r["RMSE_kW"] for r in val])
            fit_stats = {}
            for part in PARTS:
                x,y,raw_part = data[part]
                mu,sd = model.predict_distribution(x)
                if part == PARTS[1]:
                    with np.load(directory/"selected_validation.npz") as issued:
                        np.testing.assert_array_equal(mu,issued["mean_z"])
                        np.testing.assert_array_equal(sd,issued["sd_z"])
                stats = metrics(y,raw_part,mu,sd,scaler)
                recorded = next(r for r in history if r["partition"]==part and r["epoch"]==best["epoch"])
                np.testing.assert_allclose([stats[k] for k in ("crps_z","nll_z","RMSE_kW")],
                                           [recorded[k] for k in ("crps_z","nll_z","RMSE_kW")],rtol=1e-12)
                floor = model.floor
                tables["predictive_scale_comparison"].append(dict(**key,partition=part,floor=floor,
                    **dict(zip(("min","p05","p25","p50","p75","p95","max"),np.quantile(sd,[0,.05,.25,.5,.75,.95,1]))),
                    near_floor=np.mean(sd<=2*floor), le_002=np.mean(sd<=.02),
                    le_005=np.mean(sd<=.05),le_010=np.mean(sd<=.10)))
                if part == PARTS[0]:
                    fit_stats = stats
                row = dict(**key,partition=part,**stats,parameters=nparam,
                           parameter_l2=np.sqrt(sum(p.detach().double().square().sum().item() for p in model.parameters())),
                           best_epoch=meta["best_epoch"],stop_epoch=len(val),seconds=meta["elapsed_seconds"])
                for k in ("RMSE_kW","MAE_kW","nll_z","crps_z"):
                    row["minus_fit_"+k] = stats[k]-fit_stats[k]
                for label,seq in (("full",trajectory),("last10",trajectory[-10:])):
                    row[label+"_rmse_sd_kw"] = seq.std()
                    row[label+"_rmse_mean_step_kw"] = np.abs(np.diff(seq)).mean()
                tables["candidate_summary"].append(row)
            m,s = scaler.inverse_mean(mu),scaler.inverse_sd(sd)
            traces[name] = (history,sd,m,s,row)
            rows.append(row)
            if client == "MT_161":
                for lag in (1,24,168):
                    corr,pairs = aligned_acf(t,raw-m,lag)
                    tables["residual_acf"].append(dict(**key,lag=lag,r=corr,pairs=pairs))
                tables["ridge_comparison"].append(dict(**key,block=0,**_scores(raw,m,scaler.sd)))
                for i,mask in enumerate(blocks,1):
                    group = metrics(y[mask],raw[mask],mu[mask],sd[mask],scaler)
                    tables["chronological_block_comparison"].append(dict(**key,block=i,**group))
                    tables["ridge_comparison"].append(dict(**key,block=i,**_scores(raw[mask],m[mask],scaler.sd)))
            if client == "MT_131":
                for label,mask in group_masks(raw,previous).items():
                    if not mask.any():
                        tables["subgroup_comparison"].append(dict(**key,group=label,count=0))
                        continue
                    group = metrics(y[mask],raw[mask],mu[mask],sd[mask],scaler)
                    lo,hi = interval90(m[mask],s[mask])
                    covered = int(((lo<=raw[mask])&(raw[mask]<=hi)).sum())
                    tables["subgroup_comparison"].append(dict(**key,group=label,covered90=covered,
                        nll_z_share=group["count"]*group["nll_z"]/(len(y)*row["nll_z"]),**group))
                    if label=="leaving_zero":
                        if mask.sum()!=87:
                            raise ValueError("Unexpected restart rows")
                        row["transition_coverage"] = covered/87
        winner = select(client,rows)
        for row in rows:
            tables["candidate_selection"].append(dict(client=client,candidate=row["candidate"],
                status=("provisionally retained" if not changes else "shortlisted") if row is winner
                        else ("reference" if row["candidate"]=="original" else "rejected"),
                nll_z=row["nll_z"],crps_z=row["crps_z"],RMSE_kW=row["RMSE_kW"],
                transition_coverage=row.get("transition_coverage","")))
        if changes:
            figures(out,client,traces,t,raw,previous,tables)
    for name,records in tables.items():
        fields = dict.fromkeys(k for row in records for k in row)
        write_table(out/(name+".csv"), [fields | r for r in records])
    if inventory(plan)!=before:
        raise ValueError("Reference file changed during review")
    save(out/"verification.json", dict(unchanged_files=len(before), candidates=len(tables["candidate_selection"]),
                                       partitions=list(PARTS), restored_predictions="exact equality"))


def figures(out,client,traces,t,raw,previous,tables):
    fig = Figure(figsize=(13,8),layout="constrained")
    axes = fig.subplots(2,3).ravel()
    for name,(history,sd,m,s,row) in traces.items():
        for ax,key in zip(axes,("nll_z","crps_z","RMSE_kW")):
            for part in PARTS:
                if key=="RMSE_kW" and part==PARTS[0]:
                    continue
                h = [r for r in history if r["partition"]==part]
                ax.plot([r["epoch"] for r in h],[r[key] for r in h],
                        ls="--" if part==PARTS[0] else "-",label=f"{name} {part[7:]}")
            ax.set(xlabel="Epoch",ylabel=key)
        axes[3].ecdf(sd,label=name)
        axes[4].plot([row[f"width{k}_kw"] for k in (50,80,90)],
                     [row[f"coverage{k}"] for k in (50,80,90)],"o-",label=name)
        if client=="MT_161":
            blocks = [r for r in tables["chronological_block_comparison"] if r["candidate"]==name]
            axes[5].plot([1,2,3,4],[r["RMSE_kW"] for r in blocks],"o-",label=name)
    axes[3].set(xlabel="Predictive SD (normalized)",ylabel="Empirical cumulative fraction")
    axes[4].set(xlabel="Central interval width (kW)",ylabel="Validation coverage (50, 80, 90%)")
    if client=="MT_161":
        axes[5].set(xlabel="Chronological validation quarter",ylabel="RMSE (kW)")
    else:
        axes[5].set_visible(False)
    for ax in axes:
        if ax.get_visible():
            ax.legend(fontsize=7)
    fig.suptitle(client+" | Seed-7 development screen")
    fig.savefig(out/f"{client}_screen.png",dpi=140)
    if client=="MT_131":
        mask = group_masks(raw,previous)["leaving_zero"]
        fig = Figure(figsize=(13,8),layout="constrained")
        for ax,(name,(_,_,m,s,_)) in zip(fig.subplots(len(traces),1,sharex=True,sharey=True),traces.items()):
            lo,hi = interval90(m[mask],s[mask])
            ax.vlines(t[mask],lo,hi,color="steelblue",alpha=.65,label="90% interval")
            ax.scatter(t[mask],m[mask],s=6,label="Mean")
            ax.scatter(t[mask],raw[mask],s=8,color="black",label="Observed")
            ax.set_ylabel(f"{name} (kW)")
            ax.legend(fontsize=7,ncol=3)
        fig.suptitle("MT_131 | All 87 zero-to-positive validation targets")
        fig.savefig(out/"MT_131_restarts.png",dpi=140)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    review(parser.parse_args().run)
