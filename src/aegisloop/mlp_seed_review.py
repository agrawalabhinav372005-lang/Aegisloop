"""Summarize repeated MLP fits on one chronological development partition."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from aegisloop.baselines import _scores
from aegisloop.gaussian import central_interval
from aegisloop.mlp_screen import context, read
from aegisloop.mlp_screen_review import group_masks, metrics
from aegisloop.mlp_seeds import CONFIGS, SCREEN, SEEDS, checkpoint, snapshot
from aegisloop.mlp_training import load_model
from aegisloop.ridge import RidgeExpert
from aegisloop.ridge_training import PARTS, aligned_acf
from aegisloop.windows import write_table

METRICS = ("crps_z","nll_z","normalized_MAE","normalized_RMSE","MAE_kW","RMSE_kW",
           "coverage50","coverage80","coverage90","width50_kw","width80_kw","width90_kw")


def safeguard(original: dict, corrected: dict) -> bool:
    return (corrected["crps_z"] <= 1.05*original["crps_z"]
            and corrected["nll_z"] <= original["nll_z"]-.25*abs(original["nll_z"])
            and corrected["restart_coverage"] >= original["restart_coverage"]+.10)


def decision(client: str, rows: list[dict]) -> str:
    """Require complete finite seed series. Empty selection requests review."""
    means, deployment = {}, {}
    for name in CONFIGS[client]:
        series = sorted((r for r in rows if r["candidate"]==name),key=lambda r:r["seed"])
        keys = ["crps_z","nll_z"] + (["restart_coverage"] if client=="MT_131" else [])
        if [r["seed"] for r in series]!=list(SEEDS) or not all(
                np.isfinite(r[k]) for r in series for k in keys):
            continue
        means[name] = {k:np.mean([r[k] for r in series]) for k in keys}
        deployment[name] = series[0]
    if client=="MT_131":
        if len(means)==2 and all(safeguard(d["original"],d["F2"]) for d in (means,deployment)):
            return "F2"
        return ""
    return min(means,key=lambda n:(means[n]["crps_z"],n!="R2"),default="")


def quantiles(sd):
    return dict(zip(("sd_min","sd_p05","sd_p25","sd_median","sd_p75","sd_p95","sd_max"),
                    np.quantile(sd,[0,.05,.25,.5,.75,.95,1])))


def summarize(rows):
    """Across-seed dispersion uses sample SD on complete matched seed panels."""
    result = []
    for client,names in CONFIGS.items():
        for name in names:
            for part in PARTS:
                group = sorted((r for r in rows if (r["client"],r["candidate"],r["partition"])
                                ==(client,name,part)),key=lambda r:r["seed"])
                if [r["seed"] for r in group]!=list(SEEDS):
                    continue
                for key in METRICS:
                    values = [r[key] for r in group]
                    result.append(dict(client=client,candidate=name,partition=part,metric=key,
                                       **dict(zip(("seed7","seed21","seed42"),values)),mean=np.mean(values),
                                       sample_sd=np.std(values,ddof=1),minimum=min(values),maximum=max(values)))
    return result


def review(out: Path) -> None:
    plan = read(SCREEN/"protocol.json")
    protocol = read(out/"seed_protocol.json")
    if snapshot(plan)!=read(out/"source_hashes.json"):
        raise ValueError("Pinned experiments changed")
    torch.set_num_threads(1)
    tables = defaultdict(list)
    health = ["# MLP seed stability", "", "All comparisons reuse expert_validation.", ""]
    for client,names in CONFIGS.items():
        _, ref, _, scaler, manifest, (data,t,origins,previous) = context(plan,client)
        series = []
        fig = Figure(figsize=(12,4*len(names)),layout="constrained")
        axes = fig.subplots(len(names),2,squeeze=False)
        block = next(b for b in manifest["development_blocks"] if b["name"]==PARTS[1])
        start,end = [np.datetime64(block[k],"s") for k in ("start","end_exclusive")]
        blocks = [(t>=start+(end-start)*i/4)&(t<start+(end-start)*(i+1)/4) for i in range(4)]
        if client=="MT_161":
            ridge_dir = Path("runs")/plan["ridge"]
            point = RidgeExpert.load(ridge_dir/f"{client}_selected.json")
            x,_,actual = data[PARTS[1]]
            ridge = point.predict_kw(x,scaler)
            with np.load(ridge_dir/f"{client}_issued.npz") as issued:
                np.testing.assert_array_equal(origins,issued["forecast_origins"][12005:])
                np.testing.assert_array_equal(t,issued["target_timestamps"][12005:])
                np.testing.assert_allclose(ridge,issued[str(point.alpha)][12005:],rtol=1e-13,atol=1e-10)
            for i,mask in enumerate([np.ones(len(t),bool),*blocks]):
                tables["block_results"].append(dict(client=client,candidate="ridge",seed="",block=i,
                                                    **_scores(actual[mask],ridge[mask],scaler.sd)))
        for j,name in enumerate(names):
            for seed in SEEDS:
                key = dict(client=client,candidate=name,seed=seed)
                path = checkpoint(out,plan,client,name,seed)
                if (path/"failure.json").exists():
                    tables["failed_runs"].append(dict(**key,**read(path/"failure.json")))
                    continue
                model,used_scaler = load_model(path)
                meta = read(path/"model.json")
                expected = protocol["configurations"][client][name] | {"seed":seed}
                if meta["settings"]!=expected or used_scaler!=scaler or meta["inputs"]!=ref["inputs"]:
                    raise ValueError("Checkpoint configuration or source mismatch")
                with (path/"epochs.csv").open() as stream:
                    history = list(csv.DictReader(stream))
                if not all(np.isfinite(float(v)) for r in history for k,v in r.items() if k!="partition"):
                    raise ValueError("Nonfinite training history")
                val = [r for r in history if r["partition"]==PARTS[1]]
                best = min(val,key=lambda r:float(r["crps_z"]))
                if int(best["epoch"])!=meta["best_epoch"] or len(val)!=meta["stopping_epoch"]:
                    raise ValueError("Restored epoch mismatch")
                for part in PARTS:
                    x,y,actual = data[part]
                    mu,sd = model.predict_distribution(x)
                    if part==PARTS[1]:
                        with np.load(path/"selected_validation.npz") as issued:
                            np.testing.assert_array_equal(mu,issued["mean_z"])
                            np.testing.assert_array_equal(sd,issued["sd_z"])
                    scores = metrics(y,actual,mu,sd,scaler)
                    h = [r for r in history if r["partition"]==part]
                    np.testing.assert_allclose(scores["crps_z"],float(h[meta["best_epoch"]-1]["crps_z"]),rtol=1e-13)
                    row = dict(**key,partition=part,**scores,**quantiles(sd),near_floor=np.mean(sd<=2*model.floor),
                               best_epoch=meta["best_epoch"],stop_epoch=len(val),seconds=meta["elapsed_seconds"],
                               parameter_l2=np.sqrt(sum(p.detach().double().square().sum().item() for p in model.parameters())),
                               best_gradient_mean=best["grad_mean"],max_gradient=max(float(r["grad_max"]) for r in val),
                               mean_clipped_fraction=np.mean([float(r["clipped_fraction"]) for r in val]),
                               checkpoint=str(path/"best.pt"),sha256=meta["state"]["sha256"])
                    for ax,metric in zip(axes[j],("nll_z","crps_z")):
                        ax.plot([int(r["epoch"]) for r in h],[float(r[metric]) for r in h],
                                color=f"C{SEEDS.index(seed)}",ls="--" if part==PARTS[0] else "-",
                                label=f"{seed} {part[7:]}")
                        ax.set(title=f"{name} · {metric}",xlabel="Epoch",ylabel=metric)
                    tables["seed_results"].append(row)
                series.append(row)
                m,s = scaler.inverse_mean(mu),scaler.inverse_sd(sd)
                if client=="MT_161":
                    row["lag1_acf"],row["lag1_pairs"] = aligned_acf(t,actual-m,1)
                    for i,mask in enumerate([np.ones(len(t),bool),*blocks]):
                        tables["block_results"].append(dict(**key,block=i,**_scores(actual[mask],m[mask],scaler.sd)))
                if client=="MT_131":
                    for label,mask in group_masks(actual,previous).items():
                        g = dict(**key,group=label,count=int(mask.sum()))
                        if mask.any():
                            g.update(metrics(y[mask],actual[mask],mu[mask],sd[mask],scaler),**quantiles(sd[mask]))
                            for level in (50,80,90):
                                lo,hi = central_interval(m[mask],s[mask],level/100)
                                g[f"covered{level}"] = int(((lo<=actual[mask])&(actual[mask]<=hi)).sum())
                        tables["subgroup_seed_results"].append(g)
                        if label=="leaving_zero":
                            if g["count"]!=87:
                                raise ValueError("Unexpected restart population")
                            row["restart_coverage"] = g["covered90"]/87
                            row["restart_width"] = g["width90_kw"]
        for ax in axes.flat:
            ax.legend(fontsize=7)
        fig.suptitle(client+" | Selected configurations across initializations")
        fig.savefig(out/f"{client}_trajectories.png",dpi=125)
        winner = decision(client,series)
        selected = [r for r in series if r["candidate"]==winner]
        deployment = next((r for r in selected if r["seed"]==7),{})
        flagged = bool(selected and all(deployment["crps_z"]>1.05*r["crps_z"] for r in selected if r["seed"]!=7))
        tables["final_configuration_selection"].append(dict(client=client,configuration=winner,
            status="selected" if winner else "scientific review required",deployment_seed=7,
            seed7_review_flag=flagged,checkpoint=deployment.get("checkpoint",""),sha256=deployment.get("sha256","")))
        health.append(f"- {client}: {winner or 'review required'}. Deployment seed 7 deviation flag: {flagged}.")
        for name in names:
            group = [r for r in series if r["candidate"]==name]
            if not group:
                continue
            crps = [r["crps_z"] for r in group]
            health.append(f"  - {name}: validation CRPS {min(crps):.5f}–{max(crps):.5f}, "
                          f"90% coverage {min(r['coverage90'] for r in group):.1%}–"
                          f"{max(r['coverage90'] for r in group):.1%}. "
                          f"Worst absolute standardized error {max(r['abs_z_max'] for r in group):.2f}.")
            if client=="MT_131":
                worst = min(group,key=lambda r:r["restart_coverage"])
                health.append(f"    Lowest restart coverage {worst['restart_coverage']:.1%} "
                              f"at seed {worst['seed']}, mean width {worst['restart_width']:.2f} kW.")
        fig = Figure(figsize=(7,4),layout="constrained")
        ax = fig.subplots()
        for name in names:
            group = [r for r in series if r["candidate"]==name]
            ax.plot([r["seed"] for r in group],[r["crps_z"] for r in group],"o-",label=name)
        ax.set(title=client+" | Paired validation scores",xlabel="Initialization seed",ylabel="Normalized CRPS",xticks=SEEDS)
        ax.legend()
        fig.savefig(out/f"{client}_seed_crps.png",dpi=125)
        if len(names)==2:
            for seed in SEEDS:
                pair = {r["candidate"]:r for r in series if r["seed"]==seed}
                if len(pair)==2:
                    corrected,original = pair[names[1]],pair["original"]
                    keys = [*METRICS,"restart_coverage" if client=="MT_131" else "lag1_acf"]
                    tables["paired_seed_differences"].append(dict(client=client,corrected=names[1],seed=seed,
                        **{k:corrected[k]-original[k] for k in keys}))
            fig = Figure(figsize=(8,4),layout="constrained")
            ax = fig.subplots()
            if client=="MT_131":
                for r in series:
                    ax.scatter(r["restart_width"],r["restart_coverage"])
                    ax.annotate(f'{r["candidate"]} {r["seed"]}',(r["restart_width"],r["restart_coverage"]),fontsize=8)
                ax.set(xlabel="Mean 90% restart interval width (kW)",ylabel="Restart coverage",ylim=(0,1))
            else:
                for name,seed in [("ridge",""),*((n,k) for n in names for k in SEEDS)]:
                    group = [r for r in tables["block_results"] if r["candidate"]==name and r["seed"]==seed]
                    ax.plot([r["block"] for r in group],[r["RMSE_kW"] for r in group],"o-",label=f"{name} {seed}")
                ax.set(xlabel="Validation period (0 = full, 1–4 = quarters)",ylabel="RMSE (kW)",xticks=range(5))
                ax.legend(fontsize=7,ncol=2)
            ax.set_title(client+" | Selection-period diagnostics")
            fig.savefig(out/f"{client}_conditional.png",dpi=125)
    tables["seed_summary"] = summarize(tables["seed_results"])
    for name,records in tables.items():
        fields = dict.fromkeys(k for r in records for k in r)
        write_table(out/f"{name}.csv",[fields | r for r in records])
    health.extend(["", "Repeated initializations measure optimization sensitivity on a fixed period. "
                   "Subgroup errors reveal conditional overconfidence even when aggregate intervals are wide. "
                   "Block differences can reflect changes in demand, and a fit-validation gap alone cannot "
                   "identify overfitting. See the Phase 3.3E report for paired comparisons and interpretation."])
    (out/"model_health_summary.md").write_text("\n".join(health)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    review(parser.parse_args().run)
