"""Paired development diagnostics using saved, immutable expert forecasts."""

from collections import defaultdict

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import rankdata

from aegisloop.baselines import _scores
from aegisloop.complementarity import MLP, ORACLE, PARTS, PINS, targets
from aegisloop.gaussian import central_interval, gaussian_scores
from aegisloop.mixture import GaussianPair
from aegisloop.mlp_screen import read
from aegisloop.model_ready import ClientScaler
from aegisloop.windows import STEP, write_table


def correlation(a,b):
    if len(a)<2 or np.ptp(a)==0 or np.ptp(b)==0:
        return None
    return float(np.corrcoef(a,b)[0,1])


def regimes(features,six,medians):
    masks = {}
    for col,name,cut in zip((1,4,2),("variability","lag24","trend"),medians):
        masks[name+"_high"] = features[:,col]>cut
        masks[name+"_low_or_equal"] = ~masks[name+"_high"]
    masks["last_six_zero"] = six
    masks["other_history"] = ~six
    return masks


def rolling(t,values):
    left = np.searchsorted(t,t-168*STEP,side="right")
    n = np.arange(1,len(t)+1)-left
    sums = np.r_[0.,np.cumsum(values)]
    return (sums[1:]-sums[left])/n,n


def wins(delta):
    return dict(ridge=int((delta<0).sum()),mlp=int((delta>0).sum()),ties=int((delta==0).sum()))


def oracle(r,m):
    best = np.minimum(r,m)
    return dict(label=ORACLE,crps_z=best.mean(),gain_vs_ridge=(r-best).mean(),
                gain_vs_mlp=(m-best).mean(),**wins(r-m))


def score_row(y,mean,nll,crps,intervals,scaler):
    row = _scores(y,mean,scaler.sd)
    row.update(normalized_bias=row["bias_kW"]/scaler.sd,nll_kw=nll.mean()+np.log(scaler.sd),
               nll_z=nll.mean(),crps_z=crps.mean(),crps_kw=crps.mean()*scaler.sd)
    for tag,(lo,hi) in intervals.items():
        row[f"picp{tag}"] = ((lo<=y)&(y<=hi)).mean()
        row[f"width{tag}_kw"] = (hi-lo).mean()
        row[f"width{tag}_z"] = (hi-lo).mean()/scaler.sd
    return row


def analyze(out,protocol,frozen):
    tables = defaultdict(list)
    for client in PINS:
        scaler = ClientScaler(**read(MLP/f"{client}_calibrated.json")["scaler"])
        frozen_w = frozen[client]["ridge_weight"]
        fig = Figure(figsize=(14,10),layout="constrained")
        axes = fig.subplots(3,3)
        for col,part in enumerate(PARTS):
            key = dict(client=client,partition=part)
            with np.load(out/f"{client}_{part}.npz") as f:
                y = targets(out,protocol,client,part)
                t,m,s,kw,skw = [f[k] for k in ("target_timestamps","means_z","scales_z","means_kw","scales_kw")]
                masks = regimes(f["gate_features"],f["last_six_zero"],frozen[client]["medians"])
                if client=="MT_131":
                    masks["retrospective_restart"] = f["last_zero"]&(y>0)
            z = scaler.normalize(y)
            all_scores = {}
            for i,name in enumerate(("ridge","mlp")):
                nll,crps = gaussian_scores(z,m[:,i],s[:,i])
                all_scores[name] = crps
                intervals = {k:central_interval(kw[:,i],skw[:,i],k/100) for k in (50,90)}
                tables["individual_expert_metrics"].append(dict(**key,model=name,
                    **score_row(y,kw[:,i],nll,crps,intervals,scaler)))
            for name,w in (("uniform",.5),("constant",frozen_w)):
                mixture = GaussianPair(m,s,[w,1-w])
                nll,crps = mixture.scores(z)
                all_scores[name] = crps
                mean,variance = mixture.moments()
                intervals = {k:tuple(scaler.inverse_mean(mixture.quantile(p)) for p in
                                     ((1-k/100)/2,(1+k/100)/2)) for k in (50,90)}
                tables["mixture_metrics"].append(dict(**key,model=name,ridge_weight=w,
                    mean_variance_kw2=variance.mean()*scaler.sd**2,
                    **score_row(y,scaler.inverse_mean(mean),nll,crps,intervals,scaler)))
            r,l = all_scores["ridge"],all_scores["mlp"]
            delta = r-l
            residual = y[:,None]-kw
            a,b = residual.T
            crps_wins = wins(delta)
            point_wins = wins(abs(a)-abs(b))
            comp = dict(**key,count=len(y),pearson=correlation(a,b),spearman=correlation(rankdata(a),rankdata(b)),
                        absolute_corr=correlation(abs(a),abs(b)),mean_delta=delta.mean(),sd_delta=delta.std(ddof=1))
            for kind,counts in (("point",point_wins),("crps",crps_wins)):
                for model,n in counts.items():
                    comp[f"{kind}_{model}_count"] = n
                    comp[f"{kind}_{model}_fraction"] = n/len(y)
            for q in (0,5,25,50,75,95,100):
                comp[f"delta_p{q}"] = np.percentile(delta,q)
            tables["complementarity"].append(comp)
            diagnostic = oracle(r,l)
            tables["oracle_diagnostics"].append(dict(**key,count=len(y),**diagnostic,
                gap_uniform=all_scores["uniform"].mean()-diagnostic["crps_z"],
                gap_constant=all_scores["constant"].mean()-diagnostic["crps_z"]))
            for group,mask in masks.items():
                tables["conditional_metrics"].append(dict(**key,group=group,count=mask.sum(),
                    **{name:(v[mask].mean() if mask.any() else None) for name,v in all_scores.items()},
                    **{k+"_wins":n for k,n in wins(delta[mask]).items()}))
            rr,n = rolling(t,r)
            ll,_ = rolling(t,l)
            tables["rolling_metrics"].extend(dict(**key,target_timestamp=str(stamp),count=count,
                ridge_crps_z=x,mlp_crps_z=v) for stamp,count,x,v in zip(t,n,rr,ll))
            ax = axes[0,col]
            ax.scatter(a,b,s=3,alpha=.3)
            ax.set(title=part,xlabel="Ridge residual (kW)",ylabel="MLP residual (kW)")
            axes[1,col].hist(delta,bins=45)
            axes[1,col].axvline(0,color="black",lw=.8)
            axes[1,col].set(xlabel="Ridge minus MLP normalized CRPS",ylabel="Forecast count")
            for val,label in ((rr,"Ridge"),(ll,"MLP")):
                from aegisloop.ridge_figures import plot_hourly
                plot_hourly(axes[2,col],t,val,label)
            axes[2,col].set(ylabel="Trailing 168 h normalized CRPS")
            axes[2,col].tick_params(axis="x",labelrotation=25)
            axes[2,col].legend()
        fig.suptitle(client+" | Expert complementarity by chronological partition")
        fig.savefig(out/f"{client}_complementarity.png",dpi=130)
    for part in PARTS:
        for model in ("ridge","mlp","uniform","constant"):
            rows = [r for r in tables["individual_expert_metrics"]+tables["mixture_metrics"]
                    if r["partition"]==part and r["model"]==model]
            tables["macro"].append(dict(partition=part,model=model,clients=len(rows),
                **{k:np.mean([r[k] for r in rows]) for k in ("crps_z","nll_z","normalized_MAE","normalized_RMSE",
                    "normalized_bias","picp50","picp90","width50_z","width90_z")}))
    for name,rows in tables.items():
        write_table(out/f"{name}.csv",rows)
