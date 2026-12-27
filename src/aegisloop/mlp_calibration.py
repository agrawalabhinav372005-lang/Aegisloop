"""Offline fixed-mean Gaussian scale calibration for frozen MLP checkpoints."""

import csv
import platform
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.special import ndtr

from aegisloop import baselines
from aegisloop.calibration import GaussianBaseline, PARTITION
from aegisloop.data import fingerprint, PAYLOAD_LIMIT
from aegisloop.gaussian import gaussian_scores
from aegisloop.mlp import Settings
from aegisloop.mlp_screen import digest, read, save
from aegisloop.mlp_screen_review import group_masks
from aegisloop.mlp_training import load_model
from aegisloop.ridge_calibration import GaussianRidge, check_times, scores
from aegisloop.run_logging import create_run_dir
from aegisloop.windows import write_table

PROTOCOL = Path("configs/mlp_calibration.json")
META_SHA = {
    "MT_313":"51bec6c24d0915fd423b542abc745a255b337bf12077cfae2fd87539689f93c6",
    "MT_306":"fbcf240996bc29b4496a1652b9d4d98b76ccf90bedf7c6326cec1c2d9e255d9b",
    "MT_161":"1ca624911ab62a72cb82ccbeada63bef4d8b6c298de2b2faeed10cc3e9ad762b",
    "MT_131":"38598cd6843aad6afe6cf526effb4e45b98c4b8bbdbf344647dc28aee60eeac5",
}


def fit_multiplier(actual, mean, sd, lower: float) -> dict:
    """Solve fixed-mean Gaussian NLL in float64, including the zero-RMS limit."""
    y,m,s = [np.asarray(a,dtype=np.float64) for a in (actual,mean,sd)]
    if (y.ndim!=1 or not y.size or y.shape!=m.shape or y.shape!=s.shape or
            not np.isfinite(lower) or lower<=0 or np.any(s<=0) or
            not all(np.isfinite(a).all() for a in (y,m,s))):
        raise ValueError("Expected aligned finite vectors and positive scales and bound")
    z = (y-m)/s
    peak = np.max(np.abs(z))
    rms = float(peak*np.sqrt(np.mean((z/peak)**2))) if peak else 0.
    if not np.isfinite(rms):
        raise ValueError("Nonfinite residual RMS")
    c = max(rms,lower)
    return dict(unconstrained=rms,selected=c,lower=lower,bound_active=rms<lower,
                original_rms=rms,calibrated_rms=rms/c,count=y.size,
                review_flag=min(rms,c)<.5 or max(rms,c)>2.)


class CalibratedMLP:
    """Apply one stored multiplier to each fresh scale prediction."""

    def __init__(self, model, scaler, multiplier: float):
        if not 0 < multiplier < np.inf:
            raise ValueError("Invalid calibration multiplier")
        self.model = model.eval().requires_grad_(False)
        self.scaler = scaler
        self.multiplier = multiplier

    @torch.inference_mode()
    def predict_distribution(self, X_normalized):
        torch.set_num_threads(1)
        mean,sd = self.model.predict_distribution(X_normalized)
        scale = np.asarray(sd,dtype=np.float64)*self.multiplier
        if not np.isfinite(scale).all() or np.any(scale<=0):
            raise ValueError("Invalid calibrated scale")
        return mean,scale

    def predict_kw(self, X_normalized):
        mean,sd = self.predict_distribution(X_normalized)
        return self.scaler.inverse_mean(mean),self.scaler.inverse_sd(sd)

    @classmethod
    def load(cls, path: Path):
        r = read(path)
        source = Path(r["checkpoint"])
        client = r["client"]
        meta = read(source.parent/"model.json")
        fit = r["fit"]
        if (r["version"]!=1 or r["partition"]!=PARTITION or fit["count"]!=2557
                or digest(source.parent/"model.json")!=META_SHA[client]
                or source.name!="best.pt" or digest(source)!=r["checkpoint_sha256"]
                or meta["state"]["sha256"]!=r["checkpoint_sha256"] or meta["scaler"]!=r["scaler"]
                or meta["settings"]!=r["settings"] or meta["best_epoch"]!=r["selected_epoch"]
                or r["inputs"]!=meta["inputs"] or fit["selected"]!=max(fit["lower"],fit["unconstrained"])
                or fit["lower"]!=(1. if client=="MT_131" else .1)):
            raise ValueError("Invalid calibrated MLP metadata")
        model,scaler = load_model(source.parent)
        return cls(model,scaler,fit["selected"])


def rows(paths, key):
    """Read only the accepted calibration slice, never the whole array."""
    archive,start,stop = paths
    if (start,stop)!=(14635,17192):
        raise ValueError("Unexpected expert_calibration boundaries")
    with zipfile.ZipFile(archive) as stream:
        return baselines._prefix(stream,key,stop,start=start)


def diagnostics(y,raw,mu,sd,scaler):
    m,s = scaler.inverse_mean(mu),scaler.inverse_sd(sd)
    nll,crps = gaussian_scores(y,mu,sd)
    z = (np.asarray(y,np.float64)-mu)/sd
    pit = ndtr(z)
    result = dict(**scores(raw,m,s,scaler.sd),**baselines._scores(raw,m,scaler.sd),
                  nll_z=nll.mean(),crps_z=crps.mean(),max_abs_z=np.abs(z).max(),pit_mean=pit.mean())
    for k in (50,80,90):
        result[f"width{k}_z"] = result[f"width{k}_kw"]/scaler.sd
    for name,values in (("sd_z",sd),("residual_z",z)):
        for q in (0,5,25,50,75,95,100):
            result[f"{name}_p{q}"] = np.percentile(values,q)
    result.update({f"pit_bin_{i}":int(n) for i,n in enumerate(np.histogram(pit,np.linspace(0,1,11))[0])})
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Nonfinite diagnostic")
    return result


def selection(plan):
    path = Path("runs")/plan["selection_run"]/"final_configuration_selection.csv"
    if digest(path)!=plan["selection_sha256"]:
        raise ValueError("Selection fingerprint mismatch")
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify_comparator_files(plan: dict) -> None:
    """Anchor Ridge artifacts to the accepted independent repeat's hash inventory."""
    hashes = Path("runs/ridge-calibration-20261217T183910Z-6430bfe2f2534fda86aa368f6e06e0fa/reproducibility.csv")
    if digest(hashes)!="d1b9f2ee227ac538b685a777cd47abc964455fee1f5180fb17a6ca6f19c1a111":
        raise ValueError("Comparator inventory mismatch")
    with hashes.open() as stream:
        for row in csv.DictReader(stream):
            if row["artifact"].endswith(("_gaussian.json","_issued.npz","_selected.json")):
                if digest(Path("runs")/plan["ridge_run"]/row["artifact"])!=row["original_sha256"].lower():
                    raise ValueError("Comparator artifact mismatch")


def issue(out,plan,row):
    client = row["client"]
    checkpoint = Path(row["checkpoint"])
    meta = read(checkpoint.parent/"model.json")
    settings = asdict(Settings())
    settings.update(hidden_dims=[64,32],sigma_floor_normalized=.1 if client=="MT_131" else .01)
    if (row["configuration"]!=("F2" if client=="MT_131" else "original")
            or row["deployment_seed"]!="7" or row["status"]!="selected"
            or digest(checkpoint)!=row["sha256"] or digest(checkpoint.parent/"model.json")!=META_SHA[client]
            or meta["settings"]!=settings or meta["best_epoch"]!=plan["selected_epochs"][client]):
        raise ValueError("Unexpected deployment model")
    model,scaler = load_model(checkpoint.parent)
    if sum(p.numel() for p in model.parameters())!=5282:
        raise ValueError("Unexpected architecture")
    src = meta["inputs"]
    source = Path(src["source"])
    manifest = read(source/"manifest.json")
    info = manifest["clients"][client]
    archive = source/info["artifact"]["path"]
    if (digest(source/"manifest.json")!=baselines.MANIFEST_SHA or src["manifest"]!=fingerprint(source/"manifest.json",PAYLOAD_LIMIT)
            or asdict(scaler)!=info["scaler"] or scaler.client_id!=client
            or src["archive"]!=info["artifact"] or src["archive"]!=fingerprint(archive,PAYLOAD_LIMIT)):
        raise ValueError("Dataset or scaler mismatch")
    paths = (archive,*info["slices"][PARTITION])
    t,o,x = [rows(paths,k) for k in ("target_timestamps","forecast_origins","X_normalized")]
    block = next(b for b in manifest["development_blocks"] if b["name"]==PARTITION)
    naive = Path("runs")/plan["naive_run"]/f"{client}_issued.npz"
    with np.load(naive) as saved:
        check_times(t,o,block,saved)
    expert = CalibratedMLP(model,scaler,1.)
    mu,sd = expert.predict_distribution(x)
    np.savez_compressed(out/f"{client}_issued.npz",forecast_origins=o,target_timestamps=t,
                        mean_z=mu,sd_z=sd,mean_kw=scaler.inverse_mean(mu),sd_kw=scaler.inverse_sd(sd))
    return paths,scaler,block,meta


def run() -> Path:
    from aegisloop.mlp_calibration_figures import plot
    plan = read(PROTOCOL)
    out = create_run_dir(Path("runs"),"mlp-calibration")
    save(out/"protocol.json",plan)
    verify_comparator_files(plan)
    selected = selection(plan)
    issued = {r["client"]:issue(out,plan,r) for r in selected}
    results,conditional,fits = [],[],[]
    for row in selected:
        client = row["client"]
        paths,scaler,block,meta = issued[client]
        with np.load(out/f"{client}_issued.npz") as f:
            t,o,mu,sd,m,s = [f[k] for k in ("target_timestamps","forecast_origins","mean_z","sd_z","mean_kw","sd_kw")]
        y,raw,x,hist = [rows(paths,k) for k in ("y_normalized","y_raw","X_normalized","X_raw")]
        np.testing.assert_array_equal(scaler.normalize(raw).astype(y.dtype),y)
        fit = fit_multiplier(y,mu,sd,plan["lower_bounds"][client])
        physical = fit_multiplier(raw,m,s,fit["lower"])
        np.testing.assert_allclose(physical["unconstrained"],fit["unconstrained"],rtol=2e-6,atol=1e-12)
        c = fit["selected"]
        measured = fit_multiplier(y,mu,c*sd,fit["lower"])["original_rms"]
        np.testing.assert_allclose(measured,fit["calibrated_rms"],rtol=1e-13)
        if not fit["bound_active"]:
            np.testing.assert_allclose(measured,1.,rtol=1e-13)
        fits.append(dict(client=client,**fit,physical_rms=physical["unconstrained"],checkpoint_sha256=row["sha256"]))
        record = dict(version=1,client=client,partition=PARTITION,checkpoint=row["checkpoint"],
                      checkpoint_sha256=row["sha256"],settings=meta["settings"],selected_epoch=meta["best_epoch"],
                      scaler=asdict(scaler),fit=fit,inputs=meta["inputs"],first_target=str(t[0]),last_target=str(t[-1]),
                      issued_sha256=digest(out/f"{client}_issued.npz"),protocol_sha256=digest(out/"protocol.json"),
                      versions=dict(torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version()),
                      original_scale="softplus(rho) + normalized training floor",calibrated_scale="selected * original_scale")
        path = out/f"{client}_calibrated.json"
        save(path,record)
        expert = CalibratedMLP.load(path)
        for _ in range(2):
            a,b = expert.predict_distribution(x)
            np.testing.assert_array_equal(a,mu)
            np.testing.assert_array_equal(b,c*sd)
        a,b = expert.predict_kw(x)
        np.testing.assert_array_equal(a,m)
        np.testing.assert_allclose(b,c*s,rtol=1e-14)
        groups = {}
        if client=="MT_131":
            masks = group_masks(raw,hist)
            groups = {k:masks[k] for k in ("zero","positive","leaving_zero","last_six_zero")}
        if client=="MT_161":
            start,end = (np.datetime64(block[k],"s") for k in ("start","end_exclusive"))
            groups = {f"quarter_{i+1}":(t>=start+(end-start)*i/4)&(t<start+(end-start)*(i+1)/4) for i in range(4)}
        variants = {"original":1.,"unconstrained":fit["unconstrained"],"selected":c}
        key = dict(client=client,evaluation="in_sample_calibration")
        for name,factor in variants.items():
            if factor==0:
                continue
            results.append(dict(**key,model=name,**diagnostics(y,raw,mu,factor*sd,scaler)))
            for group,mask in groups.items():
                if mask.any():
                    conditional.append(dict(**key,model=name,group=group,
                        **diagnostics(y[mask],raw[mask],mu[mask],factor*sd[mask],scaler)))
        ridge_dir = Path("runs")/plan["ridge_run"]
        ridge_record = read(ridge_dir/f"{client}_gaussian.json")
        if (ridge_record["manifest"],ridge_record["archive"],ridge_record["scaler"])!=(
                meta["inputs"]["manifest"],meta["inputs"]["archive"],asdict(scaler)):
            raise ValueError("Ridge target source mismatch")
        ridge = GaussianRidge.load(ridge_dir/f"{client}_gaussian.json")
        rz,rs = ridge.predict_distribution(x)
        with np.load(ridge_dir/f"{client}_issued.npz") as old:
            check_times(t,o,block,old)
            np.testing.assert_allclose(old["mean_kw"],scaler.inverse_mean(rz),rtol=1e-13,atol=1e-10)
        results.append(dict(**key,model="ridge",**diagnostics(y,raw,rz,rs,scaler)))
        naive_dir = Path("runs")/plan["naive_run"]
        for name,ref in ridge_record["baseline_sources"].items():
            if fingerprint(naive_dir/ref["path"],PAYLOAD_LIMIT)!=ref:
                raise ValueError("Naive baseline source mismatch")
        with np.load(naive_dir/f"{client}_issued.npz") as old:
            check_times(t,o,block,old)
            for name in baselines.MODELS:
                baseline = GaussianBaseline.load(naive_dir/f"{client}_{name}.json")
                mean,scale = baseline.predict(hist)
                np.testing.assert_array_equal(mean,old[name])
                results.append(dict(**key,model=name,**diagnostics(y,raw,scaler.normalize(mean),scale/scaler.sd,scaler)))
        plot(out,client,t,raw,m,s,c,[r for r in results if r["client"]==client],
             [r for r in conditional if r["client"]==client])
    write_table(out/"fits.csv",fits)
    write_table(out/"diagnostics.csv",results)
    write_table(out/"conditional.csv",conditional)
    macro = []
    for name in ("selected","persistence","seasonal_naive","ridge"):
        group = [r for r in results if r["model"]==name]
        macro.append(dict(model=name,evaluation="in_sample_calibration",**{k:np.mean([r[k] for r in group])
            for k in ("crps_z","nll_z","normalized_MAE","normalized_RMSE","coverage90","width90_z","p_negative")}))
    write_table(out/"macro.csv",macro)
    for r in selected:
        if digest(Path(r["checkpoint"]))!=r["sha256"]:
            raise ValueError("Checkpoint changed")
    return out


if __name__=="__main__":
    print(run())
