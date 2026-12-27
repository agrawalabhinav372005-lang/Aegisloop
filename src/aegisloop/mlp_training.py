"""Train one client using only fitting windows and select by validation CRPS."""

import csv
import json
import platform
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from aegisloop import baselines
from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.gaussian import gaussian_scores
from aegisloop.mlp import GaussianMLP, Settings, gaussian_nll
from aegisloop.model_ready import ClientScaler
from aegisloop.reproducibility import seed_everything
from aegisloop.ridge_training import PARTS, check_chronology
from aegisloop.run_logging import create_run_dir, run_logger
from aegisloop.windows import write_table


def load_model(client_dir: Path):
    meta = json.loads((client_dir/"model.json").read_text())
    path = client_dir/"best.pt"
    if fingerprint(path,PAYLOAD_LIMIT) != meta["state"]:
        raise ValueError("MLP state fingerprint mismatch")
    model = GaussianMLP(Settings(**meta["settings"]))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval(), ClientScaler(**meta["scaler"])


def summarize(y, raw, mu, sd, scaler, floor):
    nll, crps = gaussian_scores(y, mu, sd)
    row = baselines._scores(raw, scaler.inverse_mean(mu), scaler.sd)
    q = np.quantile(sd,[.05,.25,.5,.75,.95])
    return dict(**row, nll_z=nll.mean(), crps_z=crps.mean(), sd_min=sd.min(),sd_max=sd.max(),
                sd_mean=sd.mean(), **dict(zip(("sd_p05","sd_p25","sd_p50","sd_p75","sd_p95"),q)),
                near_floor=(sd<=2*floor).mean())


def fit_client(out, settings, data, scaler, provenance):
    """Keep best state on every strict improvement; patience has a separate anchor."""
    begin = time.perf_counter()
    seed_everything(settings.seed)
    torch.set_num_threads(settings.threads)
    model = GaussianMLP(settings)
    opt = getattr(torch.optim,settings.optimizer)(model.parameters(), lr=settings.learning_rate,
                                                weight_decay=settings.weight_decay)
    x, y, _ = data["expert_fit"]
    xt, yt = torch.tensor(x,dtype=torch.float32), torch.tensor(y,dtype=torch.float32)
    rng = torch.Generator().manual_seed(settings.seed)
    meta = dict(settings=asdict(settings),scaler=asdict(scaler), inputs=provenance,
                parameters=sum(p.numel() for p in model.parameters()), interop_threads=torch.get_num_interop_threads(),
                python=platform.python_version(),torch=torch.__version__,numpy=np.__version__)
    (out/"initial.json").write_text(json.dumps(meta,indent=2))
    best, anchor = np.inf, np.inf
    stale = 0
    rows = []
    for epoch in range(1,settings.max_epochs+1):
        model.train()
        grads, weighted_loss = [], 0.
        for batch, ids in enumerate(torch.randperm(len(yt),generator=rng).split(settings.batch_size),1):
            try:
                opt.zero_grad(set_to_none=True)
                loss = gaussian_nll(yt[ids], *model(xt[ids]))
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),settings.gradient_clip_norm,
                                                      error_if_nonfinite=True)
                grads.append(float(norm))
                opt.step()
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise ValueError("nonfinite updated parameter")
                weighted_loss += loss.item()*len(ids)
            except (ValueError, RuntimeError) as error:
                raise ValueError(f"{scaler.client_id} epoch {epoch} batch {batch}: {error}") from error
        model.eval()
        for part in PARTS:
            inputs, targets, actual = data[part]
            mu, sd = model.predict_distribution(inputs)
            if part == PARTS[1]:
                # Save epoch forecasts before computing selection metrics.
                np.savez(out/"current_validation.npz",mean_z=mu,sd_z=sd)
            stats = summarize(targets,actual,mu,sd,scaler,settings.sigma_floor_normalized)
            rows.append(dict(epoch=epoch,partition=part,**stats,batch_nll=weighted_loss/len(y),
                             grad_min=min(grads),grad_mean=np.mean(grads),grad_max=max(grads),
                             clipped_fraction=np.mean(np.array(grads)>settings.gradient_clip_norm),
                             seconds=time.perf_counter()-begin))
        score = rows[-1]["crps_z"]
        if score < best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(),out/"best.pt")
            (out/"selected_validation.npz").write_bytes((out/"current_validation.npz").read_bytes())
        if score < anchor-settings.min_delta:
            anchor, stale = score, 0
        else:
            stale += 1
        write_table(out/"epochs.csv",rows)
        if stale >= settings.patience:
            break
    meta.update(best_epoch=best_epoch, stopping_epoch=epoch, stopped_by_patience=stale>=settings.patience,
                elapsed_seconds=time.perf_counter()-begin,best_crps=best,state=fingerprint(out/"best.pt",PAYLOAD_LIMIT))
    (out/"model.json").write_text(json.dumps(meta,indent=2))
    restored,_ = load_model(out)
    with np.load(out/"selected_validation.npz") as saved:
        for key,v in zip(("mean_z","sd_z"),restored.predict_distribution(data[PARTS[1]][0])):
            if not np.array_equal(v,saved[key]):
                raise ValueError("reloaded best checkpoint differs from selected forecasts")
    return restored,rows,meta


def load_data(source, manifest, client):
    info = manifest["clients"][client]
    archive = source/info["artifact"]["path"]
    if fingerprint(archive,PAYLOAD_LIMIT)!=info["artifact"]:
        raise ValueError("model-ready archive mismatch")
    if info["slices"][PARTS[0]] != [0,12005] or info["slices"][PARTS[1]] != [12005,14635]:
        raise ValueError("unexpected fit/validation boundary")
    with zipfile.ZipFile(archive) as f:
        t,origins = [baselines._prefix(f,key,14635) for key in ("target_timestamps","forecast_origins")]
        check_chronology(t,origins,12005,manifest["development_blocks"])
        data = {}
        for part in PARTS:
            start,stop = info["slices"][part]
            data[part] = tuple(baselines._prefix(f,key,stop,start=start) for key in
                               ("X_normalized","y_normalized","y_raw"))
        previous = baselines._prefix(f,"X_raw",14635,start=12005)
    return data,t[12005:],origins[12005:],previous


def run_training(config: Config, settings_path: Path, source: Path, ridge_dir: Path):
    from aegisloop.mlp_diagnostics import diagnose
    settings = Settings(**yaml.safe_load(settings_path.read_text()))
    manifest_ref = fingerprint(source/"manifest.json",PAYLOAD_LIMIT)
    if manifest_ref["sha256"] != baselines.MANIFEST_SHA or (config.forecast.lookback_hours,config.forecast.horizon_hours)!=(48,1):
        raise ValueError("expected accepted 48-hour model-ready data")
    manifest = json.loads((source/"manifest.json").read_text())
    ridge_meta = json.loads((ridge_dir/"metadata.json").read_text())
    naive_dir = Path(ridge_meta["baseline_dir"])
    with (naive_dir/"predictions.csv").open() as f:
        naive = [r for r in csv.DictReader(f) if r["partition"]==PARTS[1]]
    out = create_run_dir(Path(config.experiment.output_dir),"mlp-training")
    with run_logger(out) as log:
        for client in baselines.CLIENTS:
            directory = out/client
            directory.mkdir()
            try:
                data,t,origins,previous = load_data(source,manifest,client)
                info = manifest["clients"][client]
                scaler = ClientScaler(**info["scaler"])
                provenance = dict(manifest=manifest_ref,archive=info["artifact"],source=str(source))
                model,rows,meta = fit_client(directory,settings,data,scaler,provenance)
                diagnose(directory,model,rows,meta,scaler,data[PARTS[1]],previous,t,origins,manifest,
                         ridge_dir,ridge_meta,naive)
            except Exception as exc:
                log.exception("mlp_failed",extra={"details":{"client":client,"error":str(exc)}})
                raise
            log.info("mlp_selected",extra={"details":{"client":client,"epoch":meta["best_epoch"],
                                                      "directory":str(directory)}})
    return out
