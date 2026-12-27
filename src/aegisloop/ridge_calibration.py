"""Freeze constant-scale Gaussian forecasts around the accepted client Ridge means."""

import json
import platform
import shutil
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy
import sklearn

from aegisloop import baselines
from aegisloop.calibration import PARTITION, GaussianBaseline, fit_scale
from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.gaussian import central_interval, gaussian_scores, interval_scores, negative_probability
from aegisloop.model_ready import ClientScaler
from aegisloop.ridge import RidgeExpert
from aegisloop.run_logging import create_run_dir, run_logger
from aegisloop.windows import STEP, write_table

# SHA-256 of the complete original point artifacts, including exact float64 weights and intercept.
ACCEPTED = {
    "MT_313": (100., "d73b51d02406dadde4980bc44751220febb29934e8494666849c32cc7c652d69"),
    "MT_306": (10., "47b40a4b7eb9f4e3756254cb8ca1733146d1f915352c58f8fbfd85a50f9826f0"),
    "MT_161": (.001, "6d5fdd6d821a76a52225899b43bef3e60b28f9517892e8780d1b0aa3a06ad59f"),
    "MT_131": (1000., "076447e74cc741bfd37692855ac019d4b646b848852adaef4a769369ea68cccd"),
}
LEVELS = (.5, .8, .9)


def verified_point(path: Path, client: str, scaler: dict, manifest: dict, archive: dict) -> RidgeExpert:
    alpha, digest = ACCEPTED[client]
    if fingerprint(path, PAYLOAD_LIMIT)["sha256"] != digest:
        raise ValueError(f"{client} point model fingerprint mismatch")
    point = RidgeExpert.load(path)
    meta = json.loads(path.read_text())["metadata"]
    expected = dict(client_id=client, scaler=scaler, partition="expert_fit", count=12005,
                    manifest=manifest, archive=archive)
    if point.alpha != alpha or any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"{client} point model provenance mismatch")
    return point


@dataclass(frozen=True)
class GaussianRidge:
    point: RidgeExpert
    scaler: ClientScaler
    sigma_kw: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.sigma_kw) or self.sigma_kw <= 0 or not 0 < self.scaler.sd < np.inf:
            raise ValueError("expected positive finite scales")

    def predict_distribution(self, X_normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = self.point.predict_normalized(X_normalized)
        sd = np.full_like(mean, self.sigma_kw / self.scaler.sd)
        if not np.isfinite(mean).all() or not np.isfinite(sd).all() or not (sd > 0).all():
            raise ValueError("invalid normalized distribution")
        return mean, sd

    def predict_kw(self, X_normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, sd = self.predict_distribution(X_normalized)
        mu, sigma = self.scaler.inverse_mean(mean), self.scaler.inverse_sd(sd)
        if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or not (sigma > 0).all():
            raise ValueError("invalid physical distribution")
        return mu, sigma

    @classmethod
    def load(cls, path: Path) -> "GaussianRidge":
        r = json.loads(path.read_text())
        if r["version"] != 1 or r["partition"] != PARTITION or r["count"] != 2557:
            raise ValueError("invalid calibration metadata")
        client = r["client_id"]
        model_path = path.parent / f"{client}_selected.json"
        if fingerprint(model_path, PAYLOAD_LIMIT) != r["point"]:
            raise ValueError("point fingerprint mismatch")
        point = verified_point(model_path, client, r["scaler"], r["manifest"], r["archive"])
        expert = cls(point, ClientScaler(**r["scaler"]), r["sigma_kw"])
        if r["sigma_normalized"] != expert.sigma_kw / expert.scaler.sd:
            raise ValueError("inconsistent calibrated scale units")
        return expert


def check_times(t, origins, block, naive):
    if (len(t) != 2557 or np.any(t-origins != STEP) or np.any(np.diff(t) <= np.timedelta64(0,"s"))
            or t[0] < np.datetime64(block["start"]) or t[-1] >= np.datetime64(block["end_exclusive"])
            or not np.array_equal(t, naive["target_timestamps"])
            or not np.array_equal(origins, naive["forecast_origins"])):
        raise ValueError("mismatched calibration timestamps")


def scores(y, mu, sd, train_sd):
    nll, crps = gaussian_scores(y, mu, sd)
    row = dict(count=len(y), crps_kw=crps.mean(), normalized_crps=crps.mean()/train_sd,
               nll=nll.mean(), p_negative=negative_probability(mu, sd).mean(), negative_means=(mu<0).mean())
    for level in LEVELS:
        lo, hi = central_interval(mu, sd, level)
        tag = int(100*level)
        coverage, width = interval_scores(y, lo, hi)
        row.update({f"coverage{tag}":coverage, f"width{tag}_kw":width,
                    f"below{tag}":(y<lo).mean(), f"above{tag}":(y>hi).mean()})
    return row


def run_calibration(config: Config, source: Path, ridge_dir: Path, baseline_dir: Path) -> Path:
    manifest_ref = fingerprint(source/"manifest.json", PAYLOAD_LIMIT)
    if manifest_ref["sha256"] != baselines.MANIFEST_SHA:
        raise ValueError("expected the accepted Phase 2B.2 manifest")
    if (config.forecast.lookback_hours, config.forecast.horizon_hours) != (48, 1):
        raise ValueError("expected one-hour horizon and 48-hour histories")
    manifest = json.loads((source/"manifest.json").read_text())
    block = next(b for b in manifest["development_blocks"] if b["name"] == PARTITION)
    out = create_run_dir(Path(config.experiment.output_dir), "ridge-calibration")
    results, fits = [], []
    with run_logger(out) as logger:
        for client in baselines.CLIENTS:
            info = manifest["clients"][client]
            scaler = ClientScaler(**info["scaler"])
            archive = source/info["artifact"]["path"]
            archive_ref = fingerprint(archive, PAYLOAD_LIMIT)
            if archive_ref != info["artifact"]:
                raise ValueError("archive fingerprint mismatch")
            model_path = ridge_dir/f"{client}_selected.json"
            point = verified_point(model_path, client, info["scaler"], manifest_ref, archive_ref)
            start, stop = info["slices"][PARTITION]
            if stop-start != 2557:
                raise ValueError("unexpected calibration sample count")
            base_issued = baseline_dir/f"{client}_issued.npz"
            with zipfile.ZipFile(archive) as data, np.load(base_issued) as naive:
                t, origins, x = [baselines._prefix(data, key, stop, start=start) for key in
                                 ("target_timestamps","forecast_origins","X_normalized")]
                check_times(t, origins, block, naive)
                mu = point.predict_kw(x, scaler)
                issued = out/f"{client}_issued.npz"
                np.savez_compressed(issued, target_timestamps=t, forecast_origins=origins, mean_kw=mu)
                with np.load(issued) as saved:
                    mu = saved["mean_kw"]
                actual = baselines._prefix(data,"y_raw",stop,start=start)
                forecasts = {}
                baseline_refs = {"issued":fingerprint(base_issued, PAYLOAD_LIMIT)}
                for name in baselines.MODELS:
                    path = baseline_dir/f"{client}_{name}.json"
                    r = json.loads(path.read_text())
                    if (r["client_id"], r["baseline_id"], r["archive"], r["manifest"]) != (
                            client, name, archive_ref, manifest_ref):
                        raise ValueError("baseline provenance mismatch")
                    baseline = GaussianBaseline.load(path)
                    forecasts[name] = naive[name], np.full_like(mu, baseline.scale_kw)
                    baseline_refs[name] = fingerprint(path, PAYLOAD_LIMIT)
            fit = fit_scale(actual, mu, scaler.sd, .001)
            fits.append(dict(client=client, **fit))
            record = dict(version=1, client_id=client, partition=PARTITION, count=len(t),
                          first_target=str(t[0]), last_target=str(t[-1]), point=fingerprint(model_path,PAYLOAD_LIMIT),
                          manifest=manifest_ref, archive=archive_ref, scaler=info["scaler"],
                          sigma_kw=fit["scale_kw"], sigma_normalized=fit["scale_kw"]/scaler.sd,
                          floor_fraction=.001, floor_kw=fit["floor_kw"], baseline_sources=baseline_refs,
                          config=asdict(config), versions=dict(python=platform.python_version(),
                          numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__))
            shutil.copyfile(model_path, out/model_path.name)
            path = out/f"{client}_gaussian.json"
            path.write_text(json.dumps(record,indent=2,allow_nan=False))
            restored = GaussianRidge.load(path)
            means, sd = restored.predict_kw(x)
            if not np.array_equal(mu, means) or not np.allclose(sd,fit["scale_kw"],rtol=1e-15,atol=0):
                raise ValueError("frozen distribution differs from calibrated forecasts")
            forecasts["ridge"] = mu, sd
            groups = {"all":np.ones(len(t),dtype=bool)}
            if client == "MT_131":
                groups.update(zero=actual==0, positive=actual>0)
            for group, mask in groups.items():
                for name,(m,s) in forecasts.items():
                    results.append(dict(client=client, model=name, group=group, evaluation="in_sample_calibration",
                                        **scores(actual[mask], m[mask], s[mask], scaler.sd)))
            from aegisloop.ridge_calibration_figures import plot_client
            plot_client(out, client, t, actual, mu, sd, [r for r in results if r["client"]==client and r["group"]=="all"])
        write_table(out/"in_sample_scores.csv", results)
        write_table(out/"scale_fits.csv", fits)
        logger.info("ridge_calibration_verified", extra={"details":{"directory":str(out)}})
    return out
