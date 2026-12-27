"""Phase 3.4 matched forecasts and chronological constant-weight experiment."""

import csv
import platform
import zipfile
from pathlib import Path

import numpy as np
import scipy
import torch

from aegisloop import baselines
from aegisloop.mixture import GaussianPair
from aegisloop.model_ready import FEATURES, ClientScaler, _load_slice, gate_features
from aegisloop.mlp_calibration import CalibratedMLP, verify_comparator_files
from aegisloop.mlp_screen import digest, read, save
from aegisloop.ridge_calibration import GaussianRidge
from aegisloop.run_logging import create_run_dir
from aegisloop.windows import STEP, write_table

MLP = Path("runs/mlp-calibration-20261218T124657Z-1cca60d338e54bd99b4b4d2388dae6f2")
RIDGE = Path("runs/ridge-calibration-20261217T183509Z-9598f72050114d5eb354c55ea72e5e5f")
SOURCE = Path("runs/data-model-ready-20261216T195050Z-ea8b5854fd594026acac83284ae09ce6/results")
PINS = dict(MT_313="98fa09a84aab2b0dbdf8883f2cf73e0638267169207baff3a4c5e7fb6ce31a89",
            MT_306="d19ca2ade6ab8153263508ee53c1206be7e4537346644db9ca0a50ce217ab800",
            MT_161="0f2cd345843476915f5b4819d88d67613cde687630a8b8763a36a9c7936e27a9",
            MT_131="91a8b21ee83db2b2253c99bd83747f86bcf1ebbf9ea686f4f78740da6a2389dd")
PARTS = ("expert_calibration","development_fit","development_validation")
ORACLE = "ex_post_minimum_individual_crps"
ACCEPTED_RUN = Path("runs/expert-complementarity-20261218T132119Z-9c2c2d1a87fc4738b2df61c447367965")
REPEAT_RUN = Path("runs/expert-complementarity-20261218T132146Z-646eedbd6d604e0fb07a388452c0e433")
INVENTORY_SHA = "879edb9e8efc2350d2924e7034ff75de6527ac939226349f35ea38e0a8c49a1c"
SPLITS = dict(zip(PARTS, ([14635, 17192], [17192, 19573], [19573, 20625])))
ORDER = ["ridge", "mlp"]


def _inventory() -> dict[str, str]:
    """Anchor the two original static runs to the accepted repeat comparison."""
    path = ACCEPTED_RUN / "reproducibility.csv"
    if digest(path) != INVENTORY_SHA:
        raise ValueError("Unexpected repeat inventory")
    with path.open() as stream:
        return {row["file"]: row["sha256"].lower() for row in csv.DictReader(stream)}


def _check_protocol(protocol: dict, manifest: dict) -> None:
    """Check the calendar and row contracts independently of caller-supplied bounds."""
    block = next(b for b in manifest["development_blocks"] if b["name"] == "gate_development")
    start = np.datetime64(block["start"], "s")
    end = np.datetime64(block["end_exclusive"], "s")
    cutoff = start + (int((end - start) / STEP) * 7 // 10) * STEP
    if (manifest["lookback_hours"] != 48 or manifest["horizon_hours"] != 1
            or (str(start), str(cutoff), str(end)) !=
            ("2012-12-31T13:00:00", "2013-04-12T19:00:00", "2013-05-26T15:00:00")
            or manifest["gate_feature_order"] != list(FEATURES)
            or protocol.get("feature_order") != list(FEATURES)
            or type(protocol.get("version")) is not int or protocol["version"] != 1
            or (protocol.get("gate_start"), protocol.get("fit_end_exclusive"), protocol.get("gate_end_exclusive"))
            != (str(start), str(cutoff), str(end))
            or set(manifest["clients"]) != set(PINS) or set(protocol.get("rows", {})) != set(PINS)):
        raise ValueError("Unexpected development protocol")
    for client, info in manifest["clients"].items():
        if (info["slices"]["gate_development"] != [17192, 20625]
                or info["slices"][PARTS[0]] != SPLITS[PARTS[0]]
                or info["artifact"]["path"] != f"{client}.npz" or info["scaler"]["client_id"] != client
                or protocol["rows"][client] != SPLITS
                or any(type(i) is not int for pair in protocol["rows"][client].values() for i in pair)):
            raise ValueError("Unexpected client or split boundaries")


def verified_development_source(client: str) -> tuple[dict, dict]:
    """Verify source identities before any restricted numerical reads."""
    if client not in PINS:
        raise ValueError("Unknown client")
    inventory = _inventory()
    for name in ("protocol.json", "provenance.json", f"{client}_development_fit.npz"):
        if digest(ACCEPTED_RUN / name) != inventory[name]:
            raise ValueError("Unexpected fitting source fingerprint")
    if digest(SOURCE / "manifest.json") != baselines.MANIFEST_SHA:
        raise ValueError("Unexpected dataset manifest")
    manifest = read(SOURCE / "manifest.json")
    protocol = read(ACCEPTED_RUN / "protocol.json")
    _check_protocol(protocol, manifest)
    info = manifest["clients"][client]
    provenance = read(ACCEPTED_RUN / "provenance.json")
    archive = SOURCE / info["artifact"]["path"]
    if provenance.get(str(archive)) != info["artifact"]["sha256"]:
        raise ValueError("Fitting archive provenance mismatch")
    for path in (MLP / f"{client}_calibrated.json", RIDGE / f"{client}_gaussian.json",
                 RIDGE / f"{client}_selected.json"):
        if digest(path) != provenance.get(str(path)):
            raise ValueError("Expert provenance mismatch")
    checkpoint = Path(read(MLP / f"{client}_calibrated.json")["checkpoint"])
    if digest(checkpoint) != provenance.get(str(checkpoint)):
        raise ValueError("Checkpoint provenance mismatch")
    return manifest, protocol


def load_development_fit(client: str) -> dict[str, np.ndarray]:
    """Return only verified gate fitting rows. Static freezes grant no gate validation access."""
    manifest, protocol = verified_development_source(client)
    info = manifest["clients"][client]
    arrays = _load_slice(SOURCE, manifest, client, "gate_development", SPLITS[PARTS[1]])
    times = arrays["target_timestamps"]
    if (times[0] != np.datetime64(protocol["gate_start"])
            or times[-1] + STEP != np.datetime64(protocol["fit_end_exclusive"])):
        raise ValueError("Fitting timestamps cross the cutoff")
    scaler = ClientScaler(**info["scaler"])
    x = scaler.normalize(arrays["X_raw"])
    if (not np.array_equal(x.astype("float32"), arrays["X_normalized"])
            or not np.array_equal(scaler.normalize(arrays["y_raw"]).astype("float32"), arrays["y_normalized"])
            or not np.array_equal(gate_features(x).astype("float32"), arrays["gate_features"])):
        raise ValueError("Inconsistent normalized inputs, targets or features")
    with np.load(ACCEPTED_RUN / f"{client}_development_fit.npz", allow_pickle=False) as issued:
        if (issued["client"].item() != client or issued["partition"].item() != PARTS[1]
                or any(not np.array_equal(arrays[k], issued[k]) for k in
                       ("forecast_origins", "target_timestamps", "gate_features"))):
            raise ValueError("Fitting forecast alignment mismatch")
    return arrays


def bounded(archive: Path, key: str, start: int, stop: int):
    """Phase 3 issuance inputs and pre-validation targets only."""
    if type(start) is not int or type(stop) is not int:
        raise ValueError("Expected integer row boundaries")
    if not 14635 <= start < stop <= 20625:
        raise ValueError("Outside calibration and gate development")
    if key not in ("target_timestamps", "forecast_origins", "X_normalized", "X_raw", "gate_features",
                   "y_raw", "y_normalized"):
        raise ValueError("Unexpected member")
    if key.startswith("y_") and stop > 19573:
        raise ValueError("Validation targets require a verified static freeze")
    with zipfile.ZipFile(archive) as stream:
        return baselines._prefix(stream,key,stop,start=start)


def align(t,origins,reference):
    if (not np.array_equal(t,reference) or t.shape!=origins.shape or np.any(t-origins!=STEP)
            or np.any(np.diff(t)<STEP)):
        raise ValueError("Forecast rows or origins disagree")


def fit_weight(part,y,m,s):
    if part!=PARTS[1]:
        raise ValueError("Weights require development-fitting targets")
    return _constant_grid(y, m, s)


def _constant_grid(y, m, s):
    """Evaluate the common 101-point grid after the caller enforces its split."""
    objectives = [GaussianPair(m,s,[i/100,1-i/100]).scores(y)[1].mean() for i in range(101)]
    eligible = [i for i,v in enumerate(objectives) if v<=min(objectives)+1e-12]
    return min(eligible,key=lambda i:(abs(i-50),i))/100,objectives


def _static_files() -> list[str]:
    return ["protocol.json", "provenance.json", "frozen.json", "constant_weights.csv",
            "constant_weight_objectives.csv", *(f"{c}_{p}.npz" for c in PINS for p in PARTS)]


def _binding(out: Path) -> dict:
    """Bind a newly fitted static mixture to its own issuance and source records."""
    return dict(version=1, kind="static_mixture", run_id=out.name, model_order=ORDER,
                phase="3.4", manifest_sha256=baselines.MANIFEST_SHA, mlp_run=MLP.name, ridge_run=RIDGE.name,
                files={name: digest(out / name) for name in _static_files()})


def _validate_weights(out: Path, frozen: dict) -> None:
    with (out / "constant_weights.csv").open() as stream:
        weights = list(csv.DictReader(stream))
    with (out / "constant_weight_objectives.csv").open() as stream:
        curves = list(csv.DictReader(stream))
    if ([r["client"] for r in weights] != list(PINS) or len(curves) != 101 * len(PINS)
            or not isinstance(frozen, dict) or set(frozen) != set(PINS)):
        raise ValueError("Unexpected static mixture clients")
    for row in weights:
        client = row["client"]
        record = frozen[client]
        if not isinstance(record, dict) or set(record) != {"ridge_weight", "medians"}:
            raise ValueError("Invalid static mixture fields")
        w, medians = record["ridge_weight"], record["medians"]
        if (type(w) not in (float, int) or not 0 <= w <= 1 or not isinstance(medians, list)
                or len(medians) != 3 or any(type(v) not in (int, float) or not np.isfinite(v) for v in medians)
                or float(row["ridge_weight"]) != w or float(row["mlp_weight"]) != 1 - w
                or int(row["count"]) != 2381):
            raise ValueError("Invalid static weights or thresholds")
        grid = [r for r in curves if r["client"] == client]
        scores = [float(r["crps_z"]) for r in grid]
        if (len(grid) != 101 or not np.isfinite(scores).all()
                or any(float(r["ridge_weight"]) != i / 100 or int(r["count"]) != 2381
                       for i, r in enumerate(grid))):
            raise ValueError("Invalid static objective grid")
        candidates = [i for i, v in enumerate(scores) if v <= min(scores) + 1e-12]
        if w != min(candidates, key=lambda i: (abs(i - 50), i)) / 100:
            raise ValueError("Weight disagrees with fitting objectives")
        with np.load(out / f"{client}_development_fit.npz", allow_pickle=False) as issued:
            if not np.array_equal(medians, np.median(issued["gate_features"][:, [1, 4, 2]], axis=0)):
                raise ValueError("Thresholds disagree with fitting histories")


def verify_static_freeze(out: Path, protocol: dict) -> dict:
    """Validate Phase 3 static evidence before any development-validation target read."""
    try:
        if out.resolve() in (ACCEPTED_RUN.resolve(), REPEAT_RUN.resolve()):
            inventory = _inventory()
            if any(digest(out / name) != inventory[name] for name in _static_files()):
                raise ValueError("Accepted artifact fingerprint mismatch")
            meta = read(out / "metadata.json")
            if (meta["phase"], meta["model_order"], meta["manifest_sha256"], meta["ridge_run"], meta["mlp_run"]) != (
                    "3.4", ORDER, baselines.MANIFEST_SHA, RIDGE.name, MLP.name):
                raise ValueError("Unexpected accepted run identity")
        else:
            binding = read(out / "static_binding.json")
            if not isinstance(binding, dict) or type(binding.get("version")) is not int or binding != _binding(out):
                raise ValueError("Static run binding mismatch")
        if read(out / "protocol.json") != protocol:
            raise ValueError("Protocol mismatch")
        manifest = _manifest()
        _check_protocol(protocol, manifest)
        if read(out / "provenance.json") != _source_hashes(manifest):
            raise ValueError("Source provenance mismatch")
        frozen = read(out / "frozen.json")
        _validate_weights(out, frozen)
        for client in PINS:
            for part, (start, stop) in SPLITS.items():
                with np.load(out / f"{client}_{part}.npz", allow_pickle=False) as issued:
                    if (issued["client"].item() != client or issued["partition"].item() != part
                            or issued["means_z"].shape != (stop - start, 2)):
                        raise ValueError("Invalid issued identity or shape")
                    t = bounded(SOURCE / f"{client}.npz", "target_timestamps", start, stop)
                    align(t, issued["forecast_origins"], issued["target_timestamps"])
                    GaussianPair(issued["means_z"], issued["scales_z"], [.5, .5])
                    scaler = ClientScaler(**manifest["clients"][client]["scaler"])
                    if (issued["gate_features"].shape != (stop - start, len(FEATURES))
                            or issued["means_kw"].shape != (stop - start, 2)
                            or issued["scales_kw"].shape != (stop - start, 2)
                            or not np.isfinite(issued["gate_features"]).all()
                            or not np.allclose(issued["means_kw"], scaler.inverse_mean(issued["means_z"]),
                                               rtol=1e-13, atol=1e-10)
                            or not np.array_equal(issued["scales_kw"], scaler.inverse_sd(issued["scales_z"]))):
                        raise ValueError("Inconsistent issued units or causal features")
        return frozen
    except (OSError, KeyError, TypeError, ValueError, OverflowError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Invalid static freeze: {exc}") from exc


def targets(out,protocol,client,part):
    """Only issued rows may be scored. All clients' weights precede validation reads."""
    if client not in PINS or part not in PARTS or not all((out/f"{c}_{p}.npz").is_file() for c in PINS for p in PARTS):
        raise ValueError("Matched forecasts must be saved first")
    if part == PARTS[2]:
        verify_static_freeze(out, protocol)
        with zipfile.ZipFile(SOURCE / f"{client}.npz") as stream:
            return baselines._prefix(stream, "y_raw", 20625, start=19573)
    elif protocol["rows"][client][part] != SPLITS[part]:
        raise ValueError("Unexpected target bounds")
    start,stop = SPLITS[part]
    return bounded(SOURCE/f"{client}.npz","y_raw",start,stop)


def _manifest() -> dict:
    manifest = read(SOURCE/"manifest.json")
    if digest(SOURCE/"manifest.json")!=baselines.MANIFEST_SHA:
        raise ValueError("Unexpected dataset manifest")
    verify_comparator_files({"ridge_run":RIDGE.name})
    return manifest


def prepare(out):
    manifest = _manifest()
    hashes = _source_hashes(manifest)
    block = next(b for b in manifest["development_blocks"] if b["name"]=="gate_development")
    start,end = [np.datetime64(block[k],"s") for k in ("start","end_exclusive")]
    cutoff = start+int((end-start)/STEP)*7//10*STEP
    protocol = dict(version=1,gate_start=str(start),fit_end_exclusive=str(cutoff),gate_end_exclusive=str(end),
        calibration_start="2012-09-12T23:00:00",calibration_end_exclusive=str(start),
        split="floor(70% of nominal gate hours); common calendar cutoff, half-open intervals",
        weight_rule="Minimize mean normalized CRPS on development_fit over integer percentages 0..100. "
                    "Absolute tolerance 1e-12; ties prefer proximity to 50 then lower Ridge percentage.",
        regimes="Per-client fitting medians of history SD, lag-24 Pearson and slope; high strictly above median. "
                "Six consecutive prior zeros and retrospective restart (last input zero, target positive).",
        rolling="Trailing 168 calendar hours (t-168h,t], reset at partition start; report eligible count.",
        delta="Ridge minus MLP; exact equality is a tie. Oracle ties recorded separately.",
        metrics="Score physical targets with frozen transforms. Macro: arithmetic mean of client normalized scores.",
        oracle=ORACLE,feature_order=manifest["gate_feature_order"],rows={})
    for client in PINS:
        times = bounded(SOURCE / f"{client}.npz", "target_timestamps", 17192, 20625)
        if np.any(np.diff(times)<STEP) or times[0]<start or times[-1]>=end:
            raise ValueError("Gate timestamps outside declared block")
        cut = int(np.searchsorted(times,cutoff))+17192
        protocol["rows"][client] = dict(zip(PARTS,([14635,17192],[17192,cut],[cut,20625])))
    _check_protocol(protocol, manifest)
    save(out/"protocol.json",protocol)
    save(out/"provenance.json",hashes)
    return protocol,hashes


def _source_hashes(manifest: dict) -> dict[str, str]:
    hashes = {}
    for client in PINS:
        info = manifest["clients"][client]
        archive = SOURCE/info["artifact"]["path"]
        if digest(archive)!=info["artifact"]["sha256"]:
            raise ValueError("Unexpected client archive")
        slices = info["slices"]
        if slices["gate_development"]!=[17192,20625] or slices[PARTS[0]]!=[14635,17192]:
            raise ValueError("Unexpected source slices")
        file = MLP/f"{client}_calibrated.json"
        meta = read(file)
        if digest(file)!=PINS[client] or meta["scaler"]!=info["scaler"] or meta["inputs"]["archive"]!=info["artifact"]:
            raise ValueError("Unexpected calibrated MLP")
        ridge_file = RIDGE/f"{client}_gaussian.json"
        r = read(ridge_file)
        if r["scaler"]!=info["scaler"] or r["archive"]!=info["artifact"]:
            raise ValueError("Unexpected calibrated Ridge")
        for p in (archive,file,Path(meta["checkpoint"]),ridge_file,RIDGE/f"{client}_selected.json",
                  MLP/f"{client}_issued.npz",RIDGE/f"{client}_issued.npz"):
            hashes[str(p)] = digest(p)
        if hashes[str(MLP/f"{client}_issued.npz")]!=meta["issued_sha256"]:
            raise ValueError("Changed issued forecasts")
        if hashes[str(Path(meta["checkpoint"]))] != meta["checkpoint_sha256"]:
            raise ValueError("Changed MLP checkpoint")
    return hashes


def issue(out,protocol,client):
    ridge = GaussianRidge.load(RIDGE/f"{client}_gaussian.json")
    mlp = CalibratedMLP.load(MLP/f"{client}_calibrated.json")
    archive = SOURCE/f"{client}.npz"
    for part in PARTS:
        bounds = protocol["rows"][client][part]
        t,o,x,features,raw = [bounded(archive,k,*bounds) for k in
                              ("target_timestamps","forecast_origins","X_normalized","gate_features","X_raw")]
        align(t,o,t)
        r,rs = ridge.predict_distribution(x)
        m,ms = mlp.predict_distribution(x)
        means = np.column_stack((r,m))
        scales = np.column_stack((rs,ms))
        GaussianPair(means,scales,[.5,.5])
        kw = ridge.scaler.inverse_mean(means)
        if part==PARTS[0]:
            for folder in (RIDGE,MLP):
                with np.load(folder/f"{client}_issued.npz") as old:
                    align(t,old["forecast_origins"],old["target_timestamps"])
                    if folder==RIDGE:
                        np.testing.assert_allclose(kw[:,0],old["mean_kw"],rtol=1e-13,atol=1e-10)
                        kw[:,0] = old["mean_kw"]
                    else:
                        np.testing.assert_array_equal(m,old["mean_z"])
                        np.testing.assert_array_equal(ms,old["sd_z"]*mlp.multiplier)
                        kw[:,1] = old["mean_kw"]
        np.savez_compressed(out/f"{client}_{part}.npz",client=client,partition=part,target_timestamps=t,
                            forecast_origins=o,means_z=means,scales_z=scales,means_kw=kw,
                            scales_kw=ridge.scaler.inverse_sd(scales),gate_features=features,
                            last_zero=raw[:,-1]==0,last_six_zero=(raw[:,-6:]==0).all(axis=1))


def run():
    from aegisloop.complementarity_results import analyze
    out = create_run_dir(Path("runs"),"expert-complementarity")
    protocol,hashes = prepare(out)
    for client in PINS:
        issue(out,protocol,client)
    weights,curves,frozen = [],[],{}
    for client in PINS:
        scaler = GaussianRidge.load(RIDGE/f"{client}_gaussian.json").scaler
        part = PARTS[1]
        with np.load(out/f"{client}_{part}.npz") as f:
            actual = targets(out,protocol,client,part)
            w,obj = fit_weight(part,scaler.normalize(actual),f["means_z"],f["scales_z"])
            medians = np.median(f["gate_features"][:,[1,4,2]],axis=0).tolist()
        frozen[client] = dict(ridge_weight=w,medians=medians)
        weights.append(dict(client=client,ridge_weight=w,mlp_weight=1-w,count=len(actual)))
        curves.extend(dict(client=client,ridge_weight=i/100,crps_z=v,count=len(actual)) for i,v in enumerate(obj))
    write_table(out/"constant_weight_objectives.csv",curves)
    write_table(out/"constant_weights.csv",weights)
    save(out/"frozen.json",frozen)
    save(out/"static_binding.json", _binding(out))
    analyze(out,protocol,verify_static_freeze(out, protocol))
    if any(digest(Path(p))!=h for p,h in hashes.items()):
        raise ValueError("Input artifact changed")
    save(out/"metadata.json",dict(phase="3.4",manifest_sha256=baselines.MANIFEST_SHA,
        model_order=["ridge","mlp"],mlp_run=MLP.name,ridge_run=RIDGE.name,immutable_inputs=len(hashes),
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
        random_seed=None))
    return out


if __name__=="__main__":
    print(run())
