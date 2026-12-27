import csv
import json

import numpy as np

from aegisloop import baselines
from aegisloop.calibration import GaussianBaseline
from aegisloop.cli import main
from aegisloop.data import PAYLOAD_LIMIT, fingerprint


def test_calibration_artifact_and_partition_boundary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t = np.datetime64("2012-01-01") + np.arange(6) * np.timedelta64(1, "h")
    x = np.ones((6, 48))
    x[5] = np.nan
    path = tmp_path / "fixture.npz"
    np.savez_compressed(path, X_raw=x, y_raw=[10000., 1., 1., 1., 1., np.nan],
                        target_timestamps=t, forecast_origins=t-np.timedelta64(1, "h"))
    ref = fingerprint(path, PAYLOAD_LIMIT)
    info = dict(artifact=ref, slices={"expert_calibration": [1, 5]}, scaler={"sd": 10.})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clients": {c: info for c in baselines.CLIENTS}}))
    monkeypatch.setattr(baselines, "MANIFEST_SHA", fingerprint(manifest, PAYLOAD_LIMIT)["sha256"])
    assert main(["train-experts", "calibrate-baselines", "--model-ready-dir", str(tmp_path),
                 "--scale-floor-fraction", ".02"]) == 0
    out, = tmp_path.glob("runs/baseline-calibration-*")
    with (out / "in_sample_calibration.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    for row in rows:
        assert row["sample_count"] == "4" and row["floor_used"] == "True"
        c, m = row["client_id"], row["baseline_id"]
        artifact = out / f"{c}_{m}.json"
        assert json.loads(artifact.read_text())["archive"] == ref
        model = GaussianBaseline.load(artifact)
        history = np.arange(96.).reshape(2, 48)
        mean, scale = model.predict(history)
        np.testing.assert_equal(mean, baselines.predict(history, m))
        np.testing.assert_equal(scale, [.2, .2])
