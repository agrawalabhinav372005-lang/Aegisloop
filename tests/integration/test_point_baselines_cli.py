import csv
import json

import numpy as np

from aegisloop import baselines
from aegisloop.cli import main
from aegisloop.data import PAYLOAD_LIMIT, fingerprint


def test_paired_forecasts_survive_target_mutation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Only metadata pinning and figure rendering differ from the actual experiment.
    monkeypatch.setattr("aegisloop.baseline_figures.plot_validation", lambda *args: "fixture")
    root = tmp_path / "source"
    root.mkdir()
    x = np.tile(np.arange(48.), (6, 1))
    x[-1] = np.nan  # Forbidden later row cannot enter inference.
    times = np.datetime64("2012-01-01") + np.arange(6) * np.timedelta64(1, "h")

    def evaluate(target):
        path = root / "manifest.json"
        clients = {}
        for client in baselines.CLIENTS:
            archive = root / f"{client}.npz"
            np.savez_compressed(archive, X_raw=x, y_raw=[0., target, 0., 2., 3., np.nan],
                                target_timestamps=times, forecast_origins=times-np.timedelta64(1, "h"))
            clients[client] = {"artifact": fingerprint(archive, PAYLOAD_LIMIT), "scaler": {"sd": 2},
                               "slices": {"expert_fit": [0, 2], "expert_validation": [2, 5]}}
        path.write_text(json.dumps({"clients": clients}))
        monkeypatch.setattr(baselines, "MANIFEST_SHA", fingerprint(path, PAYLOAD_LIMIT)["sha256"])
        before = set(tmp_path.glob("runs/*"))
        assert main(["train-experts", "baselines", "--model-ready-dir", str(root)]) == 0
        result, = set(tmp_path.glob("runs/*")) - before
        with (result / "predictions.csv").open() as stream:
            return list(csv.DictReader(stream))

    first = evaluate(4.)
    changed = evaluate(99.)
    assert len(first) == 40
    assert [r["predicted_kW"] for r in first] == [r["predicted_kW"] for r in changed]
    assert [r["signed_error_kW"] for r in first] != [r["signed_error_kW"] for r in changed]
    def keys(model):
        return [(r["client_id"], r["partition"], r["forecast_origin"], r["target_timestamp"], r["actual_kW"])
                for r in first if r["baseline_name"] == model]
    assert keys("persistence") == keys("seasonal_naive")
