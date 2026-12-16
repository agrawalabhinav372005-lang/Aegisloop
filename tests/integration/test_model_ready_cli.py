import csv
import json

import numpy as np
import pytest

from aegisloop.cli import main
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.model_ready import load_partition
from aegisloop.preprocessing import _artifact_fingerprints
from aegisloop.windows import generate_windows, read_development


def test_model_ready_roundtrip_and_target_mutation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prepared = tmp_path / "prepared"
    source = tmp_path / "windows"
    prepared.mkdir()
    source.mkdir()
    times = np.datetime64("2011-01-01T00:00:00") + np.arange(68) * np.timedelta64(1, "h")
    blocks = [{"name": name, "start": str(times[start]), "end_exclusive": str(times[stop])}
              for name, start, stop in (("expert_fit", 0, 60), ("expert_validation", 60, 66),
                                        ("final_test", 66, 67))]
    (prepared / "splits.json").write_text(json.dumps({"blocks": blocks}))
    (prepared / "selected_clients.json").write_text(json.dumps({
        "strategy": "stratified", "selected": [{"client_id": "MT_001"}]}))

    def prepare(last_value):
        with (prepared / "development_hourly.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp", "client_id", "partition", "is_valid", "demand_kw"])
            for i in range(66):
                writer.writerow([times[i], "MT_001", blocks[int(i >= 60)]["name"], 1,
                                 i if i < 65 else last_value])
        (prepared / "artifact_fingerprints.json").write_text(json.dumps(_artifact_fingerprints(prepared)))
        arrays, _ = generate_windows(read_development(prepared))
        np.savez_compressed(source / "windows.npz", **arrays)
        manifest = {"lookback_hours": 48, "horizon_hours": 1, "phase2a": str(prepared),
                    "phase2a_inputs": {p.name: fingerprint(p, PAYLOAD_LIMIT) for p in prepared.iterdir()
                                       if p.name != "artifact_fingerprints.json"},
                    "artifacts": {"windows.npz": fingerprint(source / "windows.npz", PAYLOAD_LIMIT)}}
        (source / "manifest.json").write_text(json.dumps(manifest))

    def run():
        old = set(tmp_path.glob("runs/*/results"))
        assert main(["data", "model-ready", "--windows-dir", str(source)]) == 0
        result, = set(tmp_path.glob("runs/*/results")) - old
        return result

    prepare(65)
    first, second = run(), run()
    for name in ("manifest.json", "MT_001.npz"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    data = load_partition(first, "MT_001", "expert_validation")
    assert data["gate_features"].shape == (6, 7)
    np.testing.assert_equal(data["X_raw"][0], np.arange(12, 60))
    np.testing.assert_allclose(data["X_normalized"][0], (np.arange(12, 60) - 29.5) / np.std(np.arange(60)))
    assert data["gate_features"].dtype == data["X_normalized"].dtype == np.float32
    prepare(10000)
    changed = load_partition(run(), "MT_001", "expert_validation")
    assert changed["y_normalized"][-1] != data["y_normalized"][-1]
    for key in ("gate_features", "X_normalized", "forecast_origins", "target_timestamps"):
        np.testing.assert_equal(changed[key], data[key])
    with pytest.raises(KeyError):
        load_partition(first, "MT_001", "final_test")
    with (first / "MT_001.npz").open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="fingerprint"):
        load_partition(first, "MT_001", "expert_fit")
