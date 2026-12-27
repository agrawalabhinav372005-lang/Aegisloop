import json

import numpy as np

from aegisloop import baselines
from aegisloop.cli import main
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.ridge import RidgeExpert


def test_smoke_uses_only_fit_prefix(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x = np.random.default_rng(3).normal(size=(9, 48))
    y = x[:, -1].copy()
    t = np.arange(9) * np.timedelta64(1, "h") + np.datetime64("2011-01-01T01")
    archive = tmp_path / "MT_313.npz"
    manifest = tmp_path / "manifest.json"
    args = ["train-experts", "ridge-smoke", "--model-ready-dir", str(tmp_path)]

    def run():
        np.savez_compressed(archive, X_normalized=x, y_normalized=y, target_timestamps=t, y_raw=y*2+20)
        info = dict(artifact=fingerprint(archive, PAYLOAD_LIMIT), slices={"expert_fit": [0, 6]},
                    scaler=dict(client_id="MT_313", mean=20., sd=2., count=6, fit_start=str(t[0]),
                                fit_end=str(t[5]), source_sha256="fixture"))
        block = dict(name="expert_fit", start=str(t[0]), end_exclusive=str(t[6]))
        manifest.write_text(json.dumps(dict(clients={"MT_313": info}, development_blocks=[block])))
        monkeypatch.setattr(baselines, "MANIFEST_SHA", fingerprint(manifest, PAYLOAD_LIMIT)["sha256"])
        before = set(tmp_path.glob("runs/*/ridge.json"))
        assert main(args) == 0
        path, = set(tmp_path.glob("runs/*/ridge.json")) - before
        record = json.loads(path.read_text())
        assert record["metadata"]["count"] == 6 and record["metadata"]["last_target"] == str(t[5])
        return RidgeExpert.load(path)

    original = run()
    x[6:] = np.nan
    y[6:] = np.inf
    changed = run()
    np.testing.assert_equal(original.coefficients, changed.coefficients)
    assert original.intercept == changed.intercept
