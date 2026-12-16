import csv
import json
from datetime import datetime, timedelta

import numpy as np

from aegisloop.cli import main
from aegisloop.preprocessing import _artifact_fingerprints


def test_windows_cli_exports_expert_fit_eda_and_refuses_final_test(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    start = datetime(2011, 1, 3)
    validation, final = start + timedelta(hours=170), start + timedelta(hours=176)
    (prepared / "splits.json").write_text(json.dumps({"blocks": [
        {"name": "expert_fit", "start": str(start), "end_exclusive": str(validation)},
        {"name": "expert_validation", "start": str(validation), "end_exclusive": str(final)},
        {"name": "final_test", "start": str(final), "end_exclusive": str(final + timedelta(hours=1))},
    ]}), encoding="utf-8")
    (prepared / "selected_clients.json").write_text(json.dumps({
        "strategy": "stratified", "selected": [{"client_id": "MT_001"}]}), encoding="utf-8")
    csv_path = prepared / "development_hourly.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "client_id", "demand_kw", "is_valid", "invalid_reason", "partition"])
        for index in range(176):
            partition = "expert_fit" if index < 170 else "expert_validation"
            writer.writerow([start + timedelta(hours=index), "MT_001", index % 24 if index < 170 else 9999,
                             1, "", partition])

    def write_fingerprints():
        (prepared / "artifact_fingerprints.json").write_text(json.dumps(_artifact_fingerprints(prepared)),
                                                             encoding="utf-8")

    write_fingerprints()
    args = ["data", "windows", "--prepared-dir", str(prepared)]
    assert main(args) == 0
    results, = (tmp_path / "runs").glob("data-windows-*/results")
    with np.load(results / "windows.npz", allow_pickle=False) as arrays:
        assert arrays["X"].shape == (128, 48)
        assert np.all(arrays["target_timestamp"] < np.datetime64(final, "s"))
        assert arrays["y"][-1] == 9999
    with (results / "eda_summary.csv").open(encoding="utf-8") as stream:
        summary, = csv.DictReader(stream)
    assert summary["valid_hours"] == "170"
    assert summary["max_kw"] == "23.0"
    assert len(list(results.glob("*.png"))) == 3

    with csv_path.open("a", newline="", encoding="utf-8") as stream:
        # The timestamp must independently block this mislabeled row before float parsing.
        csv.writer(stream).writerow([final, "MT_001", "must never parse", 1, "", "expert_validation"])
    write_fingerprints()
    assert main(args) == 1
    assert "final-test rows" in capsys.readouterr().err
    assert list((tmp_path / "runs").glob("data-windows-*/results")) == [results]
