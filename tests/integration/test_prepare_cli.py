import csv
import json
import math
from datetime import datetime, timedelta

from aegisloop import data, preprocessing
from aegisloop.cli import main


def test_prepare_publishes_development_only_and_verifies_reruns(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "data" / "raw" / data.DIRECTORY
    raw.mkdir(parents=True)
    source = raw / data.PAYLOAD
    start = datetime(2011, 1, 1)
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["", *[f"MT_{i:03}" for i in range(1, 371)]])
        for i in range(960):
            # Numeric decoding for default preparation must end before these tokens.
            hour = i // 4
            power = 20 + 8 * math.sin(hour * math.pi / 12)
            sign = (-1) ** (hour // 24)
            readings = [power, power + 1.2 * sign, power + 5 * sign, power if hour % 24 < 18 else 0]
            cycle = [f"{value:.6f}".replace(".", ",") for value in readings]
            values = ["held-out"] * 370 if i >= 816 else (cycle * 93)[:370]
            writer.writerow([start + timedelta(minutes=15 * (i + 1)), *values])
    monkeypatch.setattr(data, "verify", lambda _: {"files": {data.PAYLOAD: data.fingerprint(source, 10**7)}})
    read = preprocessing._reading

    def expect_development(token):
        assert token != "held-out"
        return read(token)

    monkeypatch.setattr(preprocessing, "_reading", expect_development)
    args = ["data", "prepare"]
    assert main(args) == 0
    prepared, = (tmp_path / "data" / "processed").iterdir()
    splits = json.loads((prepared / "splits.json").read_text(encoding="utf-8"))
    final_start = splits["blocks"][-1]["start"]
    state = json.loads((prepared / "activation_state.json").read_text(encoding="utf-8"))
    assert datetime.fromisoformat(state["last_development_hour_end"]) + timedelta(hours=1) == (
        datetime.fromisoformat(final_start)
    )
    selection = json.loads((prepared / "selected_clients.json").read_text(encoding="utf-8"))
    assert selection["strategy"] == "stratified"
    assert [item["stratum"] for item in selection["selected"]] == ["strong", "moderate", "weak", "intermittent"]
    assert state["client_ids"] == [item["client_id"] for item in selection["selected"]]
    assert len(state["activation"]) == 4
    output = prepared / "development_hourly.csv"
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 * 204
    assert all(row["timestamp"] < final_start and row["is_valid"] == "1" for row in rows)

    def no_scan(*args):
        raise AssertionError("verified rerun should reuse the published artifacts")

    monkeypatch.setattr(preprocessing, "scan_schema", no_scan)
    assert main(args) == 0
    with output.open("a", encoding="utf-8") as stream:
        stream.write("tampered\n")
    assert main(args) == 1
    assert "artifact fingerprint mismatch" in capsys.readouterr().err
