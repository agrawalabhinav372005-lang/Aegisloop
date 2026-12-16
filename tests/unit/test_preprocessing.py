"""Small offline checks for chronological UCI preparation."""

import csv
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from aegisloop.config import PreparationConfig
from aegisloop.preprocessing import (
    HOUR, QUARTER, Block, aggregate, chronological_blocks, dst_excluded, lag24,
    load_final_hours, pairwise_pearson, profile_clients, scan_schema, select_clients,
)

START = datetime(2011, 1, 1)


def write_source(path: Path, labels: list[datetime], rows: list[list[str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter=";", quoting=csv.QUOTE_ALL)
        writer.writerow(["", *[f"MT_{i + 1:03}" for i in range(len(rows[0]))]])
        writer.writerows([str(label), *row] for label, row in zip(labels, rows, strict=True))
    return path


def test_quoted_parsing_alignment_average_and_midnight(tmp_path):
    start = START + HOUR * 23
    labels = [start + QUARTER * i for i in range(1, 9)]
    source = write_source(tmp_path / "raw.txt", labels,
                          [[s] for s in ("100", "120", "110", "130", "5,5", "5,5", "5,5", "5,5")])
    schema = scan_schema(source, expected_clients=1)
    assert schema.clients == ("MT_001",)
    midnight = START + timedelta(days=1)
    result = aggregate(source, schema, Block("fixture", midnight, midnight + 2 * HOUR), schema.clients)
    np.testing.assert_array_equal(result.demand[:, 0], [115, 5.5])
    assert result.activation == [labels[0]]


@pytest.mark.parametrize("offsets", [[1, 1], [2, 1], [0, 1.5]])
def test_invalid_timestamps_rejected(tmp_path, offsets):
    labels = [START + QUARTER * i for i in offsets]
    source = write_source(tmp_path / "raw.txt", labels, [["1"], ["2"]])
    with pytest.raises(ValueError, match="timestamp|quarter-hour"):
        scan_schema(source, expected_clients=1)


def test_gap_pre_activation_and_bad_measurements(tmp_path):
    labels = [START + QUARTER * i for i in range(1, 21) if i != 6]
    readings = ["0"] * 4 + ["2", "2", "2"] + ["0"] * 4 + ["", "-2", "oops;quoted", "inf"] + ["1"] * 4
    source = write_source(tmp_path / "raw.txt", labels, [[x] for x in readings])
    schema = scan_schema(source, expected_clients=1)
    assert schema.missing_quarters == 1
    result = aggregate(source, schema, Block("fixture", START + HOUR, START + 6 * HOUR), schema.clients)
    assert result.activation == [START + 5 * QUARTER]
    np.testing.assert_array_equal(result.flags[:, 0], [32, 1, 0, 4 | 8 | 16 | 64, 0])
    np.testing.assert_array_equal(result.demand[:, 0], [np.nan, np.nan, 0, np.nan, 1])


@pytest.mark.parametrize("day", [datetime(2011, 3, 27), datetime(2011, 10, 30)])
def test_dst_masks_both_midnights_and_skips_activation(tmp_path, day):
    labels = [day + QUARTER * i for i in range(-7, 101)]
    source = write_source(tmp_path / "dst.txt", labels,
                          [["8" if day <= ts <= day + 24 * HOUR else "0"] for ts in labels])
    schema = scan_schema(source, expected_clients=1)
    result = aggregate(source, schema, Block("fixture", day - HOUR, day + 26 * HOUR), schema.clients)
    assert result.flags[:, 0].tolist() == [32] + [2] * 25 + [32]
    assert result.activation == [None]
    assert not dst_excluded(day + 25 * HOUR)


def test_lag_uses_grid_positions_across_gaps():
    values = np.full(55, np.nan)
    values[[0, 2, 5, 24, 26, 29]] = [1, 3, 2, 4, 12, 8]
    correlation, pairs = lag24(values)
    assert pairs == 3
    assert correlation == pytest.approx(1)


def test_quartile_selection_is_deterministic_and_insufficient_fails():
    profiles = [{"client_id": f"MT_{i:03}", "lag24": 0.5, "eligible": True} for i in range(8, 0, -1)]
    assert [p["client_id"] for p in select_clients(profiles)] == ["MT_001", "MT_003", "MT_005", "MT_007"]
    with pytest.raises(ValueError, match="only 3 eligible"):
        select_clients(profiles[:3])


def test_strata_boundaries_lower_medians_and_tie_breaks():
    rows = [
        ("MT_001", 0.95, 0.099), ("MT_002", 0.95, 0.03),
        ("MT_003", 0.90, 0), ("MT_004", 0.9499, 0),
        ("MT_005", 0.8999, 0), ("MT_006", 0.80, 0),
        ("MT_007", 0.99, 0.10), ("MT_008", 0.50, 0.10),
    ]
    profiles = [{"client_id": name, "lag24": corr, "post_activation_zero_fraction": zero, "eligible": True}
                for name, corr, zero in reversed(rows)]
    profiles.append({"client_id": "MT_000", "lag24": 0.95, "post_activation_zero_fraction": 0, "eligible": False})
    selected = select_clients(profiles, "stratified")
    assert [p["stratum"] for p in selected] == ["strong", "moderate", "weak", "intermittent"]
    assert [p["client_id"] for p in selected] == ["MT_001", "MT_003", "MT_006", "MT_007"]
    assert [p["stratum_population"] for p in selected] == [2, 2, 2, 2]
    assert selected == select_clients(list(reversed(profiles)), "stratified")
    with pytest.raises(ValueError, match=r"empty eligible strata: intermittent .*intermittent=0"):
        select_clients([p for p in profiles if p["post_activation_zero_fraction"] < 0.10], "stratified")


def test_boundaries_and_future_values_cannot_change_fit_or_selection(tmp_path, monkeypatch):
    from aegisloop import preprocessing as prep

    labels = [START + QUARTER * i for i in range(1, 801)]
    rows = []
    for i in range(len(labels)):
        hour = i // 4
        power = 20 + 8 * math.sin(hour * math.pi / 12)
        day_sign = (-1) ** (hour // 24)
        values = [power, power + 1.2 * day_sign, power + 5 * day_sign, power if hour % 24 < 18 else 0]
        rows.append([f"{value:.6f}".replace(".", ",") for value in values])
    source = write_source(tmp_path / "base.txt", labels, rows)
    seen = []
    original = prep._reading

    def fitting_only(token):
        assert token != "held-out!"
        seen.append(token)
        return original(token)

    monkeypatch.setattr(prep, "_reading", fitting_only)

    def fit(source):
        schema = scan_schema(source, expected_clients=4)
        expert, blocks = chronological_blocks(schema)
        hourly = aggregate(source, schema, blocks[0], schema.clients)
        profiles = profile_clients(hourly, schema.clients, blocks[0], PreparationConfig(min_lag_pairs=2))
        selection = select_clients(profiles, "stratified")
        return expert, blocks, profiles, selection, pairwise_pearson(hourly, schema.clients, selection)

    baseline = fit(source)
    expert, blocks, _, selection, _ = baseline
    assert [p["client_id"] for p in selection] == ["MT_001", "MT_002", "MT_003", "MT_004"]
    assert expert.hours == 100
    assert [b.hours for b in blocks] == [70, 15, 15, 20, 30, 20, 30]
    assert blocks[0].start == START + HOUR
    assert all(left.end == right.start for left, right in zip(blocks, blocks[1:]))
    changed = [["held-out!"] * 4 if label > blocks[0].end - HOUR else row
               for label, row in zip(labels, rows, strict=True)]
    assert fit(write_source(tmp_path / "changed.txt", labels, changed)) == baseline
    assert len(seen) == 2 * 70 * 4 * 4
    schema = scan_schema(source, expected_clients=4)
    with pytest.raises(ValueError, match="opt-in"):
        load_final_hours(source, schema, blocks[-1], schema.clients, [None] * 4)


def test_final_handoff_preserves_active_zeros_and_rejects_bad_state(tmp_path):
    labels = [START + QUARTER * i for i in range(1, 21)]
    source = write_source(tmp_path / "raw.txt", labels,
                          [["2", "0"]] * 4 + [["0", "0"]] * 12 + [["0", "3"]] * 4)
    schema = scan_schema(source, expected_clients=2)
    development = Block("development", START + HOUR, START + 4 * HOUR)
    final_test = Block("final_test", development.end, START + 6 * HOUR)
    prepared = aggregate(source, schema, development, schema.clients)
    state_path = tmp_path / "activation_state.json"
    state = {"client_ids": list(schema.clients),
             "last_development_hour_end": str(development.end - HOUR),
             "activation": [str(prepared.activation[0]), None]}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    final = load_final_hours(source, schema, final_test, schema.clients, state_path, allow_final_test=True)
    np.testing.assert_array_equal(final.demand, [[0, np.nan], [0, 3]])
    assert prepared.activation == [START + QUARTER, None]
    assert final.activation == [START + QUARTER, START + 17 * QUARTER]
    with pytest.raises(ValueError, match="one entry per client"):
        aggregate(source, schema, development, schema.clients, [None])
    for field, bad, message in [
        ("activation", [None], "one entry per client"),
        ("activation", [str(final_test.start), None], "through development"),
        ("client_ids", list(reversed(schema.clients)), "client order"),
        ("last_development_hour_end", str(final_test.start), "cutoff"),
    ]:
        state_path.write_text(json.dumps({**state, field: bad}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_final_hours(source, schema, final_test, schema.clients, state_path, allow_final_test=True)


def test_pairwise_pearson_uses_only_shared_valid_hours():
    from aegisloop.preprocessing import Hourly

    hourly = Hourly(np.array([[1, 2], [2, np.nan], [np.nan, 9], [3, 6]]),
                    np.zeros((4, 2)), [None, None])
    pairs = pairwise_pearson(hourly, ("MT_001", "MT_002"),
                             [{"client_id": "MT_001"}, {"client_id": "MT_002"}])
    assert pairs == [{"clients": ["MT_001", "MT_002"], "valid_pairs": 2, "pearson": pytest.approx(1)}]
