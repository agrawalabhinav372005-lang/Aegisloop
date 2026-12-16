import numpy as np
import pytest

from aegisloop.eda import pearson, trailing_sd
from aegisloop.windows import STEP, Series, generate_windows


def series(values, partitions=None, hours=None):
    values = np.array(values, dtype=float)
    stamps = np.datetime64("2011-01-01T00", "h") + (
        np.arange(len(values)) if hours is None else np.asarray(hours)
    ) * STEP
    return Series(stamps, np.array(partitions or ["expert_fit"] * len(values)), values)


def test_manual_windows_include_first_and_last_target_in_causal_lag_order():
    source = series([10, 20, 30, 40, 50], ["expert_fit"] * 3 + ["expert_validation"] * 2)
    arrays, counts = generate_windows({"A": source}, lookback=2)
    np.testing.assert_array_equal(arrays["X"], [[10, 20], [20, 30], [30, 40]])
    np.testing.assert_array_equal(arrays["y"], [30, 40, 50])
    np.testing.assert_array_equal(arrays["forecast_origin"], source.timestamps[[1, 2, 3]])
    np.testing.assert_array_equal(arrays["target_timestamp"], source.timestamps[[2, 3, 4]])
    assert np.all(arrays["target_timestamp"] - arrays["forecast_origin"] == STEP)
    assert arrays["partition"].tolist() == ["expert_fit", "expert_validation", "expert_validation"]
    assert counts == [
        {"client_id": "A", "partition": "expert_fit", "candidates": 3, "accepted": 1,
         "invalid_target": 0, "insufficient_history": 2, "invalid_history": 0},
        {"client_id": "A", "partition": "expert_validation", "candidates": 2, "accepted": 2,
         "invalid_target": 0, "insufficient_history": 0, "invalid_history": 0},
    ]


def test_history_with_gap_is_not_compressed_and_rejection_reasons_are_exclusive():
    data = series([np.nan, 2, 3, 4, np.inf, 6, 7, 8], hours=[0, 1, 3, 4, 5, 6, 7, 8])
    arrays, (counts,) = generate_windows({"A": data}, lookback=2)
    assert counts["invalid_target"] == 2
    assert counts["insufficient_history"] == 1
    assert counts["invalid_history"] == 4
    assert counts["accepted"] == 1
    assert counts["candidates"] == 8
    np.testing.assert_array_equal(arrays["X"], [[6, 7]])
    np.testing.assert_array_equal(arrays["y"], [8])


def test_clients_keep_independent_inputs_and_samples_are_chronological():
    arrays, _ = generate_windows({"Z": series([10, 20, 30, 40]), "A": series([1, 2, 3, 4])}, lookback=2)
    assert arrays["client_id"].tolist() == ["A", "Z", "A", "Z"]
    np.testing.assert_array_equal(arrays["X"], [[1, 2], [10, 20], [2, 3], [20, 30]])
    assert np.all(np.diff(arrays["target_timestamp"]) >= np.timedelta64(0, "h"))


def test_future_mutation_leaves_earlier_inputs_and_targets_identical():
    baseline, _ = generate_windows({"A": series([1, 2, 3, 4, 5, 6])}, lookback=2, horizon=2)
    changed, _ = generate_windows({"A": series([1, 2, 3, 4, 5, np.nan])}, lookback=2, horizon=2)
    np.testing.assert_array_equal(changed["X"], baseline["X"][:-1])
    np.testing.assert_array_equal(changed["y"], baseline["y"][:-1])
    assert np.all(baseline["target_timestamp"] - baseline["forecast_origin"] == 2 * STEP)


def test_final_test_and_duplicate_timestamps_fail_closed():
    with pytest.raises(ValueError, match="final-test"):
        generate_windows({"A": series([1, 2], ["expert_fit", "final_test"])}, lookback=1)
    with pytest.raises(ValueError, match="unique and ascending"):
        generate_windows({"A": series([1, 2], hours=[0, 0])}, lookback=1)


def test_trailing_sd_is_causal_and_aligned_pearson_keeps_gaps():
    values = np.array([1, 3, np.nan, 5, 7, 11], dtype=float)
    expected = [np.nan, 1, np.nan, np.nan, 1, 2]
    np.testing.assert_array_equal(trailing_sd(values, 2), expected)
    values[-1] = 100
    np.testing.assert_array_equal(trailing_sd(values, 2)[:-1], expected[:-1])
    correlation, count = pearson(np.array([1, 2, np.nan, 3]), np.array([2, np.nan, 9, 6]))
    assert count == 2
    assert correlation == pytest.approx(1)
