import numpy as np
import pytest
from matplotlib.figure import Figure

from aegisloop.ridge import RidgeExpert
from aegisloop.ridge_figures import plot_hourly
from aegisloop.ridge_revision import prefix_alpha, verify_full
from aegisloop.ridge_training import check_chronology


def test_absolute_penalty_and_full_prefix_equivalence():
    x = np.random.default_rng(16).normal(size=(64, 48))
    y = x[:, 24] + .8 * x[:, -1]
    for alpha in (.001, 10., 100., 1000.):
        for k in (1200, 3001, 6002, 9003, 12005):
            assert prefix_alpha(alpha, k, 12005)/k == pytest.approx(alpha/12005)
        accepted = RidgeExpert.fit(x, y, alpha)
        verify_full(RidgeExpert.fit(x, y, prefix_alpha(alpha, 64, 64)), accepted)
        with pytest.raises(ValueError, match="differs"):
            verify_full(RidgeExpert.fit(x[:-1], y[:-1], alpha), accepted)


def test_fit_lower_bound_and_exclusive_end():
    t = np.datetime64("2011-01-01T00") + np.arange(4)*np.timedelta64(1,"h")
    blocks = [dict(name="expert_fit", start=str(t[0]), end_exclusive=str(t[2])),
              dict(name="expert_validation", start=str(t[2]), end_exclusive=str(t[3]+np.timedelta64(1,"h")))]
    check_chronology(t, t-np.timedelta64(1,"h"), 2, blocks)
    for idx, field, value in ((0,"start",t[1]),(1,"end_exclusive",t[-1])):
        invalid = [dict(b) for b in blocks]
        invalid[idx][field] = str(value)
        with pytest.raises(ValueError, match="chronology"):
            check_chronology(t, t-np.timedelta64(1,"h"), 2, invalid)


def test_week_plot_breaks_between_valid_hours():
    t = np.datetime64("2011-01-01T00") + np.array([0,1,4,5])*np.timedelta64(1,"h")
    ax = Figure().subplots()
    plot_hourly(ax, t, [10,20,30,40], "Actual")
    line, = ax.lines
    np.testing.assert_equal(line.get_ydata(), [10,20,np.nan,30,40])
    np.testing.assert_array_equal(line.get_xdata()[[0,1,3,4]], t)
