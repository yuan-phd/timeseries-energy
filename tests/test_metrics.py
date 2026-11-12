import numpy as np
import pandas as pd

from tsenergy import metrics as M
from tsenergy.features import seasonal_k
from tsenergy.task import threshold_series

L = M.LEVELS


def test_levels_and_columns():
    assert len(L) == 21 and L[0] == 0.01 and L[-1] == 0.99 and np.isclose(L.mean(), 0.5)
    assert M.QCOLS[0] == "q01" and M.QCOLS[10] == "q50" and M.QCOLS[-1] == "q99"


def test_point_forecast_crps_equals_mae():
    rng = np.random.default_rng(1)
    y = rng.normal(100, 50, 500)
    x = rng.normal(100, 50, 500)
    Q = np.repeat(x[:, None], 21, axis=1)
    assert np.allclose(M.crps(y, Q), np.abs(y - x))
    assert np.isclose(M.crps(y, Q).mean(), np.abs(y - x).mean())


def test_spike_prob_interpolation_and_clamp():
    Q = np.tile(np.arange(21, dtype=float), (5, 1))  # q_tau at 0, 1, ..., 20
    thr = np.array([-1.0, 0.0, 0.5, 20.0, 25.0])
    p = M.spike_prob(Q, thr)
    assert np.isclose(p[0], 0.99)                      # below q0.01: F = 0.01
    assert np.isclose(p[1], 1 - 0.01)                  # at q0.01: F = 0.01
    assert np.isclose(p[2], 1 - (0.01 + 0.5 * 0.04))   # halfway q0.01 -> q0.05
    assert np.isclose(p[3], 0.01)                      # at q0.99: F = 0.99
    assert np.isclose(p[4], 0.01)                      # above q0.99
    assert (p >= 0.01).all() and (p <= 0.99).all()


def test_spike_prob_ties_right_continuous():
    # persistence: all quantiles equal x
    Q = np.full((3, 21), 50.0)
    p = M.spike_prob(Q, np.array([49.0, 50.0, 51.0]))
    assert np.allclose(p, [0.99, 0.01, 0.01])  # thr == x: F counts all quantiles <= thr
    # plateau in the middle: q0.40..q0.60 all equal 10
    q = np.linspace(0, 20, 21)
    q[8:13] = 10.0
    p = M.spike_prob(q[None, :], np.array([10.0]))
    assert np.isclose(p[0], 1 - 0.60)  # F = tau of the last quantile equal to thr
    p = M.spike_prob(q[None, :], np.array([10.0 + 0.5 * (q[13] - 10.0)]))
    assert np.isclose(p[0], 1 - 0.625)


def test_precision_at_top_with_ties():
    score = np.array([0.9, 0.8, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1])
    label = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0])
    # top 30 %: k = 3 -> two above the tie, one drawn from four tied with one positive
    assert np.isclose(M.precision_at_top(score, label, 0.3), (1 + 0 + 1 * 1 / 4) / 3)
    # no ties at the cut-off
    assert np.isclose(M.precision_at_top(score, label, 0.2), 0.5)
    # all tied: precision = base rate
    assert np.isclose(M.precision_at_top(np.ones(10), label, 0.1), 0.3)


def test_bootstrap_reproducible_and_paired():
    t = pd.date_range("2025-01-01", periods=24 * 60, freq="1h", tz="UTC")
    b1 = M.block_ids(t, 1)
    b7 = M.block_ids(t, 7)
    assert b1.max() == 59 and b7.max() == 8
    a = [i.copy() for i in M.bootstrap_indices(b1, 50, seed=0)]
    b = [i.copy() for i in M.bootstrap_indices(b1, 50, seed=0)]
    c = [i.copy() for i in M.bootstrap_indices(b1, 50, seed=1)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))
    assert all(len(x) == len(t) for x in a)  # full days only here: same length
    # whole blocks: every drawn row comes with its 23 day-mates
    days = b1[a[0]]
    assert all(np.sum(days == d) % 24 == 0 for d in np.unique(days))


def test_holm():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    adj = M.holm(p)
    assert np.allclose(adj[[0, 2, 1, 4]], [0.04, 0.09, 0.09, 0.5])
    assert np.isnan(adj[3])


def test_threshold_matches_numpy_linear():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.lognormal(5, 0.5, 9000))
    s.iloc[100:400] = 0.0  # ties from gap filling
    thr = threshold_series(s).to_numpy()
    for t in (8640, 8700, 8999):
        assert thr[t] == np.quantile(s.iloc[t - 8640:t].to_numpy(), 0.9, method="linear")
    assert np.isnan(thr[8639])


def test_seasonal_k():
    assert seasonal_k(4, 5) == 1 and seasonal_k(96, 5) == 2 and seasonal_k(4, 1) == 1


def test_point_metrics_basic():
    y = np.array([1.0, 2.0, 10.0, 3.0])
    label = np.array([0, 0, 1, 0])
    Q = np.repeat(y[:, None], 21, axis=1)
    p = np.array([0.1, 0.1, 0.9, 0.1])
    m = M.point_metrics(y, label, Q, p, p_ref=np.full(4, 0.25))
    assert m["crps"] == 0 and m["mae_median"] == 0 and m["cov_10_90"] == 1
    assert np.isclose(m["pr_auc"], 1.0) and np.isclose(m["lift"], 4.0)
    assert np.isclose(m["brier"], 0.01) and np.isclose(m["bss"], 1 - 0.01 / 0.1875)
