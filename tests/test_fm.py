"""Foundation-model inputs and TimesFM level mapping (no model needed)."""
import numpy as np
import pandas as pd

from tsenergy import fm_inputs as FI
from tsenergy.fm_models import timesfm_levels
from tsenergy.metrics import LEVELS


def _grid(n=3000):
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    df = pd.DataFrame({"afrr_up_price": np.arange(n, dtype=float)}, index=idx)
    for c in FI.PAST + FI.DA + FI.CAL:
        df[c] = np.arange(n, dtype=float) + 0.5
    return df


def test_pred_len_and_step():
    assert FI.pred_len("1h") == 9 and FI.pred_len("24h") == 101 and FI.pred_len("1h", "realtime") == 5
    assert FI.target_step("1h") == 8 and FI.target_step("24h") == 100 and FI.target_step("1h", "realtime") == 4


def test_context_ends_at_a_and_window_hits_target():
    df = _grid()
    T = df.index[[2500, 2600]]
    for h, var in [("1h", "standard"), ("24h", "standard"), ("1h", "realtime")]:
        L = FI.pred_len(h, var)
        X = FI.build_fm(df, T, L, var)
        pos = df.index.get_indexer(T)
        a = pos - FI.VARIANTS[var]
        assert X["target"].shape == (2, FI.CTX)
        assert (X["target"][:, -1] == a).all() and (X["target"][:, 0] == a - FI.CTX + 1).all()
        W = FI.window_truth(df, T, L, var)
        assert (W[:, FI.target_step(h, var)] == pos + FI.HORIZONS[h]).all()
        assert X["cal"].shape == (2, 4, FI.CTX + L) and X["past"].shape == (2, 6, FI.CTX)


def test_known_window_masked_until_published():
    df = _grid()
    # origin 12:00 UTC on a winter day: tomorrow's DA forecasts are published at 17:00 UTC -> unpublished
    T = pd.DatetimeIndex(["2024-01-25 12:00"], tz="UTC")
    X = FI.build_fm(df, T, FI.pred_len("24h"))
    k = X["known"][0, 0]
    assert np.isfinite(k[: FI.CTX]).all()
    win = df.index[df.index.get_loc(T[0]) - 5 + 1: df.index.get_loc(T[0]) - 5 + 1 + FI.pred_len("24h")]
    tomorrow = win.tz_convert("Europe/Berlin").normalize() > T[0].tz_convert("Europe/Berlin").normalize()
    assert np.isnan(k[FI.CTX:][tomorrow]).all() and np.isfinite(k[FI.CTX:][~tomorrow]).all()


def test_timesfm_levels():
    dec = np.array([[10., 20, 30, 40, 50, 60, 70, 80, 100]])
    q = timesfm_levels(dec)[0]
    lv = {round(float(t), 2): v for t, v in zip(LEVELS, q)}
    assert lv[0.5] == 50 and lv[0.15] == 15 and lv[0.85] == 90
    assert lv[0.95] == 100 + 0.5 * 20 and lv[0.99] == 100 + 0.9 * 20
    assert lv[0.05] == 10 - 0.5 * 10 and lv[0.01] == 10 - 0.9 * 10


def test_window_fallback_past_grid_end():
    """One-call plan (L = 101): 1 h origins whose 101-step window passes the grid end get a
    separate 9-step call, one origin per call (DEVIATIONS.md entry 13)."""
    import pytest
    from tsenergy import fm_run as R
    df = _grid()
    n = len(df)
    T = df.index[[2500, n - 60, n - 10]]           # fits; 1 h only, 101 window too long; same
    need = {"1h": set(T), "24h": {T[0]}}
    calls = R.window_fallback(df, T, 101, {"1h": 8, "24h": 100}, need, "standard", 16)
    assert len(calls) == 2
    assert list(calls[0][0]) == [T[0]] and calls[0][1] == 101 and calls[0][3] == 16
    Tf, Lf, stf, bsf = calls[1]
    assert list(Tf) == list(T[1:]) and Lf == 9 and stf == {"1h": 8} and bsf == 1
    # the 9-step window ends exactly at the target T + 1 h
    W = FI.window_truth(df, Tf, Lf, "standard")
    assert (W[:, 8] == df.index.get_indexer(Tf) + 4).all()
    # nothing to fall back to: unchanged single call
    assert len(R.window_fallback(df, T[:1], 101, {"1h": 8, "24h": 100}, need, "standard", 16)) == 1
    # a 24 h origin past the grid end cannot be rescued -> InputError
    with pytest.raises(R.InputError):
        R.window_fallback(df, T[1:2], 101, {"1h": 8, "24h": 100}, {"1h": set(), "24h": {T[1]}}, "standard", 16)
