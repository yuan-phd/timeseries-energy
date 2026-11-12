"""Foundation-model inputs at origin T (ANALYSIS_PLAN.md sections 5, 6 and 8.1).

`build_fm(df, origins, L, variant, controls)` works on the full dataset or on any contiguous
slice of it with enough history (the leakage check passes masked slices). Every array is
read from explicit row positions relative to a, the last available target interval
(a = T - 1 h 15 min; T - 15 min under the real-time variant), so a value depends only on
the rows it reads.

Arrays per origin (C = CTX context rows ending at a, L = prediction length):
  target   (C,)            gap-filled price, rows a-C+1 .. a
  past     (6, C)          past observations on the same rows (past_only)
  known    (3, C + L)      DE-LU day-ahead forecasts on the context rows and the prediction
                           window a+1 .. a+L; window values not published at T are NaN
  cal      (4, C + L)      calendar codes (local time of each row's interval start)
The forecast for the target interval (start T + h) is the last step of the window when
L = h + (steps from a to T) (h + 5 standard, h + 1 real-time).
"""
import numpy as np
import pandas as pd

from .availability import da_publication
from .task import HORIZONS, VARIANTS, threshold_series

CTX = 2016
PAST = ["de_ws_error", "net_flow_de", "net_flow_fr", "net_flow_it", "ch_load_fc", "de_load_fc"]
DA = ["de_wind_onshore_da", "de_wind_offshore_da", "de_solar_da"]
CAL = ["cal_hour", "cal_weekday", "cal_month", "cal_holiday"]
CONFIG_ARRAYS = {"none": ["target"], "past_only": ["target", "past"],
                 "known_future": ["target", "known", "cal"]}
CONTROLS = ["ctrl_a_target_price", "ctrl_b_price_ending_T", "ctrl_b_rt_price_ending_T15",
            "ctrl_c_da_unpublished_day", "ctrl_d_label_threshold"]
CONTROLS_BY_VARIANT = {
    "standard": ["ctrl_a_target_price", "ctrl_b_price_ending_T", "ctrl_c_da_unpublished_day",
                 "ctrl_d_label_threshold"],
    "realtime": ["ctrl_a_target_price", "ctrl_b_rt_price_ending_T15", "ctrl_c_da_unpublished_day",
                 "ctrl_d_label_threshold"],
}
DAY = 96


def pred_len(h_name, variant="standard"):
    """h + 5 standard, h + 1 real-time (steps of 15 minutes)."""
    return HORIZONS[h_name] + VARIANTS[variant]


def target_step(h_name, variant="standard"):
    """0-based index of the target interval inside the prediction window a+1 .. a+L."""
    return pred_len(h_name, variant) - 1


def _rows(start, n):
    return start[:, None] + np.arange(n)[None, :]


def build_fm(df, origins, L, variant="standard", controls=False, arrays=("target", "past", "known", "cal")):
    off = VARIANTS[variant]
    origins = pd.DatetimeIndex(origins)
    pos = df.index.get_indexer(origins)
    if (pos < 0).any():
        raise ValueError("origin not on the grid slice")
    pa = pos - off
    if (pa - CTX + 1 < 0).any():
        raise ValueError("not enough history in the slice")
    if (pa + L >= len(df)).any():
        raise ValueError("slice ends too early")
    ctx_rows = _rows(pa - CTX + 1, CTX)          # (n, C)
    all_rows = _rows(pa - CTX + 1, CTX + L)      # (n, C + L)
    out = {}
    if "target" in arrays:
        out["target"] = df["afrr_up_price"].to_numpy(float)[ctx_rows]
    if "past" in arrays:
        out["past"] = np.stack([df[c].to_numpy(float)[ctx_rows] for c in PAST], axis=1)
    if "known" in arrays:
        pub = pd.DatetimeIndex(da_publication(df.index)).tz_convert("UTC").tz_localize(None).to_numpy()
        orig = origins.tz_convert("UTC").tz_localize(None).to_numpy()
        published = pub[all_rows] <= orig[:, None]           # numpy compares across units
        out["known"] = np.stack([np.where(published, df[c].to_numpy(float)[all_rows], np.nan) for c in DA],
                                axis=1)
    if "cal" in arrays:
        out["cal"] = np.stack([df[c].to_numpy(float)[all_rows] for c in CAL], axis=1)
    if controls:
        h_steps = L - off
        tg = pos + h_steps
        price = df["afrr_up_price"].to_numpy(float)
        thr = threshold_series(df["afrr_up_price"].astype(float)).to_numpy()
        ic = pos + 2 * DAY
        da2 = df["de_wind_onshore_da"].to_numpy(float)
        out["ctrl_a_target_price"] = price[tg]
        out["ctrl_b_price_ending_T"] = price[pos - 1]
        out["ctrl_b_rt_price_ending_T15"] = price[pos]
        out["ctrl_c_da_unpublished_day"] = np.where(ic < len(df), da2[np.minimum(ic, len(df) - 1)], np.nan)
        out["ctrl_d_label_threshold"] = thr[tg]
    return out


def window_truth(df, origins, L, variant="standard", shift=0):
    """True prices of the prediction window a+1+shift .. a+L+shift, (n, L): the mock
    forecast of the step-indexing check."""
    pos = df.index.get_indexer(pd.DatetimeIndex(origins))
    pa = pos - VARIANTS[variant]
    return df["afrr_up_price"].to_numpy(float)[_rows(pa + 1 + shift, L)]
