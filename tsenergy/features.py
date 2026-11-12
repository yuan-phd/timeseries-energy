"""Model inputs at origin T (ANALYSIS_PLAN.md sections 5 and 6).

`build(df, origins, h_steps, variant)` works on the full dataset or on any contiguous
slice of it with enough history (the leakage check passes masked slices). Every
statistic is computed from explicit windows ending at the last available interval a,
so a value depends only on the rows it reads.
"""
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .availability import da_publication
from .task import VARIANTS, WINDOW, threshold_series

# Past observations: column -> native step (15-minute slots per native interval)
PAST = {"de_ws_error": 1, "net_flow_de": 1, "net_flow_fr": 4, "net_flow_it": 4,
        "ch_load_fc": 4, "de_load_fc": 1}
DA = ["de_wind_onshore_da", "de_wind_offshore_da", "de_solar_da"]
CAL = ["cal_hour", "cal_weekday", "cal_month", "cal_holiday"]
LAGS = (0, 1, 2, 3, 96, 672)
ROLL = (4, 16, 96, 672)
SHARE = (96, 672)
DAY = 96

PRICE_F = ([f"price_lag{L}" for L in LAGS] + ["price_seasonal"]
           + [f"price_{s}{n}" for n in ROLL for s in ("mean", "std", "max")]
           + [f"gap_share{n}" for n in SHARE] + [f"above_share{n}" for n in SHARE]
           + ["threshold_known"])
PAST_F = [f"{c}_{s}" for c in PAST for s in ("last", "mean4", "mean16", "diff")]
KNOWN_F = [f"{c}_target" for c in DA] + ["da_sum_target"] + [f"{c}_target" for c in CAL]
FEATURE_SETS = {
    "price": PRICE_F,
    "price_past": PRICE_F + PAST_F,
    "price_known": PRICE_F + KNOWN_F,
    "all": PRICE_F + PAST_F + KNOWN_F,
}
# Baseline inputs (the climatology table itself is a parameter fitted on training data)
BASELINE_INPUTS = {
    "climatology": ["cal_hour_target", "threshold_known"],
    "persistence": ["price_lag0", "threshold_known"],
    "seasonal_persistence": ["price_seasonal", "threshold_known"],
}
# Negative controls (section 2). ctrl_b applies to the standard variant; under the
# real-time variant the interval ending at T is a legitimate input and the control is the
# next interval (ending at T + 15 min), ctrl_b_rt.
CONTROLS = ["ctrl_a_target_price", "ctrl_b_price_ending_T", "ctrl_b_rt_price_ending_T15",
            "ctrl_c_da_unpublished_day", "ctrl_d_label_threshold"]
CONTROLS_BY_VARIANT = {
    "standard": ["ctrl_a_target_price", "ctrl_b_price_ending_T", "ctrl_c_da_unpublished_day",
                 "ctrl_d_label_threshold"],
    "realtime": ["ctrl_a_target_price", "ctrl_b_rt_price_ending_T15", "ctrl_c_da_unpublished_day",
                 "ctrl_d_label_threshold"],
}


def seasonal_k(h_steps, off):
    """Smallest k >= 1 such that the interval target - k days starts at or before a."""
    k = 1
    while h_steps - DAY * k > -off:
        k += 1
    return k


def _windows(x, pa, n):
    return sliding_window_view(x, n)[pa - n + 1]


def build(df, origins, h_steps, variant="standard", controls=False):
    off = VARIANTS[variant]
    origins = pd.DatetimeIndex(origins)
    pos = df.index.get_indexer(origins)
    if (pos < 0).any():
        raise ValueError("origin not on the grid slice")
    pa = pos - off
    tg = pos + h_steps
    if (pa - max(LAGS) < 0).any() or (pa + 1 - WINDOW < 0).any():
        raise ValueError("not enough history in the slice")
    if (tg >= len(df)).any():
        raise ValueError("slice ends too early")

    price = df["afrr_up_price"].to_numpy(float)
    gap = df["afrr_up_gap"].to_numpy(float)
    thr = threshold_series(df["afrr_up_price"].astype(float)).to_numpy()
    thr_known = thr[pa + 1]

    F = {}
    for L in LAGS:
        F[f"price_lag{L}"] = price[pa - L]
    F["price_seasonal"] = price[tg - DAY * seasonal_k(h_steps, off)]
    for n in ROLL:
        W = _windows(price, pa, n)
        F[f"price_mean{n}"] = W.mean(1)
        F[f"price_std{n}"] = W.std(1, ddof=1)
        F[f"price_max{n}"] = W.max(1)
    for n in SHARE:
        F[f"gap_share{n}"] = _windows(gap, pa, n).mean(1)
        W = _windows(price, pa, n)
        share = (W > thr_known[:, None]).mean(1)
        F[f"above_share{n}"] = np.where(np.isnan(W).any(1) | np.isnan(thr_known), np.nan, share)
    F["threshold_known"] = thr_known

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN means
        for c, k in PAST.items():
            x = df[c].to_numpy(float)
            F[f"{c}_last"] = x[pa]
            for n in (4, 16):
                M = np.stack([x[pa - k * j] for j in range(n)], axis=1)
                F[f"{c}_mean{n}"] = np.nanmean(M, axis=1)
            F[f"{c}_diff"] = x[pa] - x[pa - k]

    published = np.asarray(da_publication(df.index[tg]) <= origins)
    da = []
    for c in DA:
        v = np.where(published, df[c].to_numpy(float)[tg], np.nan)
        F[f"{c}_target"] = v
        da.append(v)
    F["da_sum_target"] = np.sum(da, axis=0)  # NaN if any component is missing
    for c in CAL:
        F[f"{c}_target"] = df[c].to_numpy(float)[tg]

    if controls:
        F["ctrl_a_target_price"] = price[tg]
        F["ctrl_b_price_ending_T"] = price[pos - 1]
        F["ctrl_b_rt_price_ending_T15"] = price[pos]
        ic = pos + 2 * DAY  # delivery day after tomorrow: never published at T (NaN past the grid)
        da2 = df["de_wind_onshore_da"].to_numpy(float)
        F["ctrl_c_da_unpublished_day"] = np.where(ic < len(df), da2[np.minimum(ic, len(df) - 1)], np.nan)
        F["ctrl_d_label_threshold"] = thr[tg]

    return pd.DataFrame(F, index=origins)
