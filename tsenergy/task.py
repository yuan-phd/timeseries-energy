"""Task definition (ANALYSIS_PLAN.md sections 3 and 4): origins, horizons, spike
thresholds, labels, periods, strata."""
import numpy as np
import pandas as pd

from . import config as C
from .availability import published_24h

STEP = pd.Timedelta(C.FREQ)
HORIZONS = {"1h": 4, "24h": 96}  # steps of 15 minutes, absolute time
# Steps from origin T back to the last available target interval a:
# standard: a = T - 1 h 15 min; real-time sensitivity (8.1): a = T - 15 min (interval ending at T).
VARIANTS = {"standard": 5, "realtime": 1}
WINDOW = 8640  # 90 days of 15-minute intervals
THR_Q = 0.9


def load():
    return pd.read_parquet(C.DATASET), pd.read_parquet(C.AVAILABILITY)


def threshold_series(price):
    """thr[t] = 90th percentile (linear interpolation) of the 8,640 values with start in
    [t - 90 d, t). NaN if any of them is missing or the history is too short.
    The rolling quantile is computed per window (no running sums), so the value does not
    depend on where the series starts."""
    r = price.rolling(WINDOW, min_periods=WINDOW).quantile(THR_Q, interpolation="linear")
    return r.shift(1)


def period_of(target):
    t = pd.DatetimeIndex(target)
    out = np.full(len(t), "", dtype=object)
    for name, (a, b) in C.PERIODS.items():
        out[(t >= a) & (t < b)] = name
    return out


def origins(h_name):
    """Full-hour origins whose target (T + h) lies in train, test A or test B."""
    t0, t1 = C.PERIODS["train"][0], C.PERIODS["test_b"][1]
    targets = pd.date_range(t0, t1 - STEP, freq="1h", tz="UTC")
    return targets - HORIZONS[h_name] * STEP


def stratum(orig, h_name):
    if h_name != "24h":
        return np.full(len(orig), "all", dtype=object)
    pub = published_24h(orig, HORIZONS[h_name])
    return np.where(pub, "published", "not_published").astype(object)


def task_frame(df, h_name, variant="standard", thr=None):
    """One row per origin: origin, target_start, period, stratum, y, label, gap,
    threshold known at T (thr_known) and the label threshold (thr_label)."""
    if thr is None:
        thr = threshold_series(df["afrr_up_price"]).to_numpy()
    T = origins(h_name)
    h = HORIZONS[h_name]
    pos = df.index.get_indexer(T)
    assert (pos >= 0).all()
    tg = pos + h
    pa = pos - VARIANTS[variant]
    price = df["afrr_up_price"].to_numpy(float)
    out = pd.DataFrame({
        "origin": T,
        "horizon": h_name,
        "target_start": df.index[tg],
        "period": period_of(df.index[tg]),
        "stratum": stratum(T, h_name),
        "y": price[tg],
        "thr_label": thr[tg],
        "thr_known": thr[pa + 1],
        "gap": df["afrr_up_gap"].to_numpy()[tg].astype(int),
    })
    assert out["thr_label"].notna().all() and out["thr_known"].notna().all()
    out["label"] = (out["y"] > out["thr_label"]).astype(int)
    return out
