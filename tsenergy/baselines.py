"""Baselines (ANALYSIS_PLAN.md section 6): climatology by local hour of day,
persistence, seasonal persistence. All return 21 quantiles per origin."""
import numpy as np

from . import config as C
from .metrics import LEVELS

NAMES = ["climatology", "persistence", "seasonal_persistence"]


def climatology_table(df):
    """21 empirical quantiles (linear) of training-period target prices over full-hour
    intervals, per local hour (cal_hour = local hour of the interval start)."""
    a, b = C.PERIODS["train"]
    d = df[(df.index >= a) & (df.index < b) & (df.index.minute == 0)]
    tab = np.full((24, len(LEVELS)), np.nan)
    for hr, g in d.groupby("cal_hour"):
        tab[int(hr)] = np.quantile(g["afrr_up_price"].to_numpy(float), LEVELS, method="linear")
    assert not np.isnan(tab).any()
    return tab


def predict(name, feats, table=None):
    n = len(feats)
    if name == "climatology":
        return table[feats["cal_hour_target"].to_numpy().astype(int)]
    if name == "persistence":
        return np.repeat(feats["price_lag0"].to_numpy(float)[:, None], len(LEVELS), axis=1)
    if name == "seasonal_persistence":
        return np.repeat(feats["price_seasonal"].to_numpy(float)[:, None], len(LEVELS), axis=1)
    raise ValueError(name)
