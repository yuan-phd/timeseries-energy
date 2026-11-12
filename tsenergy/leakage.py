"""Leakage check (ANALYSIS_PLAN.md section 2).

For every sampled origin T: take a slice of the data, mask every value whose
availability time is > T, rebuild the inputs from the masked slice and compare them
exactly (NaN == NaN) with the inputs built from the full, unmasked dataset. Real inputs
must be unchanged at every origin; every negative control must change at >= 1 origin.

Sample: all origins of 14 local days per period (train, test A, test B), including every
clock-change day in the period, plus 2,000 random origins (seed 0).
"""
import json
import time

import numpy as np
import pandas as pd

from . import config as C
from .availability import RULES
from .features import BASELINE_INPUTS, CONTROLS, CONTROLS_BY_VARIANT, FEATURE_SETS, build
from .task import HORIZONS, origins, period_of

DAYS_PER_PERIOD = 14
N_RANDOM = 2000
CHECKS = [("1h", "standard"), ("24h", "standard"), ("1h", "realtime")]
BEFORE = pd.Timedelta("91D") + pd.Timedelta("2h")
AFTER = pd.Timedelta("2D") + pd.Timedelta("2h")


def clock_change_days(start, end):
    days = pd.date_range(start.tz_convert(C.LOCAL_TZ).normalize().tz_localize(None),
                         end.tz_convert(C.LOCAL_TZ).normalize().tz_localize(None), freq="D")
    out = []
    for d in days:
        a = d.tz_localize(C.LOCAL_TZ)
        b = (d + pd.Timedelta("1D")).tz_localize(C.LOCAL_TZ)
        if (b - a) != pd.Timedelta("1D"):
            out.append(d.date())
    return out


def sample_origins(h_name, seed=0):
    T = origins(h_name)
    per = period_of(T + HORIZONS[h_name] * pd.Timedelta(C.FREQ))
    local_day = np.array(T.tz_convert(C.LOCAL_TZ).date)
    rng = np.random.default_rng(seed)
    chosen = np.zeros(len(T), bool)
    days_used = {}
    for p in C.PERIODS:
        m = per == p
        days = sorted(set(local_day[m]))
        cc = [d for d in clock_change_days(*C.PERIODS[p]) if d in set(days)]
        rest = [d for d in days if d not in set(cc)]
        extra = list(rng.choice(np.array(rest, dtype=object), DAYS_PER_PERIOD - len(cc), replace=False))
        sel = sorted(cc + extra)
        days_used[p] = {"clock_change": [str(d) for d in cc], "all": [str(d) for d in sel]}
        chosen |= m & np.isin(local_day, np.array(sel, dtype=object))
    rand = rng.choice(len(T), N_RANDOM, replace=False)
    chosen[rand] = True
    return T[chosen], days_used


def availability_for(av, variant):
    """Real-time variant (8.1): prices and past observations available at the end of their
    (native) interval, i.e. 1 h earlier than under the standard rule."""
    if variant == "standard":
        return av
    av = av.copy()
    for col, (rule, _r, _s) in RULES.items():
        if rule == "end+1h":
            av[col] = av[col] - pd.Timedelta("1h")
    return av


def check(df, av, log=print):
    report = {"sample": {}, "results": {}, "pass": True}
    all_inputs = sorted(set(sum(FEATURE_SETS.values(), [])) | set(sum(BASELINE_INPUTS.values(), [])))
    for h_name, variant in CHECKS:
        t0 = time.time()
        T, days_used = sample_origins(h_name)
        report["sample"][f"{h_name}_{variant}"] = {"n_origins": len(T), "days": days_used}
        h = HORIZONS[h_name]
        full = build(df, T, h, variant, controls=True)
        avv = availability_for(av, variant)
        changed = pd.Series(0, index=full.columns)
        for t in T:
            sl = slice(max(df.index[0], t - BEFORE), t + AFTER)
            d = df.loc[sl]
            masked = d.where(avv.loc[sl][d.columns] <= t)
            one = build(masked, [t], h, variant, controls=True).iloc[0]
            ref = full.loc[t]
            same = (one == ref) | (one.isna() & ref.isna())
            changed += (~same).astype(int)
        res = {}
        for c in all_inputs:
            res[c] = {"kind": "input", "n_changed": int(changed[c]), "pass": bool(changed[c] == 0)}
        for c in CONTROLS:
            if c in CONTROLS_BY_VARIANT[variant]:
                res[c] = {"kind": "negative_control", "n_changed": int(changed[c]),
                          "flagged": bool(changed[c] > 0), "pass": bool(changed[c] > 0)}
            else:
                res[c] = {"kind": "control_not_applicable", "n_changed": int(changed[c])}
        ok = all(v["pass"] for v in res.values() if "pass" in v)
        report["results"][f"{h_name}_{variant}"] = {"pass": ok, "n_origins": len(T), "columns": res}
        report["pass"] &= ok
        bad = [c for c, v in res.items() if v.get("pass") is False]
        log(f"leakage {h_name} {variant}: {len(T)} origins, pass={ok}, failing={bad}, "
            f"{time.time() - t0:.0f}s")
    return report


def run(df, av, out=None, log=print):
    out = out or C.RESULTS / "leakage_check.json"
    rep = check(df, av, log=log)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str))
    return rep
