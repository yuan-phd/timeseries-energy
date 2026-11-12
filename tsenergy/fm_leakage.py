"""Leakage check of the foundation-model inputs (ANALYSIS_PLAN.md section 2), same sample
and masking as the XGBoost check (tsenergy/leakage.py): for every sampled origin T, the
input arrays built from a slice in which every value not available at T is masked must
equal the arrays built from the full data element by element (NaN == NaN); every negative
control must change at >= 1 origin. No model is called.

Checked: target, past, known, cal at 1 h and 24 h (standard; together they cover the
configurations none, past_only and known_future) and target at 1 h under the real-time
variant (the only real-time configuration is none)."""
import json
import time

import numpy as np
import pandas as pd

from . import config as C
from .fm_inputs import CONTROLS, CONTROLS_BY_VARIANT, build_fm, pred_len
from .leakage import AFTER, BEFORE, availability_for, sample_origins

CHECKS = [("1h", "standard", ["target", "past", "known", "cal"]),
          ("24h", "standard", ["target", "past", "known", "cal"]),
          ("1h", "realtime", ["target"])]


def _same(a, b):
    return bool(np.array_equal(a, b, equal_nan=True))


def check(df, av, log=print):
    report = {"sample": {}, "results": {}, "pass": True}
    for h_name, variant, arrays in CHECKS:
        t0 = time.time()
        T, days_used = sample_origins(h_name)
        key = f"{h_name}_{variant}"
        report["sample"][key] = {"n_origins": len(T), "days": days_used}
        L = pred_len(h_name, variant)
        full = build_fm(df, T, L, variant, controls=True, arrays=arrays)
        avv = availability_for(av, variant)
        changed = {k: 0 for k in full}
        n_values = {k: int(np.prod(v.shape[1:])) if v.ndim > 1 else 1 for k, v in full.items()}
        for i, t in enumerate(T):
            sl = slice(max(df.index[0], t - BEFORE), t + AFTER)
            d = df.loc[sl]
            masked = d.where(avv.loc[sl][d.columns] <= t)
            one = build_fm(masked, [t], L, variant, controls=True, arrays=arrays)
            for k in full:
                if not _same(one[k][0], full[k][i]):
                    changed[k] += 1
        res = {}
        for k in arrays:
            res[k] = {"kind": "input", "values_per_origin": n_values[k], "n_changed": changed[k],
                      "pass": changed[k] == 0}
        for c in CONTROLS:
            if c in CONTROLS_BY_VARIANT[variant]:
                res[c] = {"kind": "negative_control", "n_changed": changed[c], "flagged": changed[c] > 0,
                          "pass": changed[c] > 0}
            else:
                res[c] = {"kind": "control_not_applicable", "n_changed": changed[c]}
        ok = all(v["pass"] for v in res.values() if "pass" in v)
        report["results"][key] = {"pass": ok, "n_origins": len(T), "prediction_length": L, "arrays": res}
        report["pass"] &= ok
        bad = [c for c, v in res.items() if v.get("pass") is False]
        log(f"fm leakage {h_name} {variant}: {len(T)} origins, pass={ok}, failing={bad}, {time.time() - t0:.0f}s")
    return report


def run(df, av, out=None, log=print):
    out = out or C.RESULTS / "fm_leakage_check.json"
    rep = check(df, av, log=log)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    from .task import load
    df, av = load()
    rep = run(df, av)
    print("PASS" if rep["pass"] else "FAIL")
