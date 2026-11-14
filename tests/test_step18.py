"""Step 18 on synthetic data: overall within-family contrasts (stratum all), selection of the
requested contrasts and metrics, both block sizes, and the step-17 reproduction check.
No foundation-model output is read."""
import numpy as np
import pandas as pd

from tsenergy import evaluate as E
from tsenergy import step18 as S
from tests.test_step17 import _preds

MODS = {("climatology", "-"): 80, ("xgb_tuned", "all"): 30, ("xgb_default", "all"): 35,
        ("timestral209m", "none"): 60, ("timestral209m", "past_only"): 55, ("timestral209m", "known_future"): 45,
        ("chronos2", "none"): 60, ("chronos2", "past_only"): 50, ("chronos2", "known_future"): 40,
        ("timestral28m", "none"): 65, ("timestral28m", "known_future"): 50}


def _both_periods():
    a = _preds(MODS)
    b = _preds(MODS, seed=1)
    for c in ("origin", "target_start"):
        b[c] = b[c] + pd.Timedelta("400D")
    return pd.concat([a, b.assign(period="test_b")], ignore_index=True)


def _run(monkeypatch):
    monkeypatch.setattr(E, "N_BOOT", 20)
    return S.contrasts(_both_periods())


def test_contrasts_selection_and_point(monkeypatch):
    d = _run(monkeypatch)
    assert set(d["stratum"]) == {"all"} and set(d["block"]) == {"1d", "7d"}
    assert set(d["metric"]) == {m for m, _ in S.METRICS}
    got = set(zip(d["model"], d["config"], d["minus"]))
    assert got == {(m, c, f"{m}/none") for m, c in S.CONTRASTS}
    assert set(d["period"]) == {"test_a", "test_b"}
    assert len(d) == 2 * len(S.CONTRASTS) * len(S.METRICS) * 2
    # estimate equals the difference of point metrics; same estimate for both block sizes
    w = S.wide(d)
    w = w[w.period == "test_a"]
    assert np.allclose(w["estimate_1d"], w["estimate_7d"])
    P = _preds(MODS)
    key = {"horizon": "1h", "variant": "standard", "period": "test_a", "stratum": "all", "subset": "all"}
    r, _ = E._eval_group(key, P, P["target_start"].min().normalize())
    pt = pd.DataFrame(r)
    pt = pt[pt.block == "1d"].set_index(["model", "config", "metric"])["estimate"]
    for _, x in w.iterrows():
        assert np.isclose(x.estimate_1d, pt[x.model, x.config, x.metric] - pt[x.model, "none", x.metric])


def test_check_step17(monkeypatch):
    d = _run(monkeypatch)
    extra = d.assign(stratum="published")  # other strata in the step-17 file are ignored
    assert S.check_step17(d, pd.concat([d, extra]))["pass"]
    bad = d.copy()
    bad.loc[0, "ci_lo"] += 1e-9
    assert not S.check_step17(d, bad)["pass"]
    assert not S.check_step17(d, d.iloc[1:])["pass"]
