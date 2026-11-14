"""Step 17 additions on synthetic data: extra references and within-family contrasts in the
paired bootstrap, the exploratory difference-in-differences, significance against both
references. No foundation-model output is read."""
import numpy as np
import pandas as pd

from tsenergy import evaluate as E
from tsenergy import metrics as M
from tsenergy import step17 as S


def _preds(models, horizon="1h", n_days=8, seed=0, stratum=None):
    rng = np.random.default_rng(seed)
    T = pd.date_range("2025-03-01", periods=n_days * 24, freq="1h", tz="UTC")
    y = rng.gamma(2, 50, len(T))
    thr = np.full(len(T), 150.0)
    st = stratum(T) if stratum else "all"
    base = pd.DataFrame({"origin": T, "horizon": horizon, "target_start": T + pd.Timedelta(horizon),
                         "period": "test_a", "stratum": st, "y": y, "label": (y > thr).astype(int),
                         "gap": 0, "thr_known": thr})
    out = []
    for (m, c), s in models.items():
        noise = s(T) if callable(s) else s
        Q = y[:, None] + rng.normal(0, 1, (len(T), 1)) * noise[:, None] if np.ndim(noise) else \
            y[:, None] + rng.normal(0, noise, (len(T), 1))
        Q = Q + np.linspace(-2, 2, 21)[None] * (np.mean(noise) if np.ndim(noise) else noise)
        out.append(M.make_predictions(base, Q, m, c))
    return pd.concat(out, ignore_index=True)


STD = {("climatology", "-"): 80, ("xgb_tuned", "all"): 30, ("xgb_default", "all"): 35,
       ("chronos2", "none"): 60, ("chronos2", "known_future"): 45}


def test_default_refs_unchanged_and_extra_refs(monkeypatch):
    monkeypatch.setattr(E, "N_BOOT", 20)
    P = _preds(STD)
    key = {"horizon": "1h", "variant": "standard", "period": "test_a", "stratum": "all", "subset": "all"}
    p0 = P["target_start"].min().normalize()
    r0, d0 = E._eval_group(key, P, p0)
    r1, d1 = E._eval_group(key, P, p0, [S.TUNED, S.DEFAULT], [(("chronos2", "known_future"), ("chronos2", "none"))])
    d0, d1 = pd.DataFrame(d0), pd.DataFrame(d1)
    assert pd.DataFrame(r0).equals(pd.DataFrame(r1))
    pd.testing.assert_frame_equal(d0.reset_index(drop=True),
                                  d1[d1["minus"] == "xgb_tuned/all"].reset_index(drop=True))
    assert set(d1["minus"]) == {"xgb_tuned/all", "xgb_default/all", "chronos2/none"}
    # contrast estimate = point difference; tuned-minus-default and default-minus-tuned are opposite
    r = pd.DataFrame(r1)
    pt = r[(r.block == "1d") & (r.metric == "crps")].set_index(["model", "config"])["estimate"]
    c = d1[(d1.minus == "chronos2/none") & (d1.metric == "crps") & (d1.block == "1d")].iloc[0]
    assert np.isclose(c.estimate, pt["chronos2", "known_future"] - pt["chronos2", "none"])
    a = d1[(d1.minus == "xgb_default/all") & (d1.model == "xgb_tuned") & (d1.metric == "crps")]
    b = d1[(d1.minus == "xgb_tuned/all") & (d1.model == "xgb_default") & (d1.metric == "crps")]
    assert np.allclose(a["estimate"].to_numpy(), -b["estimate"].to_numpy())


def test_did_zero_when_configs_identical_and_isolates_stratum(monkeypatch):
    monkeypatch.setattr(E, "N_BOOT", 30)
    pub = lambda T: np.where(T.hour >= 18, "published", "not_published")  # noqa: E731
    mods = {(m, c): 40 for m in S.DID_MODELS for c in ("none", "known_future")}
    P = _preds(mods, horizon="24h", stratum=pub)
    # identical none and known_future -> every difference and the DiD are 0 with CI [0, 0]
    for m in S.DID_MODELS:
        kf = P[(P.model == m) & (P.config == "none")].assign(config="known_future")
        P = pd.concat([P[~((P.model == m) & (P.config == "known_future"))], kf], ignore_index=True)
    rows = pd.DataFrame(S._did_group(P, P["target_start"].min().normalize(), S.DID_MODELS, ["pr_auc", "crps"]))
    assert len(rows) == len(S.DID_MODELS) * 2 * len(E.BLOCKS)
    assert np.allclose(rows[["did", "did_ci_lo", "did_ci_hi"]].to_numpy(), 0)
    # known_future better only in the published stratum: DiD equals the published difference
    m = "chronos2"
    g = P[(P.model == m) & (P.config == "none")].copy()
    sel = (g["stratum"] == "published").to_numpy()
    g.loc[sel, M.QCOLS] = np.sort(g.loc[sel, M.QCOLS].to_numpy() * 0 + g.loc[sel, ["y"]].to_numpy(), axis=1)
    g["config"] = "known_future"
    P2 = pd.concat([P[~((P.model == m) & (P.config == "known_future"))], g], ignore_index=True)
    r = pd.DataFrame(S._did_group(P2, P2["target_start"].min().normalize(), [m], ["crps"]))
    assert np.allclose(r["kf_minus_none_not_published"], 0) and (r["kf_minus_none_published"] < 0).all()
    assert np.allclose(r["did"], r["kf_minus_none_published"])


def test_sig_both():
    k = {"horizon": "1h", "period": "test_a", "stratum": "all", "block": "1d", "metric": "crps", "holm_member": True}
    t = pd.DataFrame([{**k, "model": "a", "config": "none", "estimate": 1, "p_holm": 0.01},
                      {**k, "model": "b", "config": "none", "estimate": 1, "p_holm": 0.20}])
    d = t.assign(p_holm=[0.03, 0.04])
    w = S.sig_both(t, d).set_index("model")
    assert w.loc["a", "sig_both"] and not w.loc["b", "sig_both"]
    assert not w.loc["b", "sig_tuned"] and w.loc["b", "sig_default"]
