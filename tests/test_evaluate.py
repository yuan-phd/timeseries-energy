"""Evaluation extensions for the joint evaluation: real-time reference (plan 8.1), Holm
families (DEVIATIONS.md entry 11), runtime columns (entry 12). Synthetic data, plus one
check on the step-15 predictions (skipped when they are absent). No foundation-model output
is read."""
import json

import numpy as np
import pandas as pd
import pytest

from tsenergy import config as C
from tsenergy import evaluate as E
from tsenergy import final_eval as F
from tsenergy import metrics as M

FM_STD = [("timestral209m", c) for c in ("none", "past_only", "known_future")] + \
         [("timestral28m", c) for c in ("none", "known_future")] + \
         [("chronos2", c) for c in ("none", "past_only", "known_future")] + [("timesfm25", "none")]
FM_RT = [(m, "none_realtime") for m in ("timestral209m", "timestral28m", "chronos2", "timesfm25")]


def _diffs(rng, include_fm_std=FM_STD):
    rows = []
    key = {"horizon": "1h", "period": "test_a", "stratum": "all", "subset": "all", "block": "1d"}
    for met in ("pr_auc", "crps"):
        for m, c in list(include_fm_std) + [("xgb_default", "all"), ("persistence", "-")]:
            rows.append({**key, "variant": "standard", "model": m, "config": c, "metric": met,
                         "p_boot": rng.uniform()})
        for m, c in FM_RT + [("climatology", "-")]:
            rows.append({**key, "variant": "realtime", "model": m, "config": c, "metric": met,
                         "p_boot": rng.uniform()})
    return pd.DataFrame(rows)


def test_fm_count_matches_entry_11():
    assert len(FM_STD) == E.HOLM_FAMILY["standard"] and len(FM_RT) == E.HOLM_FAMILY["realtime"]


def test_holm_families():
    d = E.add_holm(_diffs(np.random.default_rng(0)))
    for (var, met), g in d[d["holm_member"]].groupby(["variant", "metric"]):
        assert len(g) == E.HOLM_FAMILY[var] and g["family_complete"].all()
        assert np.allclose(g["p_holm"], M.holm(g["p_boot"].to_numpy()))
        assert (g["p_holm"] >= g["p_boot"] - 1e-12).all()
    other = d[~d["holm_member"]]
    assert set(other["model"]) == {"xgb_default", "persistence", "climatology"}
    assert other["p_holm"].isna().all()
    # realtime configurations never enter the standard family and vice versa
    assert not d[(d["variant"] == "standard") & d["config"].str.endswith("_realtime")]["holm_member"].any()
    assert not d[(d["variant"] == "realtime") & ~d["config"].str.endswith("_realtime")]["holm_member"].any()


def test_planned_members_match_config():
    assert set(E.HOLM_MEMBERS["standard"]) == set(FM_STD) and set(E.HOLM_MEMBERS["realtime"]) == set(FM_RT)


def test_holm_missing_member_counts_as_p1():
    rng = np.random.default_rng(1)
    full = E.add_holm(_diffs(rng))
    d = full.drop(columns=["holm_member", "p_holm", "n_family", "n_present", "family_complete"])
    missing = ("timesfm25", "none")
    part = E.add_holm(d[~((d["model"] == missing[0]) & (d["config"] == missing[1]))])
    for met, g in part[part["holm_member"] & (part["variant"] == "standard")].groupby("metric"):
        assert (g["n_family"] == 9).all() and (g["n_present"] == 8).all() and not g["family_complete"].any()
        expect = M.holm(np.concatenate([g["p_boot"].to_numpy(), [1.0]]))[:8]
        assert np.allclose(g["p_holm"], expect)
        # with m = 9 the smallest p is multiplied by 9, not 8
        i = g["p_boot"].idxmin()
        assert np.isclose(g.loc[i, "p_holm"], min(1.0, 9 * g.loc[i, "p_boot"]))
    # a real-time family with two members missing
    rt = d[~d["config"].isin(["none_realtime"]) | d["model"].isin(["chronos2", "timesfm25"])]
    g = E.add_holm(rt)
    g = g[g["holm_member"] & (g["variant"] == "realtime")]
    assert (g["n_family"] == 4).all() and (g["n_present"] == 2).all() and not g["family_complete"].any()
    for _, gm in g.groupby("metric"):
        assert np.allclose(gm["p_holm"], M.holm(np.r_[gm["p_boot"].to_numpy(), 1.0, 1.0])[:2])
    # the complete family is flagged complete
    assert full[full["holm_member"]]["family_complete"].all()


def _synthetic_preds(n_days=6, seed=0):
    rng = np.random.default_rng(seed)
    T = pd.date_range("2025-03-01", periods=n_days * 24, freq="1h", tz="UTC")
    y = rng.gamma(2, 50, len(T))
    thr = np.full(len(T), 150.0)
    base = pd.DataFrame({"origin": T, "horizon": "1h", "target_start": T + pd.Timedelta("1h"),
                         "period": "test_a", "stratum": "all", "y": y, "label": (y > thr).astype(int),
                         "gap": 0, "thr_known": thr})
    out = []
    for m, c, s in [("climatology", "realtime_reference", 80), ("xgb_tuned", "all_realtime", 30),
                    ("timesfm25", "none_realtime", 60), ("chronos2", "none_realtime", 40)]:
        Q = y[:, None] + rng.normal(0, s, (len(T), 1)) + np.linspace(-2, 2, 21)[None] * s
        out.append(M.make_predictions(base, Q, m, c))
    return pd.concat(out, ignore_index=True)


def test_realtime_reference_and_diffs(monkeypatch):
    monkeypatch.setattr(E, "N_BOOT", 20)
    P = _synthetic_preds()
    key = {"horizon": "1h", "variant": "realtime", "period": "test_a", "stratum": "all", "subset": "all"}
    rows, diffs = E._eval_group(key, P, P["target_start"].min().normalize())
    d = pd.DataFrame(diffs)
    assert set(d["minus"]) == {"xgb_tuned/all_realtime"}
    assert set(zip(d["model"], d["config"])) == {("timesfm25", "none_realtime"), ("chronos2", "none_realtime")}
    models, y, label, _ = E._align(P)
    ref = models[("climatology", "realtime_reference")][0]
    pa = M.point_metrics(y, label, models[("chronos2", "none_realtime")][1], models[("chronos2", "none_realtime")][0], ref)
    pb = M.point_metrics(y, label, models[("xgb_tuned", "all_realtime")][1], models[("xgb_tuned", "all_realtime")][0], ref)
    r = d[(d["model"] == "chronos2") & (d["metric"] == "crps") & (d["block"] == "1d")].iloc[0]
    assert np.isclose(r["estimate"], pa["crps"] - pb["crps"])
    assert ("climatology", "realtime_reference") not in set(zip(pd.DataFrame(rows)["model"], pd.DataFrame(rows)["config"]))


def test_runtime_columns():
    rep = {"units": {
        "timesfm25__none": {"pass": True, "runtime": {"cpu_s_per_forecast": 0.5, "wall_s_per_forecast": 0.1,
                                                      "peak_rss_mb": 900.0, "threads": 8, "batch_size": 16,
                                                      "n_forecasts": 30624}},
        "chronos2__none_realtime": {"pass": True, "runtime": {"cpu_s_per_forecast": 0.2, "wall_s_per_forecast": 0.05,
                                                              "peak_rss_mb": 700.0, "threads": 8, "batch_size": 1,
                                                              "n_forecasts": 15312}},
        "chronos2__past_only": {"pass": False, "error": "no output"}}}
    rt = E.fm_runtime([rep])
    assert set(rt) == {f"timesfm25|none|{h}|{p}" for h in ("1h", "24h") for p in E.TEST_PERIODS} | \
        {f"chronos2|none_realtime|1h|{p}" for p in E.TEST_PERIODS}
    xr = E.xgb_wall({"xgb_tuned|all|1h|test_a": {"cpu_s_per_forecast": 1e-4, "wall_s_total": 3.0,
                                                 "n_forecasts": 15000, "peak_rss_mb": 300.0},
                     "persistence|-|1h|test_a": {"cpu_s_per_forecast": 1e-7, "peak_rss_mb": None}})
    assert np.isclose(xr["xgb_tuned|all|1h|test_a"]["wall_s_per_forecast"], 2e-4)
    assert xr["xgb_tuned|all|1h|test_a"]["threads"] == 1 and "threads" not in xr["persistence|-|1h|test_a"]
    rows = pd.DataFrame([{"horizon": "1h", "variant": "realtime", "period": "test_a", "stratum": "all",
                          "subset": "all", "block": "1d", "model": "chronos2", "config": "none_realtime",
                          "metric": met, "estimate": 0.1, "ci_lo": 0.0, "ci_hi": 0.2, "n": 10, "n_spikes": 1,
                          "base_rate": 0.1} for met, _ in E.MAIN])
    t = E.main_table(rows, {**xr, **rt})
    assert t.loc[0, "cpu_s_per_forecast"] == 0.2 and t.loc[0, "threads"] == 8
    assert t.loc[0, "wall_s_per_forecast"] == 0.05 and t.loc[0, "peak_rss_mb"] == 700.0


def test_final_eval_refuses_incomplete(tmp_path):
    ok = {"units": {"timesfm25__none": {"pass": True}}}
    (tmp_path / "fm_batch1_sanity.json").write_text(json.dumps(ok))
    _, problems = F.sanity_reports(tmp_path)
    assert problems == ["batch 2: no sanity report"]
    (tmp_path / "fm_batch2_sanity.json").write_text(json.dumps({"units": {"x__none": {"pass": False}}}))
    (tmp_path / "fm_batch1_abort.json").write_text("{}")
    _, problems = F.sanity_reports(tmp_path)
    assert len(problems) == 2 and "aborted" in problems[0] and "x__none" in problems[1]
    with pytest.raises(SystemExit):
        F.run(results=tmp_path, log=lambda m: None)


def test_final_eval_accepts_resolved_abort(tmp_path):
    ok = {"units": {"timesfm25__none": {"pass": True}}}
    for b in (1, 2):
        (tmp_path / f"fm_batch{b}_sanity.json").write_text(json.dumps(ok))
    (tmp_path / "fm_batch1_abort_resolved.json").write_text(json.dumps({"aborted": True}))
    _, problems = F.sanity_reports(tmp_path)
    assert problems == ["batch 1: fm_batch1_abort_resolved.json has no resolution note"]
    (tmp_path / "fm_batch1_abort_resolved.json").write_text(json.dumps({"aborted": True, "resolution": "x"}))
    _, problems = F.sanity_reports(tmp_path)
    assert problems == []


@pytest.mark.skipif(not (C.PREDICTIONS / "step15_predictions.parquet").exists(), reason="step-15 predictions absent")
def test_realtime_reference_on_step15(monkeypatch):
    """Step-15 real-time group: re-tuned real-time XGBoost is the reference; a stand-in for a
    foundation configuration (persistence predictions relabelled) is compared against it."""
    monkeypatch.setattr(E, "N_BOOT", 10)
    P = pd.read_parquet(C.PREDICTIONS / "step15_predictions.parquet")
    P = P[(P["horizon"] == "1h") & (P["period"] == "test_a")]
    rt = P[P["config"].isin(["realtime_reference", "all_realtime"])]
    stand_in = P[(P["model"] == "persistence")].assign(model="timesfm25", config="none_realtime")
    G = pd.concat([rt, stand_in], ignore_index=True)
    key = {"horizon": "1h", "variant": "realtime", "period": "test_a", "stratum": "all", "subset": "all"}
    rows, diffs = E._eval_group(key, G, C.PERIODS["test_a"][0])
    d = pd.DataFrame(diffs)
    assert len(d) and set(d["minus"]) == {"xgb_tuned/all_realtime"} and set(d["model"]) == {"timesfm25"}
    assert d["p_boot"].between(0, 1).all()


def test_final_eval_failed_units_only_pass_gate_when_allowed(tmp_path, monkeypatch):
    for b in (1, 2):
        (tmp_path / f"fm_batch{b}_sanity.json").write_text(json.dumps({"units": {"a__none": {"pass": b == 1}}}))
    reached = []
    monkeypatch.setattr(F, "load_all", lambda reps: reached.append(1) or (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(SystemExit):
        F.run(results=tmp_path, log=lambda m: None)
    with pytest.raises(RuntimeError):
        F.run(results=tmp_path, log=lambda m: None, require_complete=False)
    assert reached == [1]
    (tmp_path / "fm_batch2_abort.json").write_text("{}")
    with pytest.raises(SystemExit):
        F.run(results=tmp_path, log=lambda m: None, require_complete=False)


def test_step15_reproduction_compare():
    old = pd.DataFrame({"k": [1, 2], "estimate": [0.5, np.nan]})
    assert F._compare(old.copy(), old, ["estimate"], ["k"])["pass"]
    new = old.assign(estimate=[0.5 + 1e-9, np.nan])
    assert not F._compare(new, old, ["estimate"], ["k"])["pass"]
    assert not F._compare(old.iloc[:1], old, ["estimate"], ["k"])["pass"]
