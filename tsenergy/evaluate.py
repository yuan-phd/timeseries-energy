"""Evaluation (ANALYSIS_PLAN.md sections 7 and 8.2): every metric per model,
configuration, horizon, period and (at 24 h) stratum, with paired day-block bootstrap
CIs (1-day primary, 7-day sensitivity), on all targets and without gap targets."""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from . import metrics as M

N_BOOT = 1000
SEED = 0
BLOCKS = {"1d": 1, "7d": 7}
REFERENCE = ("xgb_tuned", "all")  # paired differences are taken against this model ...
REFERENCES = {"standard": REFERENCE, "realtime": ("xgb_tuned", "all_realtime")}  # ... per variant (plan 8.1)
_FM = json.loads((C.CONFIGS / "fm_models.json").read_text())["models"]
FM_MODELS = tuple(_FM)
# Holm families (DEVIATIONS.md entry 11): foundation configurations vs the variant's reference.
# Planned members: every configuration in configs/fm_models.json (standard) and the none
# configuration of every model (real-time sensitivity, plan 8.1).
HOLM_MEMBERS = {"standard": [(m, c) for m, v in _FM.items() for c in v["configs"]],
                "realtime": [(m, "none_realtime") for m in _FM]}
HOLM_FAMILY = {k: len(v) for k, v in HOLM_MEMBERS.items()}
assert HOLM_FAMILY == {"standard": 9, "realtime": 4}, HOLM_FAMILY
HOLM_KEYS = ["horizon", "variant", "period", "stratum", "subset", "block", "metric"]
TEST_PERIODS = ["test_a", "test_b"]


def variant_of(config):
    return "realtime" if "realtime" in str(config) else "standard"


def _groups(preds):
    preds = preds.assign(variant=preds["config"].map(variant_of))
    for (h, var), P in preds.groupby(["horizon", "variant"]):
        for period in TEST_PERIODS:
            strata = ["all"] + (["published", "not_published"] if h == "24h" else [])
            for st in strata:
                for subset in ("all", "nogap"):
                    m = P["period"] == period
                    if st != "all":
                        m &= P["stratum"] == st
                    if subset == "nogap":
                        m &= P["gap"] == 0
                    yield {"horizon": h, "variant": var, "period": period, "stratum": st,
                           "subset": subset}, P[m]


def _align(G):
    """Per model arrays aligned on the same origins (paired)."""
    models, ref = {}, None
    for (mod, cfg), g in G.groupby(["model", "config"], sort=True):
        g = g.sort_values("origin")
        if ref is None:
            ref = g
        assert np.array_equal(g["origin"].to_numpy(), ref["origin"].to_numpy()), f"origins differ: {mod} {cfg}"
        assert np.array_equal(g["label"].to_numpy(), ref["label"].to_numpy())
        models[(mod, cfg)] = (g["p_spike"].to_numpy(float), g[M.QCOLS].to_numpy(float))
    return models, ref["y"].to_numpy(float), ref["label"].to_numpy(int), ref["target_start"]


def _eval_group(key, G, period_start, refs=None, pairs=()):
    """refs: references for the paired differences (default: the variant's reference,
    REFERENCES); pairs: extra (model, minus) contrasts, e.g. within-family covariate
    contrasts. Both use the same bootstrap resamples."""
    models, y, label, target = _align(G)
    clim_cfg = "realtime_reference" if key["variant"] == "realtime" else "-"
    p_ref = models[("climatology", clim_cfg)][0]
    eval_models = [k for k in models if not (k[0] == "climatology" and k[1] == "realtime_reference")]
    rows, diffs = [], []
    point = {k: M.point_metrics(y, label, models[k][1], models[k][0], p_ref) for k in eval_models}
    for bname, bdays in BLOCKS.items():
        blocks = M.block_ids(target, bdays, period_start)
        boot = {k: [] for k in eval_models}
        for idx in M.bootstrap_indices(blocks, N_BOOT, SEED):
            for k in eval_models:
                p, Q = models[k]
                boot[k].append(M.point_metrics(y[idx], label[idx], Q[idx], p[idx], p_ref[idx]))
        boot = {k: pd.DataFrame(v) for k, v in boot.items()}
        for k in eval_models:
            for met, est in point[k].items():
                if met in ("n", "n_spikes", "base_rate"):
                    continue
                lo, hi = M.percentile_ci(boot[k][met])
                rows.append({**key, "block": bname, "model": k[0], "config": k[1], "metric": met,
                             "estimate": est, "ci_lo": lo, "ci_hi": hi, "n": point[k]["n"],
                             "n_spikes": point[k]["n_spikes"], "base_rate": point[k]["base_rate"]})
        todo = [(k, ref) for ref in (refs or [REFERENCES[key["variant"]]]) if ref in boot
                for k in eval_models if k != ref]
        todo += [(k, ref) for k, ref in pairs if k in boot and ref in boot]
        for k, ref in todo:
            for met in boot[k].columns:
                if met in ("n", "n_spikes", "base_rate", "brier_clim"):
                    continue
                d = boot[k][met] - boot[ref][met]
                lo, hi = M.percentile_ci(d)
                diffs.append({**key, "block": bname, "model": k[0], "config": k[1],
                              "minus": "/".join(ref), "metric": met,
                              "estimate": point[k][met] - point[ref][met],
                              "ci_lo": lo, "ci_hi": hi, "p_boot": M.bootstrap_p(d)})
    return rows, diffs


def run(preds, out_dir=None, n_jobs=1, log=print):
    out_dir = out_dir or C.RESULTS
    jobs = []
    for key, G in _groups(preds):
        jobs.append(delayed(_eval_group)(key, G, C.PERIODS[key["period"]][0]))
    log(f"evaluate: {len(jobs)} groups x {len(BLOCKS)} block sizes x {N_BOOT} resamples")
    res = Parallel(n_jobs=n_jobs)(jobs)
    rows = pd.DataFrame([r for a, _ in res for r in a])
    diffs = add_holm(pd.DataFrame([r for _, b in res for r in b]))
    rows.to_csv(out_dir / "metrics_long.csv", index=False)
    diffs.to_csv(out_dir / "paired_diffs_vs_xgb_all.csv", index=False)
    return rows, diffs


def holm_member(model, config, variant):
    """Member of a Holm family: a planned foundation configuration of the variant (entry 11)."""
    return (model, config) in HOLM_MEMBERS[variant]


def add_holm(diffs):
    """Holm-adjusted p-values within each family (DEVIATIONS.md entry 11): the planned
    foundation configurations versus the variant's reference, per horizon x period x metric
    and separately within every secondary table (stratum, gap subset, block size). The family
    size is always the planned one (9 standard, 4 real-time): a planned member without a result
    enters the correction with p = 1 and the family is flagged incomplete. Other models keep
    their uncorrected p_boot (p_holm NaN). n_present = members with a result."""
    d = diffs.copy()
    d["holm_member"] = [holm_member(m, c, v) for m, c, v in zip(d["model"], d["config"], d["variant"])]
    d["p_holm"], d["n_family"], d["n_present"], d["family_complete"] = np.nan, np.nan, np.nan, pd.NA
    fam = d[d["holm_member"]]
    for _, g in fam.groupby(HOLM_KEYS, sort=False):
        var = g["variant"].iloc[0]
        present = list(zip(g["model"], g["config"]))
        assert len(set(present)) == len(present), "duplicate family member"
        n_missing = HOLM_FAMILY[var] - len(present)
        p = np.concatenate([g["p_boot"].to_numpy(float), np.ones(n_missing)])
        d.loc[g.index, "p_holm"] = M.holm(p)[:len(g)]
        d.loc[g.index, "n_family"] = HOLM_FAMILY[var]
        d.loc[g.index, "n_present"] = len(g)
        d.loc[g.index, "family_complete"] = n_missing == 0
    return d


MAIN = [("pr_auc", "PR-AUC"), ("lift", "lift"), ("brier", "Brier"), ("brier_clim", "Brier clim"),
        ("crps", "CRPS"), ("cov_10_90", "cov 10-90"), ("cov_5_95", "cov 5-95"),
        ("prec_top5", "P@5%"), ("prec_top10", "P@10%")]


def main_table(rows, runtime=None, stratum="all", subset="all", block="1d"):
    r = rows[(rows.stratum == stratum) & (rows.subset == subset) & (rows.block == block)]
    out = []
    for (h, var, per, mod, cfg), g in r.groupby(["horizon", "variant", "period", "model", "config"]):
        g = g.set_index("metric")
        rec = {"horizon": h, "variant": var, "period": per, "model": mod, "config": cfg,
               "n": int(g["n"].iloc[0]), "n_spikes": int(g["n_spikes"].iloc[0]),
               "base_rate": g["base_rate"].iloc[0]}
        for met, _ in MAIN:
            rec[met] = g.loc[met, "estimate"]
            rec[met + "_lo"] = g.loc[met, "ci_lo"]
            rec[met + "_hi"] = g.loc[met, "ci_hi"]
        if runtime is not None:
            rt = runtime.get(f"{mod}|{cfg}|{h}|{per}", {})
            rec["cpu_s_per_forecast"] = rt.get("cpu_s_per_forecast")
            rec["wall_s_per_forecast"] = rt.get("wall_s_per_forecast")
            rec["threads"] = rt.get("threads")
            rec["peak_rss_mb"] = rt.get("peak_rss_mb")
        out.append(rec)
    return pd.DataFrame(out)


def fm_runtime(sanity_reports):
    """Runtime records of the foundation-model units (DEVIATIONS.md entry 12), keyed like
    results/runtime.json (model|config|horizon|period), from the end-of-batch sanity reports
    (results/fm_batch<N>_sanity.json). The figures are per unit (all horizons and periods of
    one model configuration run in one process), so every key of a unit gets the same record."""
    out = {}
    for rep in sanity_reports:
        for name, u in rep["units"].items():
            rt = u.get("runtime")
            if not u.get("pass") or not rt:
                continue
            model, config = name.split("__")
            hs = ["1h"] if config.endswith("_realtime") else ["1h", "24h"]
            rec = {k: rt[k] for k in ("cpu_s_per_forecast", "wall_s_per_forecast", "peak_rss_mb", "threads",
                                      "batch_size", "n_forecasts")}
            for h in hs:
                for per in TEST_PERIODS:
                    out[f"{model}|{config}|{h}|{per}"] = rec
    return out


def xgb_wall(runtime):
    """Fill wall_s_per_forecast for step-15 records (wall_s_total / n_forecasts) and the thread
    count for XGBoost (xgbmodel.NTHREAD); baseline records keep threads unset."""
    from .xgbmodel import NTHREAD
    out = {}
    for k, r in runtime.items():
        r = dict(r)
        if r.get("wall_s_per_forecast") is None and r.get("wall_s_total") is not None and r.get("n_forecasts"):
            r["wall_s_per_forecast"] = r["wall_s_total"] / r["n_forecasts"]
        if k.startswith("xgb_"):
            r.setdefault("threads", NTHREAD)
        out[k] = r
    return out


def to_markdown(t):
    lines = []
    for (h, var, per), g in t.groupby(["horizon", "variant", "period"], sort=True):
        g0 = g.iloc[0]
        lines.append(f"\n### {h}, {var}, {per}: n = {g0.n}, spikes = {g0.n_spikes}, "
                     f"base rate = {g0.base_rate:.4f}\n")
        lines.append("| model | config | PR-AUC [95% CI] | lift | Brier [CI] | Brier clim | CRPS [CI] "
                     "| cov 10-90 | cov 5-95 | P@5% [CI] | P@10% [CI] |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in g.iterrows():
            ci = lambda m, f="{:.3f}": f"{f.format(r[m])} [{f.format(r[m + '_lo'])}, {f.format(r[m + '_hi'])}]"  # noqa: E731
            lines.append(f"| {r.model} | {r.config} | {ci('pr_auc')} | {r.lift:.2f} | {ci('brier', '{:.4f}')} "
                         f"| {r.brier_clim:.4f} | {ci('crps', '{:.1f}')} | {r.cov_10_90:.3f} | {r.cov_5_95:.3f} "
                         f"| {ci('prec_top5')} | {ci('prec_top10')} |")
    return "\n".join(lines) + "\n"
