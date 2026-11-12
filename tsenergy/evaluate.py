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
REFERENCE = ("xgb_tuned", "all")  # paired differences are taken against this model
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


def _eval_group(key, G, period_start):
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
        if REFERENCE in boot:
            for k in eval_models:
                if k == REFERENCE:
                    continue
                for met in boot[k].columns:
                    if met in ("n", "n_spikes", "base_rate", "brier_clim"):
                        continue
                    d = boot[k][met] - boot[REFERENCE][met]
                    lo, hi = M.percentile_ci(d)
                    diffs.append({**key, "block": bname, "model": k[0], "config": k[1],
                                  "minus": "/".join(REFERENCE), "metric": met,
                                  "estimate": point[k][met] - point[REFERENCE][met],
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
    diffs = pd.DataFrame([r for _, b in res for r in b])
    rows.to_csv(out_dir / "metrics_long.csv", index=False)
    diffs.to_csv(out_dir / "paired_diffs_vs_xgb_all.csv", index=False)
    return rows, diffs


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
            rec["peak_rss_mb"] = rt.get("peak_rss_mb")
        out.append(rec)
    return pd.DataFrame(out)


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
