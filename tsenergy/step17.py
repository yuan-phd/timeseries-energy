"""Step 17: summaries and additional paired analyses requested in review, from the saved
predictions only (no model runs). Writes to results/final/step17/ (local).

  python -m tsenergy.step17 --jobs 8

A1  7-day block Holm next to 1-day block (read from the joint evaluation of step 16b).
A2  24 h strata Holm (step 16b) and within-family covariate contrasts per stratum (new, raw p).
A3  Paired bootstrap and Holm families with default XGBoost (all features) as reference
    (post hoc, DEVIATIONS.md entry 15); significance against tuned, default and both.
A4  Consolidated tables for all models, cells and strata (step 16b metrics).
A5  Test-period price statistics of the target series (post hoc).
A6  Exploratory difference-in-differences at 24 h (post hoc, exploratory).

The bootstrap (1,000 resamples, seed 0, day blocks of the target) is the one of the joint
evaluation; the tuned-XGBoost differences recomputed here must equal those of step 16b."""
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from . import evaluate as E
from . import final_eval as F
from . import metrics as M
from .task import threshold_series

TUNED = ("xgb_tuned", "all")
DEFAULT = ("xgb_default", "all")
METRICS3 = [("crps", "CRPS"), ("brier", "Brier"), ("pr_auc", "PR-AUC")]
ALPHA = 0.05
# within-family covariate contrasts (A2, A6): (model, config) minus (model, "none")
CONTRASTS = [("timestral209m", "known_future"), ("timestral209m", "past_only"),
             ("chronos2", "known_future"), ("chronos2", "past_only"), ("timestral28m", "known_future")]
DID_MODELS = ["timestral209m", "timestral28m", "chronos2"]
DID_METRICS = [("pr_auc", "PR-AUC"), ("crps", "CRPS")]


# ---------------------------------------------------------------- A2, A3: new paired differences

def paired_new(preds, n_jobs=1, log=print):
    """Standard variant, all targets (subset all), every horizon, period and 24 h stratum,
    1-day and 7-day blocks: differences versus tuned and versus default XGBoost (all features),
    plus the within-family contrasts. Holm (entry 11 families) per reference."""
    pairs = [((m, c), (m, "none")) for m, c in CONTRASTS]
    jobs = [delayed(E._eval_group)(key, G, C.PERIODS[key["period"]][0], [TUNED, DEFAULT], pairs)
            for key, G in E._groups(preds) if key["variant"] == "standard" and key["subset"] == "all"]
    log(f"step17: {len(jobs)} groups x {len(E.BLOCKS)} block sizes x {E.N_BOOT} resamples")
    res = Parallel(n_jobs=n_jobs)(jobs)
    d = pd.DataFrame([r for _, b in res for r in b])
    contrast = d["minus"].str.endswith("/none") & (d["model"] + "/none" == d["minus"])
    out = {"vs_tuned": E.add_holm(d[(d["minus"] == "/".join(TUNED)) & ~contrast]),
           "vs_default": E.add_holm(d[(d["minus"] == "/".join(DEFAULT)) & ~contrast]),
           "contrasts": d[contrast].reset_index(drop=True)}
    return out


def check_tuned(new, old):
    """The recomputed differences versus tuned XGBoost equal those of step 16b."""
    o = old[(old["variant"] == "standard") & (old["subset"] == "all")]
    rep = F._compare(new, o, F.DIFF_COLS + ["p_holm"], F.KEYS + ["minus"])
    return rep


# ---------------------------------------------------------------- A6: difference-in-differences

def _did_group(G, period_start, models, metrics):
    """G: 24 h predictions of one period (all strata). Days are resampled jointly across both
    strata (blocks = UTC day of the target, as in the main analysis)."""
    sub = G[G["model"].isin(models) & G["config"].isin(["none", "known_future"])]
    arr, ref = {}, None
    for (m, c), g in sub.groupby(["model", "config"], sort=True):
        g = g.sort_values("origin")
        if ref is None:
            ref = g
        assert np.array_equal(g["origin"].to_numpy(), ref["origin"].to_numpy())
        arr[(m, c)] = (g["p_spike"].to_numpy(float), g[M.QCOLS].to_numpy(float))
    y, label = ref["y"].to_numpy(float), ref["label"].to_numpy(int)
    pub = (ref["stratum"] == "published").to_numpy()

    def stat(idx):
        out = {}
        ip, inp = idx[pub[idx]], idx[~pub[idx]]
        for m in models:
            for met in metrics:
                v = {}
                for c in ("none", "known_future"):
                    p, Q = arr[(m, c)]
                    for s, ii in (("pub", ip), ("notpub", inp)):
                        v[c, s] = (M.average_precision(label[ii], p[ii]) if met == "pr_auc"
                                   else M.crps(y[ii], Q[ii]).mean())
                d_pub = v["known_future", "pub"] - v["none", "pub"]
                d_np = v["known_future", "notpub"] - v["none", "notpub"]
                out[m, met] = (d_pub, d_np, d_pub - d_np)
        return out

    point = stat(np.arange(len(y)))
    rows = []
    for bname, bdays in E.BLOCKS.items():
        blocks = M.block_ids(ref["target_start"], bdays, period_start)
        boot = [stat(idx) for idx in M.bootstrap_indices(blocks, E.N_BOOT, E.SEED)]
        for (m, met), (dp, dn, did) in point.items():
            b = np.array([s[m, met] for s in boot])
            ci = [M.percentile_ci(b[:, j]) for j in range(3)]
            rows.append({"model": m, "metric": met, "block": bname,
                         "kf_minus_none_published": dp, "ci_pub_lo": ci[0][0], "ci_pub_hi": ci[0][1],
                         "kf_minus_none_not_published": dn, "ci_np_lo": ci[1][0], "ci_np_hi": ci[1][1],
                         "did": did, "did_ci_lo": ci[2][0], "did_ci_hi": ci[2][1],
                         "n_published": int(pub.sum()), "n_not_published": int((~pub).sum())})
    return rows


def did(preds, n_jobs=1):
    P = preds[(preds["horizon"] == "24h") & (preds["config"].map(E.variant_of) == "standard")]
    jobs, keys = [], []
    for per in E.TEST_PERIODS:
        G = P[P["period"] == per]
        jobs.append(delayed(_did_group)(G, C.PERIODS[per][0], DID_MODELS, [m for m, _ in DID_METRICS]))
        keys.append(per)
    res = Parallel(n_jobs=n_jobs)(jobs)
    return pd.DataFrame([{"period": per, "analysis": "exploratory", **r} for per, rr in zip(keys, res) for r in rr])


# ---------------------------------------------------------------- A5: price statistics

def price_stats(df, periods=None):
    price = df["afrr_up_price"]
    thr = threshold_series(price)
    gap = df["afrr_up_gap"].astype(int)
    spike = (price > thr).astype(int)
    month_utc = df.index.tz_convert("UTC").strftime("%Y-%m")
    rows, thr_rows = [], []
    for per in periods or E.TEST_PERIODS:
        a, b = C.PERIODS[per]
        m = (df.index >= a) & (df.index < b)
        assert thr[m].notna().all()

        def stats(mask, label, subset="all"):
            x = price[mask]
            return {"period": per, "month": label, "subset": subset, "n_intervals": int(mask.sum()),
                    "mean": x.mean(), "sd": x.std(ddof=1), "median": x.median(), "p99": x.quantile(0.99),
                    "n_spikes": int(spike[mask].sum()), "spike_rate": spike[mask].mean(),
                    "gap_share": gap[mask].mean(), "thr_median": thr[mask].median()}
        rows.append(stats(m, "all"))
        rows.append(stats(m & (gap == 0).to_numpy(), "all", "nogap"))
        for mon in sorted(set(month_utc[m])):
            rows.append(stats(m & (month_utc == mon), mon))
        idx = df.index[m]
        mid = a + (b - a) / 2
        for pos, t in (("start", idx[0]), ("middle", idx[idx.get_indexer([mid], method="pad")[0]]),
                       ("end", idx[-1])):
            thr_rows.append({"period": per, "position": pos, "target_start": str(t), "threshold": thr.loc[t]})
    return pd.DataFrame(rows), pd.DataFrame(thr_rows)


# ---------------------------------------------------------------- tables

def _fmt(v, f="{:.4g}"):
    return "" if pd.isna(v) else f.format(v)


def _cell(r):
    return f"{_fmt(r.estimate)} [{_fmt(r.ci_lo)}, {_fmt(r.ci_hi)}]"


def holm_side_by_side(diffs, variant="standard", stratum="all", metrics=METRICS3):
    """One row per cell x metric x configuration: 1-day and 7-day block difference, CI, p, Holm p."""
    d = diffs[diffs["holm_member"] & (diffs["variant"] == variant) & (diffs["stratum"] == stratum)
              & (diffs["subset"] == "all") & diffs["metric"].isin([m for m, _ in metrics])]
    k = ["horizon", "period", "stratum", "metric", "model", "config"]
    return d[d.block == "1d"].merge(d[d.block == "7d"], on=k, how="outer", suffixes=("_1d", "_7d"), validate="1:1")


def holm_counts(side):
    g = side.groupby(["horizon", "period", "stratum", "metric"])
    return pd.DataFrame({"n_family": g.size(),
                         "sig_1d": g["p_holm_1d"].apply(lambda s: int((s < ALPHA).sum())),
                         "sig_7d": g["p_holm_7d"].apply(lambda s: int((s < ALPHA).sum()))}).reset_index()


def sig_both(vs_tuned, vs_default):
    k = ["horizon", "period", "stratum", "block", "metric", "model", "config"]
    a = vs_tuned[vs_tuned["holm_member"]][k + ["estimate", "p_holm"]]
    b = vs_default[vs_default["holm_member"]][k + ["estimate", "p_holm"]]
    w = a.merge(b, on=k, how="outer", suffixes=("_tuned", "_default"), validate="1:1")
    assert w[["p_holm_tuned", "p_holm_default"]].notna().all().all()
    w["sig_tuned"] = w["p_holm_tuned"] < ALPHA
    w["sig_default"] = w["p_holm_default"] < ALPHA
    w["sig_both"] = w["sig_tuned"] & w["sig_default"]
    return w


def side_md(side, title_keys=("horizon", "period", "stratum", "metric")):
    lines = []
    for key, g in side.groupby(list(title_keys), sort=True):
        lines.append("\n#### " + ", ".join(str(x) for x in key) + "\n")
        lines.append("| model | config | 1-day: diff [95% CI] | p | p Holm | 7-day: diff [95% CI] | p | p Holm |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for _, r in g.sort_values(["model", "config"]).iterrows():
            lines.append(f"| {r.model} | {r.config} | {_fmt(r.estimate_1d)} [{_fmt(r.ci_lo_1d)}, {_fmt(r.ci_hi_1d)}] "
                         f"| {_fmt(r.p_boot_1d, '{:.3f}')} | {_fmt(r.p_holm_1d, '{:.3f}')} "
                         f"| {_fmt(r.estimate_7d)} [{_fmt(r.ci_lo_7d)}, {_fmt(r.ci_hi_7d)}] "
                         f"| {_fmt(r.p_boot_7d, '{:.3f}')} | {_fmt(r.p_holm_7d, '{:.3f}')} |")
    return "\n".join(lines) + "\n"


def run(n_jobs=1, log=print, final=None, preds=None, dataset=None):
    """final: directory of the joint evaluation (default results/final); preds: the saved
    predictions (default: loaded through the evaluation gate). A5 needs the dataset; without it
    (rebuild from released predictions) A5 is skipped and its released files are kept."""
    final = final or C.RESULTS / "final"
    out = final / "step17"
    out.mkdir(parents=True, exist_ok=True)
    dataset = dataset or C.DATASET
    old = pd.read_csv(final / "paired_diffs_vs_xgb_all.csv")
    rows = pd.read_csv(final / "metrics_long.csv")
    checks = {}

    # A1: from step 16b (entry 11 families, 1-day and 7-day blocks)
    a1 = holm_side_by_side(old)
    a1_rt = holm_side_by_side(old, variant="realtime")
    a1.to_csv(out / "a1_holm_1d_7d.csv", index=False)
    a1_rt.to_csv(out / "a1_holm_1d_7d_realtime.csv", index=False)
    a1c = pd.concat([holm_counts(a1).assign(family="standard (9)"), holm_counts(a1_rt).assign(family="realtime (4)")])
    a1c.to_csv(out / "a1_holm_counts.csv", index=False)
    (out / "a1_holm_1d_7d.md").write_text(side_md(a1) + "\n### real-time family\n" + side_md(a1_rt))

    # A2: strata Holm from step 16b
    a2 = pd.concat([holm_side_by_side(old, stratum=s) for s in ("published", "not_published")])
    a2.to_csv(out / "a2_strata_holm_1d_7d.csv", index=False)
    holm_counts(a2).to_csv(out / "a2_strata_holm_counts.csv", index=False)
    (out / "a2_strata_holm_1d_7d.md").write_text(side_md(a2))

    # new paired differences (A2 contrasts, A3)
    if preds is None:
        reps, problems = F.sanity_reports()
        if problems:
            sys.exit(f"step17: evaluation gate not passed: {problems}")
        preds = F.load_all(reps)
    log(f"step17: {preds.groupby(['model', 'config']).ngroups} model configurations, {len(preds)} rows")
    new = paired_new(preds, n_jobs=n_jobs, log=log)
    checks["tuned_reproduction"] = check_tuned(new["vs_tuned"], old)
    log(f"step17: tuned-reference reproduction pass={checks['tuned_reproduction']['pass']}")
    for k, v in new.items():
        v.to_csv(out / f"paired_{k}.csv", index=False)
    con = new["contrasts"]
    con = con[con["stratum"].isin(["published", "not_published"]) & con["metric"].isin([m for m, _ in METRICS3])]
    con.to_csv(out / "a2_contrasts_24h_strata.csv", index=False)

    # A3
    vd = new["vs_default"]
    fam = vd[vd["holm_member"]]
    checks["a3_families_complete"] = bool(fam["family_complete"].all())
    a3 = holm_side_by_side(vd)
    a3s = pd.concat([holm_side_by_side(vd, stratum=s) for s in ("published", "not_published")])
    a3_all = pd.concat([a3, a3s])
    a3_all.to_csv(out / "a3_vs_default_holm_1d_7d.csv", index=False)
    holm_counts(a3_all).to_csv(out / "a3_vs_default_holm_counts.csv", index=False)
    sb = sig_both(new["vs_tuned"], vd)
    sb = sb[sb["metric"].isin([m for m, _ in METRICS3])]
    sb.to_csv(out / "a3_significance_tuned_default_both.csv", index=False)

    # A4: consolidated tables (step 16b metrics, 1-day blocks; all models incl. baselines)
    a4 = rows[(rows["subset"] == "all") & rows["metric"].isin(["crps", "brier", "pr_auc", "prec_top5", "prec_top10"])]
    a4.to_csv(out / "a4_consolidated_long.csv", index=False)

    # A5
    if dataset.exists():
        df = pd.read_parquet(dataset, columns=["afrr_up_price", "afrr_up_gap"])
        ps, thr = price_stats(df)
        ps.to_csv(out / "a5_price_stats.csv", index=False)
        thr.to_csv(out / "a5_threshold_points.csv", index=False)
    else:
        log(f"step17: A5 skipped (no dataset at {dataset}); price statistics need the target series")

    # A6 (exploratory)
    dd = did(preds, n_jobs=n_jobs)
    dd.to_csv(out / "a6_did_exploratory.csv", index=False)

    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    ok = checks["tuned_reproduction"]["pass"] and checks["a3_families_complete"]
    log(f"step17: written to {out}; checks pass={ok}")
    assert ok, checks
    return checks


if __name__ == "__main__":
    import argparse
    import logging
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(C.ROOT / "logs" / "step17.log")])
    run(n_jobs=a.jobs, log=logging.getLogger("step17").info)
