"""Joint evaluation of all models (ANALYSIS_PLAN.md sections 7 and 8; DEVIATIONS.md
entries 11 and 12), run once after both foundation-model batches:

  python -m tsenergy.final_eval --jobs 8 [--allow-failed-units]

Inputs: predictions/step15_predictions.parquet (baselines, XGBoost), the foundation-model
files predictions/fm/<model>__<config>.parquet named in the end-of-batch sanity reports
results/fm_batch{1,2}_sanity.json, and the runtime records (results/runtime.json and the
sanity reports). Refuses to run unless both batches finished, passed their sanity checks
and neither was aborted; a failed unit is reported, not silently dropped."""
import json
import sys

import numpy as np
import pandas as pd

from . import config as C
from . import evaluate as E

STEP15 = C.PREDICTIONS / "step15_predictions.parquet"
FM_DIR = C.PREDICTIONS / "fm"
BATCHES = (1, 2)


def sanity_reports(results=None):
    results = results or C.RESULTS
    reps, problems = [], []
    for b in BATCHES:
        # an unresolved abort blocks the evaluation; once resolved, the record is renamed to
        # fm_batch<N>_abort_resolved.json (with a note) and accepted
        if (results / f"fm_batch{b}_abort.json").exists():
            problems.append(f"batch {b} was aborted ({results / f'fm_batch{b}_abort.json'})")
        res = results / f"fm_batch{b}_abort_resolved.json"
        if res.exists() and not json.loads(res.read_text()).get("resolution"):
            problems.append(f"batch {b}: {res.name} has no resolution note")
        f = results / f"fm_batch{b}_sanity.json"
        if not f.exists():
            problems.append(f"batch {b}: no sanity report")
            continue
        rep = json.loads(f.read_text())
        failed = [n for n, u in rep["units"].items() if not u.get("pass")]
        if failed:
            problems.append(f"batch {b}: units without passing sanity checks: {failed}")
        reps.append(rep)
    return reps, problems


def load_all(reps, fm_dir=None, step15=None):
    fm_dir = fm_dir or FM_DIR
    parts = [pd.read_parquet(step15 or STEP15)]
    for rep in reps:
        for name, u in rep["units"].items():
            if u.get("pass"):
                parts.append(pd.read_parquet(fm_dir / f"{name}.parquet"))
    return pd.concat(parts, ignore_index=True)


def holm_markdown(diffs, block="1d", stratum="all", subset="all"):
    d = diffs[diffs["holm_member"] & (diffs["block"] == block) & (diffs["stratum"] == stratum)
              & (diffs["subset"] == subset)]
    lines = []
    for (h, var, per), g in d.groupby(["horizon", "variant", "period"], sort=True):
        lines.append(f"\n### {h}, {var}, {per}: minus {g['minus'].iloc[0]}, block {block}, "
                     f"stratum {stratum}, subset {subset}\n")
        lines.append("| model | config | metric | difference [95% CI] | p (bootstrap) | p (Holm) | family |")
        lines.append("|---|---|---|---|---|---|---|")
        for _, r in g.sort_values(["metric", "model", "config"]).iterrows():
            fam = f"{int(r.n_family)}" + ("" if r.family_complete else f" (incomplete: {int(r.n_present)} present, "
                                                                      "missing members p = 1)")
            lines.append(f"| {r.model} | {r.config} | {r.metric} | {r.estimate:.4g} [{r.ci_lo:.4g}, {r.ci_hi:.4g}] "
                         f"| {r.p_boot:.4f} | {r.p_holm:.4f} | {fam} |")
    return "\n".join(lines) + "\n"


def runtime_markdown(t):
    cols = ["horizon", "variant", "period", "model", "config", "cpu_s_per_forecast", "wall_s_per_forecast",
            "threads", "peak_rss_mb"]
    t = t[cols]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, float) else str(v))
                                       for v in r) + " |")
    return "\n".join(lines) + "\n"


REL = [f"rel_{c}" for c in (20, 30, 40, 50, 60, 70, 80, 90, 98)]
STEP15_COLS = ["estimate", "ci_lo", "ci_hi", "n", "n_spikes", "base_rate"]
DIFF_COLS = ["estimate", "ci_lo", "ci_hi", "p_boot"]
KEYS = ["horizon", "variant", "period", "stratum", "subset", "block", "model", "config", "metric"]


def reliability_markdown(rows, block="1d", stratum="all", subset="all"):
    """Observed coverage of central intervals 20-98 % (plan section 7) with 95 % CIs."""
    r = rows[(rows.block == block) & (rows.stratum == stratum) & (rows.subset == subset) & rows.metric.isin(REL)]
    lines = []
    for (h, var, per), g in r.groupby(["horizon", "variant", "period"], sort=True):
        lines.append(f"\n### {h}, {var}, {per}: observed coverage of central intervals, block {block}\n")
        lines.append("| model | config | " + " | ".join(f"{m[4:]} %" for m in REL) + " |")
        lines.append("|---|---|" + "---|" * len(REL))
        for (mod, cfg), gm in g.groupby(["model", "config"], sort=True):
            gm = gm.set_index("metric")
            cells = [f"{gm.loc[m, 'estimate']:.3f} [{gm.loc[m, 'ci_lo']:.3f}, {gm.loc[m, 'ci_hi']:.3f}]" for m in REL]
            lines.append(f"| {mod} | {cfg} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _compare(new, old, cols, keys):
    m = old.merge(new, on=keys, how="left", suffixes=("_old", "_new"), indicator=True)
    out = {"n_old_rows": len(old), "n_missing_in_new": int((m["_merge"] != "both").sum()), "max_abs_diff": {}}
    ok = out["n_missing_in_new"] == 0
    for c in cols:
        a, b = m[f"{c}_old"].to_numpy(float), m[f"{c}_new"].to_numpy(float)
        same_nan = np.isnan(a) == np.isnan(b)
        d = np.abs(a - b)[~np.isnan(a) & ~np.isnan(b)]
        out["max_abs_diff"][c] = float(d.max()) if len(d) else 0.0
        ok &= bool(same_nan.all()) and out["max_abs_diff"][c] <= TOL_REPRO
    out["pass"] = bool(ok)
    return out


TOL_REPRO = 1e-12


def step15_reproduction(rows, diffs, old_dir):
    """The step-15 models' metrics and paired differences (results/metrics_long.csv,
    results/paired_diffs_vs_xgb_all.csv of step 15) must be reproduced unchanged by the joint
    evaluation (same rows, absolute difference <= 1e-12)."""
    old_rows = pd.read_csv(old_dir / "metrics_long.csv")
    old_diffs = pd.read_csv(old_dir / "paired_diffs_vs_xgb_all.csv")
    rep = {"metrics": _compare(rows, old_rows, STEP15_COLS, KEYS),
           "paired_diffs": _compare(diffs, old_diffs, DIFF_COLS, KEYS + ["minus"])}
    rep["pass"] = rep["metrics"]["pass"] and rep["paired_diffs"]["pass"]
    return rep


def run(results=None, out=None, n_jobs=1, log=print, require_complete=True):
    """Writes everything to results/final/ (local); the step-15 outputs in results/ are kept and
    used for the reproduction check."""
    results = results or C.RESULTS
    out = out or results / "final"
    out.mkdir(parents=True, exist_ok=True)
    reps, problems = sanity_reports(results)
    for p in problems:
        log(f"final_eval: {p}")
    # an aborted batch, a missing sanity report or an unexplained abort record always blocks;
    # failed configurations block unless require_complete=False (then they are absent and their
    # Holm families are flagged incomplete, missing members p = 1)
    blocking = [p for p in problems if require_complete or "units without passing" not in p]
    if blocking:
        sys.exit("final_eval: not run (see above)")
    preds = load_all(reps)
    log(f"final_eval: {preds.groupby(['model', 'config']).ngroups} model configurations, {len(preds)} rows")
    rows, diffs = E.run(preds, out_dir=out, n_jobs=n_jobs, log=log)
    rt = E.xgb_wall(json.loads((results / "runtime.json").read_text()))
    rt.update(E.fm_runtime(reps))
    (out / "runtime_all.json").write_text(json.dumps(rt, indent=1, default=str))
    write_outputs(rows, diffs, rt, out)
    rep = step15_reproduction(rows, diffs, results)
    (out / "step15_reproduction.json").write_text(json.dumps(rep, indent=1))
    log(f"final_eval written to {out}; step-15 reproduction pass={rep['pass']}")
    assert rep["pass"], f"step-15 numbers not reproduced: {rep}"
    return rows, diffs


def write_outputs(rows, diffs, rt, out):
    """Main tables, Holm and reliability summaries of the joint evaluation."""
    tables = {"main_table": {}, "main_table_nogap": {"subset": "nogap"}, "main_table_7d_blocks": {"block": "7d"},
              "main_table_24h_published": {"stratum": "published"},
              "main_table_24h_not_published": {"stratum": "not_published"}}
    for name, kw in tables.items():
        t = E.main_table(rows, rt, **kw)
        t.to_csv(out / f"{name}.csv", index=False)
        if name == "main_table":
            (out / "runtime_table.md").write_text(runtime_markdown(t))
        (out / f"{name}.md").write_text(E.to_markdown(t))
    holm = {"holm_primary": {}, "holm_nogap": {"subset": "nogap"}, "holm_7d_blocks": {"block": "7d"},
            "holm_24h_published": {"stratum": "published"}, "holm_24h_not_published": {"stratum": "not_published"}}
    for name, kw in holm.items():
        (out / f"{name}.md").write_text(holm_markdown(diffs, **kw))
    rel = {"reliability": {}, "reliability_7d_blocks": {"block": "7d"}, "reliability_nogap": {"subset": "nogap"}}
    for name, kw in rel.items():
        (out / f"{name}.md").write_text(reliability_markdown(rows, **kw))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--allow-failed-units", action="store_true")
    a = ap.parse_args()
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(C.ROOT / "logs" / "final_eval.log")])
    run(n_jobs=a.jobs, log=logging.getLogger("final_eval").info, require_complete=not a.allow_failed_units)
