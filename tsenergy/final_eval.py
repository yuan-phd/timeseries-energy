"""Joint evaluation of all models (ANALYSIS_PLAN.md sections 7 and 8; DEVIATIONS.md
entries 11 and 12), run once after both foundation-model batches:

  python -m tsenergy.final_eval

Inputs: predictions/step15_predictions.parquet (baselines, XGBoost), the foundation-model
files predictions/fm/<model>__<config>.parquet named in the end-of-batch sanity reports
results/fm_batch{1,2}_sanity.json, and the runtime records (results/runtime.json and the
sanity reports). Refuses to run unless both batches finished, passed their sanity checks
and neither was aborted; a failed unit is reported, not silently dropped."""
import json
import sys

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


def run(results=None, n_jobs=1, log=print, require_complete=True):
    results = results or C.RESULTS
    reps, problems = sanity_reports(results)
    if problems and require_complete:
        for p in problems:
            log(f"final_eval: {p}")
        sys.exit("final_eval: not run (see above)")
    preds = load_all(reps)
    rows, diffs = E.run(preds, out_dir=results, n_jobs=n_jobs, log=log)
    rt = E.xgb_wall(json.loads((results / "runtime.json").read_text()))
    rt.update(E.fm_runtime(reps))
    tables = {"main_table": {}, "main_table_nogap": {"subset": "nogap"}, "main_table_7d_blocks": {"block": "7d"},
              "main_table_24h_published": {"stratum": "published"},
              "main_table_24h_not_published": {"stratum": "not_published"}}
    for name, kw in tables.items():
        t = E.main_table(rows, rt, **kw)
        if name == "main_table":
            t.to_csv(results / "main_table.csv", index=False)
            (results / "runtime_table.md").write_text(runtime_markdown(t))
        (results / f"{name}.md").write_text(E.to_markdown(t))
    holm = {"holm_primary": {}, "holm_nogap": {"subset": "nogap"}, "holm_7d_blocks": {"block": "7d"},
            "holm_24h_published": {"stratum": "published"}, "holm_24h_not_published": {"stratum": "not_published"}}
    for name, kw in holm.items():
        (results / f"{name}.md").write_text(holm_markdown(diffs, **kw))
    log(f"final_eval written to {results}: metrics_long.csv, paired_diffs_vs_xgb_all.csv, main_table*.md, "
        f"holm_*.md, runtime_table.md")
    return rows, diffs


if __name__ == "__main__":
    run(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 1)
