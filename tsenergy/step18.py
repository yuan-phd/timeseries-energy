"""Step 18: overall within-family covariate contrasts requested in review (post hoc,
DEVIATIONS.md entry 16), from the saved predictions only (no model runs).
Writes to results/final/step18/ (local).

  python -m tsenergy.step18 --jobs 8

All origins (stratum all), 1 h and 24 h, test A and test B, standard variant, all targets:
(model, config) minus (model, none) for the contrasts of step 17 (Timestral-209M past_only and
known_future, Chronos-2 past_only and known_future, Timestral-28M known_future), metrics CRPS,
Brier, PR-AUC, precision at the top 5 % and 10 %. Paired day-block bootstrap of the joint
evaluation (1,000 resamples, seed 0; 1-day blocks primary, 7-day sensitivity), raw p, no Holm.
The resamples are those of step 17; the step-17 contrasts at stratum all must be reproduced."""
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from . import evaluate as E
from . import final_eval as F
from .step17 import CONTRASTS, TUNED

METRICS = [("crps", "CRPS"), ("brier", "Brier"), ("pr_auc", "PR-AUC"),
           ("prec_top5", "P@5%"), ("prec_top10", "P@10%")]
KEYS = ["horizon", "variant", "period", "stratum", "subset", "block", "model", "config", "minus", "metric"]
COLS = ["estimate", "ci_lo", "ci_hi", "p_boot"]


def select(d):
    """Contrast rows at stratum all for the requested metrics."""
    pairs = {(m, c, f"{m}/none") for m, c in CONTRASTS}
    keep = np.array([(m, c, r) in pairs for m, c, r in zip(d["model"], d["config"], d["minus"])], dtype=bool)
    d = d[keep & (d["stratum"] == "all") & d["metric"].isin([m for m, _ in METRICS])]
    return d.sort_values(KEYS).reset_index(drop=True)


def contrasts(preds, n_jobs=1, log=print):
    pairs = [((m, c), (m, "none")) for m, c in CONTRASTS]
    jobs = [delayed(E._eval_group)(key, G, C.PERIODS[key["period"]][0], [TUNED], pairs)
            for key, G in E._groups(preds)
            if key["variant"] == "standard" and key["subset"] == "all" and key["stratum"] == "all"]
    log(f"step18: {len(jobs)} groups x {len(E.BLOCKS)} block sizes x {E.N_BOOT} resamples")
    res = Parallel(n_jobs=n_jobs)(jobs)
    return select(pd.DataFrame([r for _, b in res for r in b]))


def check_step17(new, old):
    """Same resamples as step 17: the contrasts at stratum all must be identical."""
    o = select(old)
    m = new.merge(o, on=KEYS, how="outer", suffixes=("", "_17"), indicator=True, validate="1:1")
    both = m["_merge"] == "both"
    maxdiff = float(max((m.loc[both, c] - m.loc[both, c + "_17"]).abs().max() for c in COLS))
    return {"n_new": len(new), "n_step17": len(o), "n_matched": int(both.sum()),
            "max_abs_diff": maxdiff, "pass": bool(both.all() and maxdiff == 0.0)}


def wide(d):
    """One row per horizon x period x metric x contrast: 1-day and 7-day estimate, CI, p."""
    k = ["horizon", "period", "metric", "model", "config", "minus"]
    a = d[d["block"] == "1d"][k + COLS]
    b = d[d["block"] == "7d"][k + COLS]
    return a.merge(b, on=k, how="outer", suffixes=("_1d", "_7d"), validate="1:1")


def run(n_jobs=1, log=print, final=None, preds=None):
    """final: directory of the joint evaluation (default results/final); preds: the saved
    predictions (default: loaded through the evaluation gate)."""
    final = final or C.RESULTS / "final"
    out = final / "step18"
    out.mkdir(parents=True, exist_ok=True)
    if preds is None:
        reps, problems = F.sanity_reports()
        if problems:
            sys.exit(f"step18: evaluation gate not passed: {problems}")
        preds = F.load_all(reps)
    log(f"step18: {preds.groupby(['model', 'config']).ngroups} model configurations, {len(preds)} rows")
    new = contrasts(preds, n_jobs=n_jobs, log=log)
    new.to_csv(out / "contrasts_overall_long.csv", index=False)
    wide(new).to_csv(out / "contrasts_overall_1d_7d.csv", index=False)
    checks = {"step17_reproduction": check_step17(new, pd.read_csv(final / "step17" / "paired_contrasts.csv"))}
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    log(f"step18: written to {out}; checks {checks}")
    assert checks["step17_reproduction"]["pass"], checks
    return checks


if __name__ == "__main__":
    import argparse
    import logging
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(C.ROOT / "logs" / "step18.log")])
    run(n_jobs=a.jobs, log=logging.getLogger("step18").info)
