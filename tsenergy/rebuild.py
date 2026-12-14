"""Rebuild the benchmark results from the released predictions
(results/final/predictions/), without data, model weights or model runs:

  python -m tsenergy.rebuild --jobs 8

1. Checks the SHA-256 of every prediction file against results/final/predictions/MANIFEST.json.
2. Recomputes the joint evaluation (metrics, paired differences, Holm, tables), the step-17 and
   step-18 analyses on the same bootstrap resamples, into results/rebuild/ (not committed).
3. Compares every recomputed CSV with the released one in results/final/ (same rows, numeric
   columns within 1e-9, text columns equal) and writes results/rebuild/rebuild_check.json.
4. Builds the manuscript tables and figures if the local script is available and
   --no-figures was not supplied.

Not recomputable from predictions and copied from results/final/: the measured runtimes
(runtime_all.json) and the price statistics and price series, which need the full 15-minute target
series (step 17 A5, step 20, price_series); they are rebuilt by the full pipeline (README, level ii)."""
import hashlib
import json
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import evaluate as E
from . import final_eval as F
from . import step17, step18

RELEASE = C.RESULTS / "final"
PRED = RELEASE / "predictions"
OUT = C.RESULTS / "rebuild"
COPIED = ["runtime_all.json", "step17/a5_price_stats.csv", "step17/a5_threshold_points.csv",
          "step20/train_price_stats.csv", "step20/train_threshold_points.csv", "step20/price_sd_windows.csv",
          "price_series/afrr_up_price_15min.csv"]
TOL = 1e-9


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_predictions(pred_dir=PRED):
    man = json.loads((pred_dir / "MANIFEST.json").read_text())
    parts = []
    for name, rec in man["files"].items():
        f = pred_dir / name
        if sha256(f) != rec["sha256"]:
            sys.exit(f"rebuild: checksum mismatch for {f}")
        parts.append(pd.read_parquet(f))
    return pd.concat(parts, ignore_index=True)


def compare_csv(new, old):
    a, b = pd.read_csv(new), pd.read_csv(old)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return {"pass": False, "reason": "columns or row count differ"}
    worst = 0.0
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(b[c]) and pd.api.types.is_numeric_dtype(a[c]):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            if not (np.isnan(x) == np.isnan(y)).all():
                return {"pass": False, "reason": f"missing values differ in {c}"}
            ok = ~np.isnan(x)
            if ok.any():
                worst = max(worst, float(np.abs(x[ok] - y[ok]).max()))
        elif not ((a[c].isna() & b[c].isna()) | (a[c].astype(str) == b[c].astype(str))).all():
            return {"pass": False, "reason": f"values differ in {c}"}
    return {"pass": worst <= TOL, "max_abs_diff": worst}


def run(n_jobs=1, log=print, figures=True):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    preds = load_predictions()
    log(f"rebuild: {preds.groupby(['model', 'config']).ngroups} model configurations, {len(preds)} rows")
    for rel in COPIED:
        (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RELEASE / rel, OUT / rel)
    rows, diffs = E.run(preds, out_dir=OUT, n_jobs=n_jobs, log=log)
    F.write_outputs(rows, diffs, json.loads((OUT / "runtime_all.json").read_text()), OUT)
    step17.run(n_jobs=n_jobs, log=log, final=OUT, preds=preds, dataset=OUT / "no_dataset")
    step18.run(n_jobs=n_jobs, log=log, final=OUT, preds=preds)
    checks = {}
    for f in sorted(RELEASE.rglob("*.csv")):
        rel = f.relative_to(RELEASE)
        if rel.parts[0] == "predictions" or str(rel) in COPIED:
            continue
        new = OUT / rel
        checks[str(rel)] = compare_csv(new, f) if new.exists() else {"pass": False, "reason": "not rebuilt"}
    ok = all(c["pass"] for c in checks.values())
    t_eval = time.time() - t0
    if figures:
        script = C.ROOT / "paper" / "make_figures.py"
        if script.is_file():
            subprocess.run([sys.executable, str(script), "--final", str(OUT)], check=True)
        else:
            log("rebuild: skipping manuscript tables and figures (local script unavailable)")
    rep = {"pass": ok, "n_files_compared": len(checks), "copied_not_recomputed": COPIED,
           "seconds_evaluation": round(t_eval, 1), "seconds_total": round(time.time() - t0, 1), "files": checks}
    (OUT / "rebuild_check.json").write_text(json.dumps(rep, indent=1))
    log(f"rebuild: {len(checks)} result files compared, pass={ok}; {rep['seconds_total']:.0f} s")
    assert ok, [k for k, c in checks.items() if not c["pass"]]
    return rep


if __name__ == "__main__":
    import argparse
    import logging
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    (C.ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(C.ROOT / "logs" / "rebuild.log")])
    run(n_jobs=a.jobs, log=logging.getLogger("rebuild").info, figures=not a.no_figures)
