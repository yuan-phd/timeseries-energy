"""Step 15 driver: labels, leakage check, baselines, XGBoost tuning / refit / prediction,
real-time sensitivity, evaluation. Resumable: completed outputs are reused.

    python -m tsenergy.step15 labels      # spike counts and base rates
    python -m tsenergy.step15 leakage     # leakage check only
    python -m tsenergy.step15 baselines   # leakage check + baselines
    python -m tsenergy.step15 run         # everything, in plan order (long)
    python -m tsenergy.step15 status      # progress

The selected hyperparameters are committed and pushed (configs/xgb_selected.json,
configs/xgb_selected_realtime.json) before any test-period XGBoost prediction is made;
prediction refuses to start unless the selection file is committed, unchanged and pushed.
"""
import json
import logging
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from . import baselines as B
from . import config as C
from . import evaluate as E
from . import features as Fe
from . import leakage as L
from . import metrics as M
from . import task as Tk
from . import xgbmodel as X

LOGFILE = C.ROOT / "logs" / "step15.log"
SEL = {"standard": C.CONFIGS / "xgb_selected.json", "realtime": C.CONFIGS / "xgb_selected_realtime.json"}
TUNE_JOBS = {"standard": [(h, fs) for h in Tk.HORIZONS for fs in Fe.FEATURE_SETS],
             "realtime": [("1h", "all")]}
PRED_FILE = C.PREDICTIONS / "step15_predictions.parquet"
RUNTIME_FILE = C.RESULTS / "runtime.json"

log_ = logging.getLogger("step15")


def log(msg):
    log_.info(msg)


def setup_logging():
    LOGFILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(LOGFILE), logging.StreamHandler(sys.stdout)])


# ---------------------------------------------------------------- data, features

_DATA = {}


def data():
    if not _DATA:
        df, av = Tk.load()
        _DATA.update(df=df, av=av, thr=Tk.threshold_series(df["afrr_up_price"]).to_numpy())
    return _DATA


def task_and_features(h, variant):
    """Cached: task frame (labels, thresholds) and all features for every origin."""
    f_path = C.CACHE / f"features_{h}_{variant}.parquet"
    t_path = C.CACHE / f"task_{h}_{variant}.parquet"
    if f_path.exists() and t_path.exists():
        return pd.read_parquet(t_path), pd.read_parquet(f_path)
    d = data()
    tf = Tk.task_frame(d["df"], h, variant, d["thr"])
    feats = Fe.build(d["df"], tf["origin"], Tk.HORIZONS[h], variant)
    assert np.allclose(feats["threshold_known"].to_numpy(), tf["thr_known"].to_numpy())
    C.CACHE.mkdir(exist_ok=True)
    tf.to_parquet(t_path)
    feats.reset_index(drop=True).to_parquet(f_path)
    return tf, pd.read_parquet(f_path)


# ---------------------------------------------------------------- step 1: labels

def labels():
    rows, hours = [], []
    for h in Tk.HORIZONS:
        tf, _ = task_and_features(h, "standard")
        strata = ["all"] + (["published", "not_published"] if h == "24h" else [])
        for per in C.PERIODS:
            for st in strata:
                m = tf["period"] == per
                if st != "all":
                    m &= tf["stratum"] == st
                g = tf[m]
                rows.append({"horizon": h, "period": per, "stratum": st, "n_origins": len(g),
                             "n_spikes": int(g["label"].sum()), "base_rate": g["label"].mean(),
                             "n_gap_targets": int(g["gap"].sum()),
                             "n_spikes_nogap": int(g.loc[g.gap == 0, "label"].sum()),
                             "base_rate_nogap": g.loc[g.gap == 0, "label"].mean()})
                if h == "24h" and st != "all":
                    lh = pd.DatetimeIndex(g["origin"]).tz_convert(C.LOCAL_TZ).hour
                    for hr, n in pd.Series(lh).value_counts().sort_index().items():
                        hours.append({"period": per, "stratum": st, "origin_local_hour": hr, "n_origins": n})
    C.RESULTS.mkdir(exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(C.RESULTS / "labels_summary.csv", index=False)
    pd.DataFrame(hours).to_csv(C.RESULTS / "strata_origin_local_hours.csv", index=False)
    log("labels summary written: results/labels_summary.csv")
    return t


# ---------------------------------------------------------------- step 3: leakage

def leakage():
    d = data()
    rep = L.run(d["df"], d["av"], log=log)
    if not rep["pass"]:
        log("LEAKAGE CHECK FAILED: nothing runs. See results/leakage_check.json")
        raise SystemExit(2)
    log("leakage check passed for every input set; every negative control flagged")
    return rep


# ---------------------------------------------------------------- predictions store

def load_preds():
    return pd.read_parquet(PRED_FILE) if PRED_FILE.exists() else pd.DataFrame(columns=M.SCHEMA)


def have(preds, model, config, h):
    return ((preds["model"] == model) & (preds["config"] == config) & (preds["horizon"] == h)).any()


def store(new):
    preds = load_preds()
    keys = new[["model", "config", "horizon"]].drop_duplicates()
    for _, k in keys.iterrows():
        preds = preds[~((preds.model == k.model) & (preds.config == k.config) & (preds.horizon == k.horizon))]
    preds = pd.concat([p for p in (preds, new) if len(p)], ignore_index=True)
    C.PREDICTIONS.mkdir(exist_ok=True)
    preds.to_parquet(PRED_FILE)


def runtime_store(key, rec):
    rt = json.loads(RUNTIME_FILE.read_text()) if RUNTIME_FILE.exists() else {}
    rt[key] = rec
    RUNTIME_FILE.write_text(json.dumps(rt, indent=1))


def test_rows(tf):
    return tf["period"].isin(["test_a", "test_b"]).to_numpy()


# ---------------------------------------------------------------- step 4: baselines

def _timed(fn):
    import resource
    c0 = time.process_time()
    out = fn()
    return out, time.process_time() - c0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def baselines():
    preds = load_preds()
    table = B.climatology_table(data()["df"])
    jobs = [(h, "standard", name) for h in Tk.HORIZONS for name in B.NAMES] + [("1h", "realtime", "climatology")]
    for h, var, name in jobs:
        cfg = "-" if var == "standard" else "realtime_reference"
        if have(preds, name, cfg, h):
            continue
        tf, feats = task_and_features(h, var)
        m = test_rows(tf)
        Q, cpu, _ = _timed(lambda: B.predict(name, feats[m], table))
        store(M.make_predictions(tf[m], Q, name, cfg))
        for per in ("test_a", "test_b"):
            runtime_store(f"{name}|{cfg}|{h}|{per}", {"cpu_s_per_forecast": cpu / m.sum(),
                                                      "peak_rss_mb": None,
                                                      "note": "in-process; vectorised over all test origins"})
        log(f"baseline {name} {h} {var}: {m.sum()} test forecasts")


# ---------------------------------------------------------------- git

ALLOWED = re.compile(r"^(tsenergy/\w+\.py|tests/\w+\.py|configs/\w+\.json|DEVIATIONS\.md|DATA\.md|"
                     r"\.gitignore|environment\.yml)$")
FORBIDDEN = re.compile(r"(\.parquet|\.csv|\.zip|\.xml|\.feather|\.pkl|\.npz|\.npy|\.log|\.env.*|"
                       r"LOG\.md|CLAUDE\.md)$")


def git(*args, check=True):
    r = subprocess.run(["git", *args], cwd=C.ROOT, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def token():
    for line in (C.ROOT / ".env").read_text().splitlines():
        if line.startswith("ENTSOE_TOKEN="):
            return line.split("=", 1)[1].strip()
    return None


PUSH_PENDING = False


def push(final=False):
    """Push HEAD. A failed push does not stop the run (the local commit time is the evidence);
    it is retried at the end of the run."""
    global PUSH_PENDING
    r = subprocess.run(["git", "push", "-q", "origin", "HEAD"], cwd=C.ROOT, capture_output=True, text=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if r.returncode == 0:
        PUSH_PENDING = False
        log("pushed")
    else:
        PUSH_PENDING = True
        log(f"PUSH FAILED{' (final attempt)' if final else '; continuing, retry at end of run'}: "
            f"{r.stderr.strip()}")


def commit_and_push(paths, message):
    """Commit guard: only allowed files, no data files, no token. A refusal aborts the run."""
    git("add", "--", *paths)
    staged = [s for s in git("diff", "--cached", "--name-only").splitlines() if s]
    log(f"staged files: {staged}")
    bad = [s for s in staged if not ALLOWED.match(s) or FORBIDDEN.search(s)]
    tok = token()
    diff = git("diff", "--cached")
    if bad or not tok or tok in diff:
        git("reset", "-q")
        log(f"COMMIT REFUSED: disallowed files {bad}, or token found in the diff / not readable; run aborted")
        raise SystemExit(3)
    if staged:
        git("commit", "-q", "-m", message)
        log(f"committed {git('log', '-1', '--format=%h %cI').strip()}: {message}")
    push()


def assert_committed(path):
    """The selection file must be tracked and identical to HEAD before test predictions."""
    rel = str(path.relative_to(C.ROOT))
    git("ls-files", "--error-unmatch", rel)
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=C.ROOT).returncode != 0:
        raise SystemExit(f"{rel} differs from HEAD")
    log(f"{rel} committed at {git('log', '-1', '--format=%h %cI', '--', rel).strip()}"
        f"{' (push pending)' if PUSH_PENDING else ''}")


# ---------------------------------------------------------------- step 5: XGBoost

def tag(variant, h, fs):
    return f"{variant}_{h}_{fs}"


def model_path(variant, h, fs):
    return C.MODELS / f"xgb_{tag(variant, h, fs)}.json"


def tune_and_select(variant):
    out = SEL[variant]
    if out.exists():
        log(f"{out.name} exists; selection done")
        return json.loads(out.read_text())
    sel = {"variant": variant, "procedure": "ANALYSIS_PLAN.md section 6; training period only",
           "xgboost": X.xgb.__version__, "nthread_per_fit": X.NTHREAD, "configs_sampled": X.sample_configs(),
           "folds": [[str(a), str(b)] for a, b in X.FOLDS], "selected": {}}
    for h, fs in TUNE_JOBS[variant]:
        tf, feats = task_and_features(h, variant)
        Xtr, ytr, target = X.train_arrays(feats, tf, Fe.FEATURE_SETS[fs])
        h_td = Tk.HORIZONS[h] * Tk.STEP
        recs = X.tune(tag(variant, h, fs), Xtr, ytr, target, h_td, log=log)
        s = X.select(recs)
        rp = model_path(variant, h, fs)
        meta = rp.with_suffix(".refit.json")
        if meta.exists() and rp.exists():
            r = json.loads(meta.read_text())
        else:
            r = X.refit(Xtr, ytr, target, h_td, s["params"], rp)
            meta.write_text(json.dumps(r))
        s.update(r)
        s["features"] = Fe.FEATURE_SETS[fs]
        sel["selected"].setdefault(h, {})[fs] = s
        log(f"selected {tag(variant, h, fs)}: config {s['config_id']}, cv CRPS {s['cv_crps_mean']:.3f}, "
            f"refit trees {s['refit_trees']}")
    C.CONFIGS.mkdir(exist_ok=True)
    out.write_text(json.dumps(sel, indent=1))
    return sel


def default_reference():
    for h in Tk.HORIZONS:
        path = C.MODELS / f"xgb_default_{h}_all.json"
        if not path.exists():
            tf, feats = task_and_features(h, "standard")
            Xtr, ytr, target = X.train_arrays(feats, tf, Fe.FEATURE_SETS["all"])
            X.fit_default(Xtr, ytr, target, path)
            log(f"default reference {h} fitted")


def predict_xgb(variant):
    assert_committed(SEL[variant])
    preds = load_preds()
    jobs = [("xgb_tuned", fs if variant == "standard" else f"{fs}_realtime", h, fs, model_path(variant, h, fs))
            for h, fs in TUNE_JOBS[variant]]
    if variant == "standard":
        jobs += [("xgb_default", "all", h, "all", C.MODELS / f"xgb_default_{h}_all.json") for h in Tk.HORIZONS]
    for model, cfg, h, fs, path in jobs:
        if have(preds, model, cfg, h):
            continue
        tf, feats = task_and_features(h, variant)
        m = test_rows(tf)
        Q, rt = X.timed_predict(path, feats.loc[m, Fe.FEATURE_SETS[fs]].to_numpy(np.float32))
        store(M.make_predictions(tf[m], Q, model, cfg))
        for per in ("test_a", "test_b"):
            runtime_store(f"{model}|{cfg}|{h}|{per}", rt)
        log(f"predicted {model} {cfg} {h}: {m.sum()} test forecasts, {rt['cpu_s_per_forecast'] * 1e3:.3f} ms CPU each")


# ---------------------------------------------------------------- step 7: evaluation

def evaluate():
    preds = load_preds()
    rows, _ = E.run(preds, log=log)
    rt = json.loads(RUNTIME_FILE.read_text())
    t = E.main_table(rows, rt)
    t.to_csv(C.RESULTS / "main_table.csv", index=False)
    (C.RESULTS / "main_table.md").write_text(E.to_markdown(t))
    for st in ("published", "not_published"):
        ts = E.main_table(rows, rt, stratum=st)
        (C.RESULTS / f"main_table_24h_{st}.md").write_text(E.to_markdown(ts))
    (C.RESULTS / "main_table_nogap.md").write_text(E.to_markdown(E.main_table(rows, rt, subset="nogap")))
    (C.RESULTS / "main_table_7d_blocks.md").write_text(E.to_markdown(E.main_table(rows, rt, block="7d")))
    log("evaluation written: results/metrics_long.csv, results/main_table.md")


# ---------------------------------------------------------------- stages

def status():
    for f in sorted((C.RESULTS / "tuning").glob("*.jsonl")) if (C.RESULTS / "tuning").exists() else []:
        print(f"{f.stem}: {len(f.read_text().splitlines())}/60 fits")
    if LOGFILE.exists():
        print("".join(LOGFILE.read_text().splitlines(keepends=True)[-5:]))


def run():
    t0 = time.time()
    labels()
    leakage()
    baselines()
    tune_and_select("standard")
    default_reference()
    commit_and_push(["tsenergy", "tests", "configs/xgb_selected.json", "DEVIATIONS.md", ".gitignore"],
                    "Step 15: evaluation framework, baselines, XGBoost; selected hyperparameters "
                    "(training period only, before any test-period XGBoost prediction)")
    predict_xgb("standard")
    tune_and_select("realtime")
    commit_and_push(["configs/xgb_selected_realtime.json"],
                    "Step 15: real-time sensitivity, selected hyperparameters (training period only, "
                    "before any test-period prediction)")
    predict_xgb("realtime")
    evaluate()
    if PUSH_PENDING:
        push(final=True)
    log(f"step 15 done in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    setup_logging()
    stage = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"labels": labels, "leakage": leakage, "baselines": lambda: (leakage(), baselines()),
     "run": run, "status": status, "evaluate": evaluate}[stage]()
