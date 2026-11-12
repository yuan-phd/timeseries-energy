"""XGBoost quantile regression (ANALYSIS_PLAN.md section 6): random search with
rolling-origin validation inside the training period, refit, default reference.
Nothing in this module reads test-period rows: every function asserts that its
training targets lie in the training period."""
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
import pandas as pd
import xgboost as xgb

from . import config as C
from .metrics import LEVELS, crps

N_CONFIGS = 30
SEED = 0
MAX_ROUNDS = 4000
PATIENCE = 100
ES_FRAC = 0.15
NTHREAD = 1          # threads per fit; fits run in parallel processes
N_PROCS = 8          # parallel fits
FOLDS = [  # validation targets [start, end), UTC
    (pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-07-01", tz="UTC")),
    (pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")),
]
TRAIN_END = C.PERIODS["train"][1]


def base_params():
    return {"objective": "reg:quantileerror", "quantile_alpha": LEVELS.tolist(),
            "tree_method": "hist", "seed": SEED, "nthread": NTHREAD, "eval_metric": "quantile"}


def sample_configs(n=N_CONFIGS, seed=SEED):
    """Random search space (section 6), sampled once with seed 0 and shared by all
    feature sets and horizons."""
    rng = np.random.default_rng(seed)
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))  # noqa: E731
    out = []
    for i in range(n):
        out.append({
            "max_depth": int(rng.integers(3, 11)),
            "learning_rate": lu(0.01, 0.2),
            "min_child_weight": lu(1, 100),
            "subsample": float(rng.uniform(0.5, 1.0)),
            "colsample_bytree": float(rng.uniform(0.4, 1.0)),
            "reg_lambda": lu(0.1, 30),
        })
    return out


def purged_es_split(target, h_td):
    """Last 15 % of the samples (by target time) for early stopping; training samples whose
    target starts within h before the first early-stopping target are dropped."""
    target = pd.DatetimeIndex(target)
    assert target.is_monotonic_increasing
    n = len(target)
    n_es = int(np.floor(ES_FRAC * n + 0.5))
    es = np.arange(n - n_es, n)
    es_start = target[n - n_es]
    fit = np.flatnonzero(target[: n - n_es] < es_start - h_td)
    return fit, es


def fit_es(X, y, fit, es, params):
    dfit = xgb.DMatrix(X[fit], label=y[fit])
    des = xgb.DMatrix(X[es], label=y[es])
    bst = xgb.train(params, dfit, num_boost_round=MAX_ROUNDS, evals=[(des, "es")],
                    early_stopping_rounds=PATIENCE, verbose_eval=False)
    n_trees = bst.best_iteration + 1
    return bst[:n_trees], n_trees


def predict_q(bst, X):
    return np.sort(bst.predict(xgb.DMatrix(X)), axis=1)


def _cv_fit(args):
    X, y, target, h_td, cfg, fold = args
    vs, ve = FOLDS[fold]
    pool = np.flatnonzero(target < vs - h_td)          # purge gap h before validation start
    val = np.flatnonzero((target >= vs) & (target < ve))
    fit, es = purged_es_split(target[pool], h_td)
    t0 = time.time()
    bst, n_trees = fit_es(X[pool], y[pool], fit, es, {**base_params(), **cfg})
    Q = predict_q(bst, X[val])
    return {"fold": fold + 1, "crps": float(crps(y[val], Q).mean()), "n_trees": int(n_trees),
            "n_fit": int(len(fit)), "n_es": int(len(es)), "n_val": int(len(val)),
            "seconds": round(time.time() - t0, 2)}


def train_arrays(feats, task, cols):
    m = (task["period"] == "train").to_numpy()
    target = pd.DatetimeIndex(task.loc[m, "target_start"])
    assert target.max() < TRAIN_END and target.is_monotonic_increasing
    X = feats.loc[m, cols].to_numpy(np.float32)
    y = task.loc[m, "y"].to_numpy(np.float32)
    return X, y, target


def tune(tag, X, y, target, h_td, log=print, jsonl=None):
    """Runs every (config, fold) not yet in jsonl (resume). Returns the list of records."""
    assert target.max() < TRAIN_END
    jsonl = jsonl or C.RESULTS / "tuning" / f"{tag}.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            r = json.loads(line)
            done[(r["config_id"], r["fold"])] = r
    cfgs = sample_configs()
    todo = [(i, f) for i in range(len(cfgs)) for f in range(len(FOLDS)) if (i, f + 1) not in done]
    log(f"tune {tag}: {len(done)} fits done, {len(todo)} to run")
    if todo:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(N_PROCS, mp_context=ctx) as ex:
            futs = {ex.submit(_cv_fit, (X, y, target, h_td, cfgs[i], f)): (i, f) for i, f in todo}
            for k, fut in enumerate(as_completed(futs)):
                i, f = futs[fut]
                r = {"tag": tag, "config_id": i, **fut.result()}
                with open(jsonl, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                done[(i, f + 1)] = r
                if (k + 1) % 10 == 0 or k + 1 == len(todo):
                    log(f"tune {tag}: {k + 1}/{len(todo)} fits")
    return list(done.values())


def select(records):
    df = pd.DataFrame(records)
    piv = df.pivot(index="config_id", columns="fold", values="crps")
    assert piv.shape[1] == len(FOLDS) and piv.notna().all().all()
    mean = piv.mean(axis=1)
    best = int(mean.idxmin())  # ties: lowest config id
    trees = df[df.config_id == best].sort_values("fold")["n_trees"].tolist()
    return {"config_id": best, "params": sample_configs()[best],
            "cv_crps_fold1": float(piv.loc[best, 1]), "cv_crps_fold2": float(piv.loc[best, 2]),
            "cv_crps_mean": float(mean.loc[best]), "fold_trees": trees}


def refit(X, y, target, h_td, params, path):
    assert target.max() < TRAIN_END
    fit, es = purged_es_split(target, h_td)
    bst, n_trees = fit_es(X, y, fit, es, {**base_params(), **params})
    path.parent.mkdir(parents=True, exist_ok=True)
    bst.save_model(path)
    return {"refit_trees": int(n_trees), "n_fit": int(len(fit)), "n_es": int(len(es))}


def fit_default(X, y, target, path):
    """Library defaults (XGBRegressor: 100 trees), same objective and levels, all training
    samples, no early stopping."""
    assert target.max() < TRAIN_END
    m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=LEVELS.tolist(),
                         n_estimators=100, random_state=SEED, tree_method="hist", n_jobs=NTHREAD)
    m.fit(X, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.get_booster().save_model(path)


# ---------------------------------------------------------------- timed prediction

def _predict_job(model_path, X):
    bst = xgb.Booster()
    bst.load_model(model_path)
    bst.set_param({"nthread": NTHREAD})
    c0, w0 = time.process_time(), time.time()
    Q = predict_q(bst, X)
    cpu, wall = time.process_time() - c0, time.time() - w0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    return Q, {"cpu_s_per_forecast": cpu / len(X), "wall_s_total": wall, "n_forecasts": len(X),
               "peak_rss_mb": peak / 2**20 if os.uname().sysname == "Darwin" else peak / 2**10}


def timed_predict(model_path, X):
    """Prediction in a fresh process: CPU seconds per forecast (model call only) and the
    peak resident memory of that process."""
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(_predict_job, str(model_path), X).result()
