"""Foundation-model stage (ANALYSIS_PLAN.md sections 5, 6, 8.1): checks, timing and the
batch runs with resume. Runs in the afrr4-fm environment (environment-fm.yml).

  python -m tsenergy.fm_run checks            # indexing, TimesFM mapping, horizon and batching
                                              # equivalence on training origins -> configs/fm_calls.json
  python -m tsenergy.fm_run timing            # 50 training origins per unit -> results/fm_timing.json
  python -m tsenergy.fm_run run --batch 1     # test-period predictions, resumable
  python -m tsenergy.fm_run sanity --batch 1  # end-of-batch checks (also run at the end of `run`)

A unit is (model, config, variant). Standard units forecast both horizons; the real-time
unit (config none, plan 8.1) forecasts 1 h only. Each unit runs in its own process
(peak memory per unit; a crash stops only that unit). Predictions are written in chunks of
CHUNK origins (atomic rename); a restart skips finished chunks. The final file per unit
is predictions/fm/<model>__<config>.parquet in the schema of metrics.SCHEMA."""
import argparse
import hashlib
import json
import logging
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import fm_inputs as FI
from . import metrics as M
from .task import HORIZONS, VARIANTS, task_frame

CHUNK = 512
CALLS = C.CONFIGS / "fm_calls.json"
PRED_DIR = C.PREDICTIONS / "fm"
XGB_FILE = C.PREDICTIONS / "step15_predictions.parquet"
BATCHES = {
    # cheapest first, by the step-16a timing (results/fm_timing.json)
    1: [("timestral28m", "none", "realtime"), ("timesfm25", "none", "realtime"),
        ("timesfm25", "none", "standard"), ("chronos2", "none", "realtime"),
        ("timestral28m", "none", "standard"), ("chronos2", "none", "standard"),
        ("timestral209m", "none", "realtime"), ("timestral209m", "none", "standard"),
        ("chronos2", "past_only", "standard"), ("timestral28m", "known_future", "standard"),
        ("chronos2", "known_future", "standard")],
    2: [("timestral209m", "past_only", "standard"), ("timestral209m", "known_future", "standard")],
}
CHECK_T0 = pd.Timestamp("2023-01-02", tz="UTC")   # check/timing origins: both targets (T+1h, T+24h)
CHECK_T1 = pd.Timestamp("2024-12-30", tz="UTC")   # lie in the training period
BS_CANDIDATES = [16, 20, 32, 64]
TOL = 1e-4

log = logging.getLogger("fm")
EXIT_INPUT = 4          # unit exit code for an input-construction failure -> abort the whole batch


class InputError(RuntimeError):
    """Building model inputs failed: affects every unit, so the batch is aborted."""


def dataset_sha():
    h = hashlib.sha256()
    with open(C.DATASET, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def preflight():
    """Abort conditions checked before the batch and before every unit: the FM leakage
    check passed and the dataset is unchanged since it ran."""
    lk = C.RESULTS / "fm_leakage_check.json"
    if not lk.exists() or not json.loads(lk.read_text()).get("pass"):
        return "fm leakage check missing or not passed"
    if C.DATASET.stat().st_mtime > lk.stat().st_mtime:
        return "dataset modified after the fm leakage check"
    return None


def setup_logging(path=None):
    h = [logging.StreamHandler(sys.stdout)]
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        h.append(logging.FileHandler(path))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=h, force=True)


def out_config(config, variant):
    return config if variant == "standard" else f"{config}_realtime"


def unit_name(model, config, variant):
    return f"{model}__{out_config(config, variant)}"


def data():
    return pd.read_parquet(C.DATASET)


def check_origins(n, seed=0):
    T = pd.date_range(CHECK_T0, CHECK_T1, freq="1h", inclusive="left")
    rng = np.random.default_rng(seed)
    return T[np.sort(rng.choice(len(T), n, replace=False))]


def calls():
    return json.loads(CALLS.read_text())


def plan_for(model, config, variant, call_cfg=None):
    """[(L, {h_name: step index})] model calls per origin, and the batch size."""
    if variant == "realtime":
        plan = [(FI.pred_len("1h", "realtime"), {"1h": FI.target_step("1h", "realtime")})]
    else:
        one = call_cfg is not None and call_cfg["one_call"][f"{model}|{config}"]["use"]
        if one:
            plan = [(FI.pred_len("24h"), {"1h": FI.target_step("1h"), "24h": FI.target_step("24h")})]
        else:
            plan = [(FI.pred_len(h), {h: FI.target_step(h)}) for h in ("1h", "24h")]
    bs = (call_cfg or {}).get("batch_size", {}).get(unit_name(model, config, variant), 1)
    return plan, bs


def predict_window(m, df, T, L, config, variant, bs):
    """Quantile windows (n, L, 21) for origins T, bs origins per model call."""
    out = []
    for i in range(0, len(T), bs):
        try:
            X = FI.build_fm(df, T[i:i + bs], L, variant, arrays=FI.CONFIG_ARRAYS[config])
        except Exception as e:
            raise InputError(f"build_fm failed at {T[i]}: {e!r}") from e
        out.append(m.predict(X, L, config))
    return np.concatenate(out)


# ---------------------------------------------------------------- checks (training origins only)

def check_indexing(df):
    """Mock forecast = true price window: MAE 0 at the target step, > 0 when shifted by one."""
    res, ok = {}, True
    T = check_origins(20)
    cases = [("1h", "standard", FI.pred_len("1h")), ("24h", "standard", FI.pred_len("24h")),
             ("1h", "standard", FI.pred_len("24h")),          # 1 h target from the 101-step window
             ("1h", "realtime", FI.pred_len("1h", "realtime"))]
    for h, variant, L in cases:
        tf = task_frame(df, h, variant).set_index("origin").loc[T]
        assert (tf["period"] == "train").all()
        step = FI.target_step(h, variant)
        r = {}
        for shift in (0, 1):
            W = FI.window_truth(df, T, L, variant, shift)
            Q = np.repeat(W[:, :, None], len(M.LEVELS), axis=2)[:, step]      # extraction used by the driver
            r[f"mae_shift{shift}"] = float(np.abs(Q[:, M.LEVELS.tolist().index(0.5)] - tf["y"].to_numpy()).mean())
        r["target_start_ok"] = bool((tf["target_start"] == tf.index + HORIZONS[h] * pd.Timedelta(C.FREQ)).all())
        r["pass"] = r["mae_shift0"] == 0 and r["mae_shift1"] > 0 and r["target_start_ok"]
        ok &= r["pass"]
        res[f"{h}_{variant}_L{L}_step{step}"] = r
        log.info(f"indexing {h} {variant} L={L} step={step}: {r}")
    return {"pass": ok, "n_origins": len(T), "cases": res}


def check_timesfm_mapping(df):
    from .fm_models import TimesFM25
    m = TimesFM25("timesfm25")
    T = check_origins(5, seed=1)
    X = FI.build_fm(df, T, FI.pred_len("24h"), arrays=["target"])
    raw = m.raw(X, FI.pred_len("24h"))[:, FI.target_step("24h")]         # (5, 10)
    mapped = m.predict(X, FI.pred_len("24h"), "none")[:, FI.target_step("24h")]
    dec = raw[:, 1:10]
    q = lambda p: dec[:, int(round(p * 10)) - 1]                           # noqa: E731
    hand = np.empty((len(T), 21))
    for j, lv in enumerate(M.LEVELS):
        lv = round(float(lv), 2)
        if lv in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            hand[:, j] = q(lv)
        elif lv == 0.95:
            hand[:, j] = q(0.9) + 0.5 * (q(0.9) - q(0.8))
        elif lv == 0.99:
            hand[:, j] = q(0.9) + 0.9 * (q(0.9) - q(0.8))
        elif lv == 0.05:
            hand[:, j] = q(0.1) - 0.5 * (q(0.2) - q(0.1))
        elif lv == 0.01:
            hand[:, j] = q(0.1) - 0.9 * (q(0.2) - q(0.1))
        else:
            hand[:, j] = (q(lv - 0.05) + q(lv + 0.05)) / 2
    diff = float(np.abs(hand - mapped).max())
    table = {str(t): {"raw_mean_and_deciles": np.round(raw[i], 3).tolist(),
                      "mapped_21": np.round(mapped[i], 3).tolist()} for i, t in enumerate(T)}
    log.info(f"timesfm mapping: max |hand - mapped| = {diff}")
    return {"pass": diff < 1e-9, "max_abs_diff": diff, "origins": table}


def check_horizon_equivalence(df, m, model, config):
    """1 h target step from the 101-step call versus the separate 9-step call, one origin per call."""
    T = check_origins(20, seed=2)
    s = FI.target_step("1h")
    q9 = predict_window(m, df, T, FI.pred_len("1h"), config, "standard", 1)[:, s]
    q101 = predict_window(m, df, T, FI.pred_len("24h"), config, "standard", 1)[:, s]
    d = float(np.abs(np.sort(q9, 1) - np.sort(q101, 1)).max())
    log.info(f"horizon equivalence {model} {config}: max |diff| = {d:.3g}")
    return {"max_abs_diff": d, "use": d <= TOL, "n_origins": len(T)}


def check_batching(df, m, model, config, variant, plan):
    """Batched (bs origins per call) versus single calls on 64 training origins, at the target
    steps used and over the whole window; timing per origin for each batch size."""
    T = check_origins(64, seed=3)
    res = {}
    for L, steps in plan:
        t0 = time.time()
        single = predict_window(m, df, T, L, config, variant, 1)
        res_L = {"single_s_per_origin": (time.time() - t0) / len(T)}
        rep = predict_window(m, df, T[:8], L, config, variant, 1)
        res_L["repeat_identical"] = bool(np.array_equal(rep, single[:8]))
        for bs in BS_CANDIDATES:
            t0 = time.time()
            Tb = T[:20] if bs == 20 else T
            b = predict_window(m, df, Tb, L, config, variant, bs)
            sec = (time.time() - t0) / len(Tb)
            tgt = [steps[h] for h in steps]
            d_t = float(np.abs(b[:, tgt] - single[:len(Tb), tgt]).max())
            d_w = float(np.abs(b - single[:len(Tb)]).max())
            res_L[f"bs{bs}"] = {"max_abs_diff_target_steps": d_t, "max_abs_diff_window": d_w,
                                "s_per_origin": sec, "pass": d_t <= TOL}
        res[f"L{L}"] = res_L
    passing = [bs for bs in BS_CANDIDATES if all(r[f"bs{bs}"]["pass"] for r in res.values())]
    # Batching only if the 20-origin check passes; then the fastest of single calls and the passing sizes.
    best = 1
    if 20 in passing:
        cost = {1: sum(r["single_s_per_origin"] for r in res.values())}
        cost.update({bs: sum(r[f"bs{bs}"]["s_per_origin"] for r in res.values()) for bs in passing})
        best = min(cost, key=cost.get)
    log.info(f"batching {model} {config} {variant}: passing={passing}, chosen batch size={best}")
    return {"by_L": res, "passing": passing, "batch_size": best}


def run_checks():
    from . import fm_models as FM
    df = data()
    rep = {"indexing": check_indexing(df), "timesfm_mapping": check_timesfm_mapping(df),
           "horizon_equivalence": {}, "batching": {}}
    cfg = {"tolerance": TOL, "one_call": {}, "batch_size": {}}
    for model in FM.MODELS:
        m = FM.load(model)
        for config in FM.SETTINGS["models"][model]["configs"]:
            he = check_horizon_equivalence(df, m, model, config)
            rep["horizon_equivalence"][f"{model}|{config}"] = he
            cfg["one_call"][f"{model}|{config}"] = {"use": he["use"], "max_abs_diff": he["max_abs_diff"]}
            variants = ["standard"] + (["realtime"] if config == "none" else [])
            for variant in variants:
                plan, _ = plan_for(model, config, variant, cfg if variant == "standard" else None)
                b = check_batching(df, m, model, config, variant, plan)
                rep["batching"][unit_name(model, config, variant)] = b
                cfg["batch_size"][unit_name(model, config, variant)] = b["batch_size"]
        del m
    rep["pass"] = rep["indexing"]["pass"] and rep["timesfm_mapping"]["pass"]
    (C.RESULTS / "fm_checks.json").write_text(json.dumps(rep, indent=1, default=str))
    CALLS.write_text(json.dumps(cfg, indent=1))
    log.info(f"checks pass={rep['pass']}; call settings written to {CALLS}")
    return rep


# ---------------------------------------------------------------- one unit (own process)

def unit_origins(df, mode, variant, plan):
    """Origins and, per horizon, the task rows to keep."""
    hs = sorted({h for _, st in plan for h in st})
    tfs = {h: task_frame(df, h, variant) for h in hs}
    if mode == "test":
        keep = {h: tfs[h][tfs[h]["period"].isin(["test_a", "test_b"])] for h in hs}
    elif mode == "timing":
        T = check_origins(50, seed=4)
        keep = {h: tfs[h].set_index("origin").loc[T].reset_index() for h in hs}
    elif mode == "smoke":
        T = check_origins(6, seed=5)
        keep = {h: tfs[h].set_index("origin").loc[T].reset_index() for h in hs}
    else:
        raise ValueError(mode)
    if mode != "test":
        for h in hs:
            assert (keep[h]["period"] == "train").all()
    T = pd.DatetimeIndex(sorted(set().union(*[set(k["origin"]) for k in keep.values()])))
    return T, keep


def window_fallback(df, Tc, L, steps, need, variant, bs):
    """Calls for one plan entry: [(origins, L, steps, batch size), ...]. Origins whose L-step
    window runs past the end of the data grid (only possible with a one-call plan, L > the
    horizon's own h + 5) get a separate call per needed horizon with that horizon's own
    prediction length, one origin per call (DEVIATIONS.md entry 13). Raises InputError if
    even that window does not fit."""
    pa = df.index.get_indexer(Tc) - VARIANTS[variant]
    fits = pa + L < len(df)
    out = [(Tc[fits], L, steps, bs)]
    if fits.all():
        return out
    over = Tc[~fits]
    for h in steps:
        Th = pd.DatetimeIndex([t for t in over if t in need[h]])
        if len(Th) == 0:
            continue
        Lh = FI.pred_len(h, variant)
        if Lh >= L or ((df.index.get_indexer(Th) - VARIANTS[variant]) + Lh >= len(df)).any():
            raise InputError(f"{h} window past the grid end at {Th[0]} even with prediction length {Lh}")
        out.append((Th, Lh, {h: FI.target_step(h, variant)}, 1))
    return out


def run_unit(model, config, variant, mode, out_dir):
    from . import fm_models as FM
    df = data()
    call_cfg = calls()
    plan, bs = plan_for(model, config, variant, call_cfg)
    T, keep = unit_origins(df, mode, variant, plan)
    name = unit_name(model, config, variant)
    parts = Path(out_dir) / "parts" / name
    parts.mkdir(parents=True, exist_ok=True)
    chunk = CHUNK if mode == "test" else len(T)
    n_chunks = int(np.ceil(len(T) / chunk))
    todo = [k for k in range(n_chunks) if not (parts / f"chunk_{k:04d}.parquet").exists()]
    log.info(f"unit {name} ({mode}): {len(T)} origins, plan {[(L, st) for L, st in plan]}, batch size {bs}, "
             f"{n_chunks - len(todo)}/{n_chunks} chunks done")
    if not todo:
        return
    t_load = time.time()
    m = FM.load(model)
    load_s = time.time() - t_load
    for k in todo:
        Tk = T[k * chunk:(k + 1) * chunk]
        rows, cpu, wall = [], 0.0, 0.0
        n_fallback = 0
        for L, steps in plan:
            need = {h: set(keep[h]["origin"]) for h in steps}
            Tc = pd.DatetimeIndex([t for t in Tk if any(t in need[h] for h in steps)])
            if len(Tc) == 0:
                continue
            calls_k = window_fallback(df, Tc, L, steps, need, variant, bs)
            n_fallback += sum(len(g[0]) for g in calls_k[1:])
            for Tg, Lg, stg, bsg in calls_k:
                if len(Tg) == 0:
                    continue
                c0, w0 = time.process_time(), time.time()
                Qw = predict_window(m, df, Tg, Lg, config, variant, bsg)
                cpu += time.process_time() - c0
                wall += time.time() - w0
                if not np.isfinite(Qw).all():
                    bad = [str(t) for t in Tg[~np.isfinite(Qw).all(axis=(1, 2))]]
                    log.error(f"unit {name}: non-finite forecast at {bad[:5]}; unit stopped")
                    sys.exit(3)
                for h, s in stg.items():
                    sel = np.array([t in need[h] for t in Tg])
                    d = pd.DataFrame(Qw[sel, s], columns=M.QCOLS)
                    d.insert(0, "horizon", h)
                    d.insert(0, "origin", Tg[sel])
                    rows.append(d)
        part = pd.concat(rows, ignore_index=True)
        n_fc = len(part)
        meta = {"chunk": k, "n_forecasts": n_fc, "n_origins": len(Tk), "cpu_s": cpu, "wall_s": wall,
                "load_s": load_s, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                "threads": FM.SETTINGS["threads"], "batch_size": bs, "plan": [[L, st] for L, st in plan],
                "n_fallback_origins": n_fallback, "finished": pd.Timestamp.now(tz="UTC").isoformat()}
        tmp = parts / f".chunk_{k:04d}.tmp.parquet"
        part.to_parquet(tmp)
        (parts / f"chunk_{k:04d}.json").write_text(json.dumps(meta))
        os.replace(tmp, parts / f"chunk_{k:04d}.parquet")
        log.info(f"unit {name}: chunk {k + 1}/{n_chunks}, {n_fc} forecasts, cpu {cpu:.0f}s, wall {wall:.0f}s")


def spawn_unit(model, config, variant, mode, out_dir, logfile):
    env = {**os.environ, "OMP_NUM_THREADS": "8", "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(C.ROOT)}
    cmd = [sys.executable, "-m", "tsenergy.fm_run", "unit", "--model", model, "--config", config,
           "--variant", variant, "--mode", mode, "--out", str(out_dir)]
    with open(logfile, "a") as fh:
        r = subprocess.run(cmd, cwd=C.ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return r.returncode


# ---------------------------------------------------------------- merge and sanity

def merge_unit(df, model, config, variant, mode, out_dir):
    name = unit_name(model, config, variant)
    parts = Path(out_dir) / "parts" / name
    files = sorted(parts.glob("chunk_*.parquet"))
    if not files:
        return None, None
    P = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    metas = [json.loads(f.with_suffix(".json").read_text()) for f in files]
    plan, _ = plan_for(model, config, variant, calls())
    _, keep = unit_origins(df, mode, variant, plan)
    out = []
    for h, K in keep.items():
        p = P[P["horizon"] == h].set_index("origin")
        missing = int((~K["origin"].isin(p.index)).sum())
        if missing:
            return None, {"error": f"{missing} origins missing at {h}"}
        Q = p.loc[K["origin"], M.QCOLS].to_numpy(float)
        out.append(M.make_predictions(K, Q, model, out_config(config, variant)))
    pred = pd.concat(out, ignore_index=True)
    rt = {"cpu_s_per_forecast": sum(x["cpu_s"] for x in metas) / sum(x["n_forecasts"] for x in metas),
          "wall_s_per_forecast": sum(x["wall_s"] for x in metas) / sum(x["n_forecasts"] for x in metas),
          "peak_rss_mb": max(x["peak_rss_mb"] for x in metas), "threads": metas[0]["threads"],
          "batch_size": metas[0]["batch_size"], "plan": metas[0]["plan"], "n_forecasts": len(pred),
          "n_chunks": len(files)}
    return pred, rt


def sanity(batch, mode="test", out_dir=None):
    out_dir = Path(out_dir or PRED_DIR)
    df = data()
    xgb = None
    if mode == "test" and XGB_FILE.exists():
        xgb = pd.read_parquet(XGB_FILE)
        xgb = xgb[(xgb["model"] == "xgb_tuned") & (xgb["config"] == "all")]  # y, label per (origin, horizon)
    rep = {"batch": batch, "mode": mode, "units": {}, "pass": True}
    for model, config, variant in BATCHES[batch]:
        name = unit_name(model, config, variant)
        pred, rt = merge_unit(df, model, config, variant, mode, out_dir)
        if pred is None:
            rep["units"][name] = {"pass": False, "error": (rt or {}).get("error", "no output")}
            rep["pass"] = False
            continue
        plan, _ = plan_for(model, config, variant, calls())
        _, keep = unit_origins(df, mode, variant, plan)
        n_exp = sum(len(k) for k in keep.values())
        Q = pred[M.QCOLS].to_numpy(float)
        r = {
            "n_expected": n_exp, "n_rows": len(pred),
            "every_origin_once": bool(len(pred) == n_exp and not pred.duplicated(["origin", "horizon"]).any()),
            "no_nan_inf": bool(np.isfinite(Q).all() and np.isfinite(pred["p_spike"]).all()),
            "sorted_quantiles": bool((np.diff(Q, axis=1) >= 0).all()),
            "target_start_ok": bool((pred["target_start"] == pred["origin"] + pred["horizon"].map(HORIZONS)
                                     * pd.Timedelta(C.FREQ)).all()),
            "runtime": rt, "runtime_present": rt is not None and rt["cpu_s_per_forecast"] > 0,
        }
        if xgb is not None:
            mg = pred.merge(xgb[["origin", "horizon", "y", "label"]], on=["origin", "horizon"], how="left",
                            suffixes=("", "_xgb"))
            r["y_label_match_xgb"] = bool(mg["y_xgb"].notna().all() and (mg["y"] == mg["y_xgb"]).all()
                                          and (mg["label"] == mg["label_xgb"]).all())
        r["pass"] = all(v for k, v in r.items() if isinstance(v, bool))
        rep["units"][name] = r
        rep["pass"] &= r["pass"]
        if r["pass"]:
            pred.to_parquet(out_dir / f"{name}.parquet")
        log.info(f"sanity {name}: pass={r['pass']} rows={len(pred)}/{n_exp} "
                 f"cpu/forecast={rt['cpu_s_per_forecast']:.3f}s peak={rt['peak_rss_mb']:.0f}MB")
    dest = C.RESULTS / f"fm_batch{batch}_sanity.json" if mode == "test" else out_dir / f"fm_batch{batch}_sanity.json"
    dest.write_text(json.dumps(rep, indent=1, default=str))
    log.info(f"batch {batch} sanity pass={rep['pass']} -> {dest}")
    return rep


def run_batch(batch, mode="test", out_dir=None):
    out_dir = Path(out_dir or PRED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    logfile = (C.ROOT / "logs" / f"fm_batch{batch}.log") if mode == "test" else out_dir / "run.log"
    assert CALLS.exists(), "run `checks` first"
    failed = []
    err = preflight()
    sha0 = dataset_sha()
    log.info(f"batch {batch} preflight: {err or 'ok'}; dataset sha256 {sha0}")
    for model, config, variant in BATCHES[batch]:
        err = err or preflight() or (None if dataset_sha() == sha0 else "dataset changed during the run")
        if err:
            return abort(batch, mode, out_dir, err, failed)
        log.info(f"start {unit_name(model, config, variant)}")
        rc = spawn_unit(model, config, variant, mode, out_dir, logfile)
        if rc == EXIT_INPUT:
            return abort(batch, mode, out_dir, f"input construction failed in {unit_name(model, config, variant)}"
                         f" (see {logfile})", failed)
        if rc != 0:
            failed.append(unit_name(model, config, variant))
            log.error(f"unit {unit_name(model, config, variant)} failed (exit {rc}); continuing with the next unit")
    rep = sanity(batch, mode, out_dir)
    rep["failed_units"] = failed
    log.info(f"batch {batch} finished; failed units: {failed}")
    return rep


def abort(batch, mode, out_dir, reason, failed):
    """Stop the whole batch cleanly: finished chunks stay; `run --batch N` resumes."""
    rep = {"batch": batch, "aborted": True, "reason": reason, "failed_units": failed,
           "time": pd.Timestamp.now(tz="UTC").isoformat()}
    dest = C.RESULTS / f"fm_batch{batch}_abort.json" if mode == "test" else Path(out_dir) / f"fm_batch{batch}_abort.json"
    dest.write_text(json.dumps(rep, indent=1))
    log.error(f"batch {batch} ABORTED: {reason}; finished chunks kept, rerun the same command to resume -> {dest}")
    return rep


# ---------------------------------------------------------------- timing

def timing(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = data()
    res = {}
    n_test = {}
    for h in ("1h", "24h"):
        tf = task_frame(df, h)
        n_test[h] = set(tf.loc[tf["period"].isin(["test_a", "test_b"]), "origin"])
    for batch, units in BATCHES.items():
        for model, config, variant in units:
            name = unit_name(model, config, variant)
            rc = spawn_unit(model, config, variant, "timing", out_dir, Path(out_dir) / "timing.log")
            parts = Path(out_dir) / "parts" / name
            meta = json.loads((parts / "chunk_0000.json").read_text())
            plan, bs = plan_for(model, config, variant, calls())
            n_calls_timed = 50 * len(plan)
            if variant == "realtime":
                n_calls_test = len(n_test["1h"])
                n_fc_test = n_calls_test
            elif len(plan) == 1:
                n_calls_test = len(n_test["1h"] | n_test["24h"])
                n_fc_test = len(n_test["1h"]) + len(n_test["24h"])
            else:
                n_calls_test = len(n_test["1h"]) + len(n_test["24h"])
                n_fc_test = n_calls_test
            per_call = meta["wall_s"] / n_calls_timed
            res[name] = {"batch": batch, "exit": rc, "batch_size": bs, "plan": meta["plan"],
                         "wall_s_per_origin_call": per_call,
                         "cpu_s_per_forecast": meta["cpu_s"] / meta["n_forecasts"],
                         "wall_s_per_forecast": meta["wall_s"] / meta["n_forecasts"],
                         "peak_rss_mb": meta["peak_rss_mb"], "load_s": meta["load_s"],
                         "test_origin_calls": n_calls_test, "test_forecasts": n_fc_test,
                         "estimate_h": per_call * n_calls_test / 3600}
            log.info(f"timing {name}: {per_call:.3f} s per origin call, estimate {res[name]['estimate_h']:.2f} h")
    est = {b: sum(r["estimate_h"] for r in res.values() if r["batch"] == b) for b in BATCHES}
    out = {"units": res, "estimate_h_by_batch": est, "chunk_overhead_note": "model load per unit excluded"}
    (C.RESULTS / "fm_timing.json").write_text(json.dumps(out, indent=1, default=str))
    log.info(f"estimates: {est}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["checks", "timing", "run", "sanity", "unit"])
    ap.add_argument("--batch", type=int)
    ap.add_argument("--model")
    ap.add_argument("--config")
    ap.add_argument("--variant", default="standard")
    ap.add_argument("--mode", default="test", choices=["test", "smoke", "timing"])
    ap.add_argument("--out")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if a.cmd == "unit":
        setup_logging()
        try:
            run_unit(a.model, a.config, a.variant, a.mode, a.out or PRED_DIR)
        except InputError as e:
            log.error(f"unit {unit_name(a.model, a.config, a.variant)}: {e}")
            sys.exit(EXIT_INPUT)
        return
    setup_logging(C.ROOT / "logs" / f"fm_{a.cmd}.log")
    C.RESULTS.mkdir(exist_ok=True)
    if a.cmd == "checks":
        run_checks()
    elif a.cmd == "timing":
        timing(a.out)
    elif a.cmd == "run":
        run_batch(a.batch, a.mode, a.out)
    elif a.cmd == "sanity":
        sanity(a.batch, a.mode, a.out)


if __name__ == "__main__":
    main()
