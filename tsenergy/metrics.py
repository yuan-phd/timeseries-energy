"""Shared prediction schema, spike probability and evaluation metrics
(ANALYSIS_PLAN.md sections 6 and 7), paired day-block bootstrap and Holm correction."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config as C

LEVELS = np.array(C.QUANTILES)
QCOLS = [f"q{int(round(t * 100)):02d}" for t in LEVELS]  # q01, q05, ..., q95, q99
P_MIN, P_MAX = 0.01, 0.99
SCHEMA = (["origin", "horizon", "target_start", "period", "stratum", "y", "label", "gap",
           "thr_known"] + QCOLS + ["p_spike", "model", "config"])
CENTRAL = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98]
TOPK = [0.05, 0.10]


def _lvl(t):
    return int(np.argmin(np.abs(LEVELS - t)))


# ---------------------------------------------------------------- spike probability

def spike_prob(Q, thr):
    """P(price > thr) = 1 - F(thr), F the linear interpolation of the CDF through the
    points (q_tau, tau). Below q0.01 F = 0.01; at or above q0.99 F = 0.99. With equal
    quantiles F counts all quantiles <= thr (right-continuous). Q must be sorted per row."""
    Q = np.asarray(Q, float)
    thr = np.asarray(thr, float)
    n, m = Q.shape
    j = (Q <= thr[:, None]).sum(axis=1)  # number of quantiles <= thr
    F = np.empty(n)
    F[j == 0] = LEVELS[0]
    F[j == m] = LEVELS[-1]
    mid = (j > 0) & (j < m)
    i = j[mid] - 1  # last quantile <= thr; the next one is > thr
    r = np.flatnonzero(mid)
    qi, qn = Q[r, i], Q[r, i + 1]
    F[mid] = LEVELS[i] + (LEVELS[i + 1] - LEVELS[i]) * (thr[mid] - qi) / (qn - qi)
    return np.clip(1.0 - F, P_MIN, P_MAX)


def make_predictions(task, Q, model, config):
    """task: rows of task.task_frame (aligned with Q). Sorts quantiles per forecast."""
    Q = np.sort(np.asarray(Q, float), axis=1)
    out = task[["origin", "horizon", "target_start", "period", "stratum", "y", "label", "gap",
                "thr_known"]].reset_index(drop=True).copy()
    out[QCOLS] = Q
    out["p_spike"] = spike_prob(Q, out["thr_known"].to_numpy())
    out["model"] = model
    out["config"] = config
    return out[SCHEMA]


# ---------------------------------------------------------------- metrics

def pinball(y, Q):
    """Pinball loss per row and level, shape (n, 21)."""
    d = np.asarray(y, float)[:, None] - Q
    return np.maximum(LEVELS * d, (LEVELS - 1) * d)


def crps(y, Q):
    """Per-row CRPS approximated as twice the mean pinball loss over the 21 levels."""
    return 2.0 * pinball(y, Q).mean(axis=1)


def precision_at_top(score, label, frac):
    """Precision among the top frac of origins by score, k = round(frac * n) (half up).
    Ties at the cut-off count at their expected precision under random tie-breaking."""
    score = np.asarray(score, float)
    label = np.asarray(label, float)
    n = len(score)
    k = max(1, int(np.floor(frac * n + 0.5)))
    s_k = np.sort(score)[::-1][k - 1]
    above = score > s_k
    tie = score == s_k
    need = k - above.sum()
    pos = label[above].sum() + need * label[tie].mean()
    return pos / k


def average_precision(label, p):
    if label.sum() == 0:
        return np.nan
    return average_precision_score(label, p)


def point_metrics(y, label, Q, p, p_ref=None):
    """All section 7 accuracy metrics on one sample. p_ref: climatology spike probability on
    the same rows (Brier skill score reference)."""
    y = np.asarray(y, float)
    label = np.asarray(label, int)
    base = label.mean()
    ap = average_precision(label, p)
    brier = np.mean((p - label) ** 2)
    out = {
        "n": len(y), "n_spikes": int(label.sum()), "base_rate": base,
        "pr_auc": ap, "lift": ap / base if base > 0 else np.nan,
        "brier": brier,
        "crps": crps(y, Q).mean(),
        "mae_median": np.abs(y - Q[:, _lvl(0.5)]).mean(),
        "cov_10_90": np.mean((Q[:, _lvl(0.1)] <= y) & (y <= Q[:, _lvl(0.9)])),
        "cov_5_95": np.mean((Q[:, _lvl(0.05)] <= y) & (y <= Q[:, _lvl(0.95)])),
    }
    if p_ref is not None:
        b_ref = np.mean((p_ref - label) ** 2)
        out["brier_clim"] = b_ref
        out["bss"] = 1.0 - brier / b_ref if b_ref > 0 else np.nan
    for c in CENTRAL:
        lo, hi = _lvl((1 - c) / 2), _lvl((1 + c) / 2)
        out[f"rel_{int(round(c * 100))}"] = np.mean((Q[:, lo] <= y) & (y <= Q[:, hi]))
    for f in TOPK:
        out[f"prec_top{int(round(f * 100))}"] = precision_at_top(p, label, f)
    return out


# ---------------------------------------------------------------- bootstrap

def block_ids(target_start, block_days, period_start=None):
    """Blocks of UTC calendar days of the target: block_days = 1 (primary) or 7."""
    d = pd.DatetimeIndex(target_start).tz_convert("UTC").floor("D")
    d0 = d.min() if period_start is None else pd.Timestamp(period_start).floor("D")
    day = ((d - d0) / pd.Timedelta("1D")).astype(int)
    return np.asarray(day // block_days)


def bootstrap_indices(blocks, n_boot=1000, seed=0):
    """Paired block bootstrap: yields row-index arrays, identical for every model given the
    same blocks and seed. Blocks are drawn with replacement, as many as there are blocks."""
    blocks = np.asarray(blocks)
    uniq, inv = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(inv == b) for b in range(len(uniq))]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([members[b] for b in draw])


def percentile_ci(samples, alpha=0.05):
    s = np.asarray(samples, float)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return np.nan, np.nan
    return float(np.percentile(s, 100 * alpha / 2)), float(np.percentile(s, 100 * (1 - alpha / 2)))


def bootstrap_p(diffs):
    """Two-sided bootstrap p-value of a paired difference: 2 * min(P(d <= 0), P(d >= 0))."""
    d = np.asarray(diffs, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return np.nan
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def holm(pvals):
    """Holm step-down adjusted p-values (NaNs are passed through and not counted)."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m = len(ok)
    order = ok[np.argsort(p[ok], kind="stable")]
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out
