"""Zero-shot foundation-model wrappers (ANALYSIS_PLAN.md section 6; settings in
configs/fm_models.json and DEVIATIONS.md). Every wrapper takes the arrays of
fm_inputs.build_fm for a batch of origins and returns quantiles of shape (n, L, 21) at the
plan's levels for the whole prediction window (unsorted; sorting is done by
metrics.make_predictions). Heavy libraries are imported lazily so that this module (and
the TimesFM level mapping) can be imported in the analysis environment."""
import json
import os

import numpy as np

from . import config as C
from .metrics import LEVELS

SETTINGS = json.loads((C.CONFIGS / "fm_models.json").read_text())
MODELS = list(SETTINGS["models"])
TIMESFM_DECILES = np.round(np.arange(0.1, 0.91, 0.1), 2)


def timesfm_levels(dec):
    """Plan section 6: deciles (..., 9) at 0.1 .. 0.9 -> 21 levels (..., 21).
    0.15, 0.25, ..., 0.85: linear interpolation between neighbouring deciles;
    q0.95 = q0.90 + 0.5 (q0.90 - q0.80), q0.99 = q0.90 + 0.9 (q0.90 - q0.80),
    q0.05 = q0.10 - 0.5 (q0.20 - q0.10), q0.01 = q0.10 - 0.9 (q0.20 - q0.10)."""
    dec = np.asarray(dec, float)
    d = {round(0.1 * (i + 1), 2): dec[..., i] for i in range(9)}
    out = {}
    for lv in LEVELS:
        lv = round(float(lv), 2)
        if lv in d:
            out[lv] = d[lv]
        elif lv == 0.95:
            out[lv] = d[0.9] + 0.5 * (d[0.9] - d[0.8])
        elif lv == 0.99:
            out[lv] = d[0.9] + 0.9 * (d[0.9] - d[0.8])
        elif lv == 0.05:
            out[lv] = d[0.1] - 0.5 * (d[0.2] - d[0.1])
        elif lv == 0.01:
            out[lv] = d[0.1] - 0.9 * (d[0.2] - d[0.1])
        else:  # 0.15 .. 0.85
            lo, hi = round(lv - 0.05, 2), round(lv + 0.05, 2)
            out[lv] = 0.5 * (d[lo] + d[hi])
    return np.stack([out[round(float(lv), 2)] for lv in LEVELS], axis=-1)


def setup_torch():
    import torch
    th = SETTINGS["threads"]
    torch.set_num_threads(th)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    return torch


def snapshot(name):
    from huggingface_hub import snapshot_download
    m = SETTINGS["models"][name]
    return snapshot_download(m["repo"], revision=m["revision"], local_files_only=True)


class Timestral:
    def __init__(self, name):
        from timestral import TimestralForecaster
        self.name = name
        self.opts = SETTINGS["models"][name]["options"]
        self.f = TimestralForecaster.from_pretrained(snapshot(name), device="cpu",
                                                     quantile_real_cap_k=self.opts["quantile_real_cap_k"],
                                                     per_shot_horizon_patches=self.opts["per_shot_horizon_patches"])
        assert tuple(np.round(self.f.quantile_levels, 2)) == tuple(np.round(LEVELS, 2))

    def predict(self, X, L, config):
        kw = {}
        if config == "past_only":
            kw["past_covariates"] = X["past"]
        if config == "known_future":
            kw["known_covariates"] = X["known"]
            kw["categorical_known_covariates"] = X["cal"]
        fc = self.f.forecast(X["target"][:, None, :], L, symmetric_averaging=self.opts["symmetric_averaging"],
                             clip_nonnegative=self.opts["clip_nonnegative"], **kw)
        return fc.quantiles[:, 0].double().cpu().numpy()          # (n, L, 21)


class Chronos2:
    def __init__(self, name):
        from chronos import Chronos2Pipeline
        self.name = name
        self.opts = SETTINGS["models"][name]["options"]
        self.p = Chronos2Pipeline.from_pretrained(snapshot(name), device_map="cpu", dtype="float32")
        assert tuple(np.round(self.p.quantiles, 2)) == tuple(np.round(LEVELS, 2))

    @staticmethod
    def _cal(x):
        return np.char.mod("%d", x.astype(int)).astype(str)

    def inputs(self, X, L, config):
        from .fm_inputs import CAL, CTX, DA, PAST
        out = []
        for i in range(len(X["target"])):
            d = {"target": X["target"][i]}
            if config == "past_only":
                d["past_covariates"] = {c: X["past"][i, j] for j, c in enumerate(PAST)}
            if config == "known_future":
                pc, fc = {}, {}
                for j, c in enumerate(DA):
                    pc[c], fc[c] = X["known"][i, j, :CTX], X["known"][i, j, CTX:]
                for j, c in enumerate(CAL):
                    pc[c], fc[c] = self._cal(X["cal"][i, j, :CTX]), self._cal(X["cal"][i, j, CTX:])
                d["past_covariates"], d["future_covariates"] = pc, fc
            out.append(d)
        return out

    def predict(self, X, L, config):
        n = len(X["target"])
        n_cov = {"none": 0, "past_only": 6, "known_future": 7}[config]
        q, _ = self.p.predict_quantiles(self.inputs(X, L, config), prediction_length=L,
                                        quantile_levels=[float(v) for v in LEVELS],
                                        batch_size=n * (1 + n_cov), cross_learning=self.opts["cross_learning"])
        return np.stack([t[0].double().cpu().numpy() for t in q])   # (n, L, 21)


class TimesFM25:
    def __init__(self, name):
        import timesfm
        self.name = name
        self.opts = SETTINGS["models"][name]["options"]
        self.timesfm = timesfm
        self.m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(snapshot(name), torch_compile=False)
        self.compiled_bs = None

    def _compile(self, bs):
        if self.compiled_bs != bs:
            o = self.opts
            self.m.compile(self.timesfm.ForecastConfig(
                max_context=o["max_context"], max_horizon=o["max_horizon"], normalize_inputs=o["normalize_inputs"],
                use_continuous_quantile_head=o["use_continuous_quantile_head"],
                force_flip_invariance=o["force_flip_invariance"], infer_is_positive=o["infer_is_positive"],
                fix_quantile_crossing=o["fix_quantile_crossing"], per_core_batch_size=bs))
            self.compiled_bs = bs

    def raw(self, X, L):
        """(n, L, 10): index 0 mean, 1..9 deciles 0.1..0.9."""
        n = len(X["target"])
        self._compile(n)
        _, q = self.m.forecast(horizon=L, inputs=[x.astype(float) for x in X["target"]])
        return np.asarray(q, float)

    def predict(self, X, L, config):
        assert config == "none"
        return timesfm_levels(self.raw(X, L)[..., 1:10])


def load(name):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    setup_torch()
    kind = SETTINGS["models"][name]["kind"]
    return {"timestral": Timestral, "chronos2": Chronos2, "timesfm25": TimesFM25}[kind](name)
