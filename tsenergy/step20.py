"""Step 20: training-period price statistics requested in review (post hoc, DEVIATIONS.md
entry 17), from the dataset's target series only (no model runs, no predictions).
Writes to results/final/step20/.

  python -m tsenergy.step20

train_price_stats.csv: the statistics of step 17 A5 (mean, SD, median, P99, spikes, gap share,
monthly median of the 90-day P90 threshold) for the training period, whole period and per
month (UTC), gap-filled series as everywhere else.
price_sd_windows.csv: standard deviation of the gap-filled target price over fixed windows
(target interval start in UTC, [start, end))."""
import json

import pandas as pd

from . import config as C
from .step17 import price_stats

WINDOWS = [("2023-01-01", "2024-01-01"), ("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"),
           ("2025-01-01", "2025-03-01"), ("2025-01-01", "2026-01-01"), ("2026-01-01", "2026-10-01")]


def sd_windows(price):
    rows = []
    for a, b in WINDOWS:
        m = (price.index >= pd.Timestamp(a, tz="UTC")) & (price.index < pd.Timestamp(b, tz="UTC"))
        x = price[m]
        rows.append({"start": a, "end_exclusive": b, "n_intervals": int(m.sum()), "sd": x.std(ddof=1), "mean": x.mean()})
    return pd.DataFrame(rows)


def run(final=None, dataset=None, log=print):
    out = (final or C.RESULTS / "final") / "step20"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(dataset or C.DATASET, columns=["afrr_up_price", "afrr_up_gap"])
    ps, thr = price_stats(df, periods=["train"])
    ps.to_csv(out / "train_price_stats.csv", index=False)
    thr.to_csv(out / "train_threshold_points.csv", index=False)
    w = sd_windows(df["afrr_up_price"])
    w.to_csv(out / "price_sd_windows.csv", index=False)
    log(f"step20: written to {out}")
    log(json.dumps(w.round(1).to_dict(orient="records")))
    return ps, w


if __name__ == "__main__":
    run()
