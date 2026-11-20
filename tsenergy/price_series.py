"""Released target price series for the data-overview figure of the paper (Step 24).

  python -m tsenergy.price_series

Writes results/final/price_series/afrr_up_price_15min.csv from the dataset's target column
only (ENTSO-E 17.1.f, Switzerland, aFRR up, gap-filled; no other input series): one row per
15-minute interval with start in the training and test periods (2023-01-01 to 2026-09-30, UTC).

Columns: interval_start (UTC), price (EUR/MWh, gaps = 0), gap (1 if the 17.1.f value was
missing), threshold (90th percentile of the 8,640 prices with start in [t - 90 d, t),
task.threshold_series) and label (price > threshold: the spike label of the interval if it
were a target)."""
import pandas as pd

from . import config as C
from .task import threshold_series

OUT = C.RESULTS / "final" / "price_series" / "afrr_up_price_15min.csv"


def series(df):
    price = df["afrr_up_price"].astype(float)
    thr = threshold_series(price)
    t0, t1 = C.PERIODS["train"][0], C.PERIODS["test_b"][1]
    m = (df.index >= t0) & (df.index < t1)
    out = pd.DataFrame({"interval_start": df.index[m], "price": price[m].to_numpy(),
                        "gap": df["afrr_up_gap"][m].to_numpy().astype(int), "threshold": thr[m].to_numpy()})
    assert out["threshold"].notna().all()
    out["label"] = (out["price"] > out["threshold"]).astype(int)
    return out


def run(out=OUT, dataset=None, log=print):
    df = pd.read_parquet(dataset or C.DATASET, columns=["afrr_up_price", "afrr_up_gap"])
    s = series(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(out, index=False, float_format="%.10g")
    log(f"price_series: {len(s)} rows, {int(s.label.sum())} above threshold, written to {out}")
    return s


if __name__ == "__main__":
    run()
