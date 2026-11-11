"""Rebuild the dataset: fetch raw data, merge on the 15-minute UTC grid, write
availability times and reports.

    python -m tsenergy.build                 # fetch what is missing, rebuild
    python -m tsenergy.build --from-scratch  # delete data/ first

Outputs (all under data/, never committed):
    raw/entsoe/<query>/*.xml, raw/smard/*.zip + manifest.json
    dataset.parquet        one row per 15-minute interval (UTC start)
    availability.parquet   per row and column: UTC time the value becomes available
    availability_rules.csv column-level availability table
    reports/               gap shares, consistency checks, PriceType inventory
"""
import argparse
import json
import platform
import shutil

import holidays
import numpy as np
import pandas as pd

from . import availability as A
from . import checks
from . import config as C
from . import entsoe, pricetype, smard


def log(msg):
    print(msg, flush=True)


def to_grid(ser, grid):
    """Native intervals (index start, columns end/value) -> 15-minute grid.
    Returns (value, native_end) Series on the grid; slots not covered are NaN/NaT."""
    s = ser.reset_index().rename(columns={"start": "nstart"}).sort_values("nstart")
    g = pd.DataFrame({"t": grid})
    m = pd.merge_asof(g, s, left_on="t", right_on="nstart", direction="backward")
    inside = m["t"] < m["end"]
    val = m["value"].where(inside)
    end = m["end"].where(inside)
    return pd.Series(val.to_numpy(), index=grid), pd.Series(pd.DatetimeIndex(end), index=grid)


def build_entsoe(grid, info):
    out, ends = {}, {}
    pts, attrs = entsoe.parse_all("afrr_price")
    info["afrr_attrs"] = {c: sorted(attrs[c].dropna().unique().tolist()) for c in
                          ("businessType", "flowDirection.direction", "curveType")}
    for d, col in (("A01", "afrr_up_price_raw"), ("A02", "afrr_down_price_raw")):
        ser = entsoe.to_series(pts, col, key=lambda p, d=d: p["flowDirection.direction"] == d)
        info[f"{col}_curve_fill"] = int(ser.curve_fill.sum())
        info[f"{col}_resolutions"] = sorted(ser.resolution.unique().tolist())
        out[col], ends[col] = to_grid(ser, grid)
    for q in [k for k in entsoe.QUERIES if k.startswith("flow_")] + ["ch_load_fc"]:
        pts, _ = entsoe.parse_all(q)
        ser = entsoe.to_series(pts, q)
        info[f"{q}_curve_fill"] = int(ser.curve_fill.sum())
        info[f"{q}_resolutions"] = (ser.groupby(ser.index.strftime("%Y-%m")).resolution
                                    .agg(lambda r: ",".join(sorted(set(r)))).value_counts().to_dict())
        out[q], ends[q] = to_grid(ser, grid)
    for k in C.NEIGHBOURS:
        out[f"net_flow_{k}"] = out[f"flow_{k}_ch"] - out[f"flow_ch_{k}"]
        ends[f"net_flow_{k}"] = pd.concat([ends[f"flow_{k}_ch"], ends[f"flow_ch_{k}"]], axis=1).max(axis=1)
    return out, ends


def calendar(grid):
    local = grid.tz_convert(C.LOCAL_TZ)
    ch = holidays.Switzerland(years=range(grid[0].year - 1, grid[-1].year + 2))
    return {
        "cal_hour": pd.Series(local.hour, index=grid),
        "cal_weekday": pd.Series(local.day_of_week, index=grid),
        "cal_month": pd.Series(local.month, index=grid),
        "cal_holiday": pd.Series([d in ch for d in local.date], index=grid).astype("int8"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-scratch", action="store_true", help="delete data/ and download everything")
    ap.add_argument("--no-fetch", action="store_true", help="use raw files already on disk")
    a = ap.parse_args(argv)
    if a.from_scratch and C.DATA.exists():
        shutil.rmtree(C.DATA)
    for p in (C.RAW_ENTSOE, C.RAW_SMARD, C.REPORTS):
        p.mkdir(parents=True, exist_ok=True)

    if not a.no_fetch:
        log("fetch ENTSO-E")
        for q in entsoe.QUERIES:
            entsoe.fetch(q, log=log)
        log("fetch SMARD")
        smard.fetch(log=log)

    grid = pd.date_range(C.GRID_START, C.GRID_END, freq=C.FREQ, inclusive="left", name="start")
    info = {}
    log("parse ENTSO-E")
    ent, ends = build_entsoe(grid, info)
    log("parse SMARD")
    sm = smard.parse_all().reindex(grid)

    df = pd.DataFrame(index=grid)
    df["afrr_up_price_raw"] = ent["afrr_up_price_raw"]
    df["afrr_up_gap"] = df["afrr_up_price_raw"].isna().astype("int8")
    df["afrr_up_price"] = df["afrr_up_price_raw"].fillna(0.0)
    df["afrr_down_price_raw"] = ent["afrr_down_price_raw"]
    for c in C.SMARD_SERIES:
        df[c] = sm[c]
    df["de_ws_error"] = (df[["de_wind_onshore_act", "de_wind_offshore_act", "de_solar_act"]].sum(axis=1, min_count=3)
                         - df[["de_wind_onshore_da", "de_wind_offshore_da", "de_solar_da"]].sum(axis=1, min_count=3))
    df["ch_load_fc"] = ent["ch_load_fc"]
    for k in C.NEIGHBOURS:
        for c in (f"flow_{k}_ch", f"flow_ch_{k}", f"net_flow_{k}"):
            df[c] = ent[c]
    for c, s in calendar(grid).items():
        df[c] = s
    df = df[list(A.RULES)]

    native_end = {"ch_load_fc": ends["ch_load_fc"]}
    for k in C.NEIGHBOURS:
        for c in (f"flow_{k}_ch", f"flow_ch_{k}", f"net_flow_{k}"):
            native_end[c] = ends[c]
    av = A.availability_times(grid, native_end)
    # where the value is missing, its native end is unknown: fall back to the 15-minute end
    fallback = pd.Series(grid + pd.Timedelta(C.FREQ), index=grid) + A.LAG
    for c in av.columns:
        av[c] = av[c].fillna(fallback)

    df.to_parquet(C.DATASET)
    av.to_parquet(C.AVAILABILITY)
    rules = pd.DataFrame([{"column": c, "rule": r, "role": role, "source": src}
                          for c, (r, role, src) in A.RULES.items()])
    rules.to_csv(C.DATA / "availability_rules.csv", index=False)

    log("PriceType inventory")
    _, spans = pricetype.inventory()
    log("checks")
    res = checks.run(df, av, info, spans)
    meta = {
        "built_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "rows": len(df), "grid_start": str(grid[0]), "grid_end_exclusive": str(C.GRID_END),
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "holidays": holidays.__version__, "info": info,
        "checks_failed": [k for k, v in res.items() if isinstance(v, dict) and v.get("pass") is False],
    }
    (C.REPORTS / "build_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log(json.dumps({"rows": len(df), "checks_failed": meta["checks_failed"]}))


if __name__ == "__main__":
    main()
