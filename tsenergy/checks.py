"""Internal consistency checks and coverage reports. Uses only the dataset's own
sources (ENTSO-E 17.1.f, 12.1.g, 6.1.b and SMARD). Writes data/reports/."""
import json

import numpy as np
import pandas as pd

from . import availability as A
from . import config as C
from . import smard


def _check(ok, **detail):
    return {"pass": bool(ok), **detail}


def run(df, av, info, spans):
    R = {}
    idx = df.index
    month = idx.strftime("%Y-%m")

    # 1. grid
    exp = int((C.GRID_END - C.GRID_START) / pd.Timedelta(C.FREQ))
    R["grid_complete"] = _check(len(idx) == exp and idx.is_unique and idx.is_monotonic_increasing,
                                rows=len(idx), expected=exp)

    # 2. target gap shares per month (UTC)
    gaps = pd.DataFrame({
        "slots": df.groupby(month).size(),
        "up_gap_share": df["afrr_up_price_raw"].isna().groupby(month).mean().round(4),
        "down_gap_share": df["afrr_down_price_raw"].isna().groupby(month).mean().round(4),
        "up_and_down_gap_share": (df["afrr_up_price_raw"].isna() & df["afrr_down_price_raw"].isna())
        .groupby(month).mean().round(4),
    })
    gaps.index.name = "month_utc"
    gaps.to_csv(C.REPORTS / "target_gap_share_by_month.csv")
    period_gap = {}
    for p, (a, b) in {"history": (C.GRID_START, C.PERIODS["train"][0]), **C.PERIODS}.items():
        m = (idx >= a) & (idx < b)
        period_gap[p] = round(float(df.loc[m, "afrr_up_price_raw"].isna().mean()), 4)
    R["target_gap_share_by_period"] = period_gap

    # 3. coverage of every column per month
    cov = df.notna().groupby(month).mean().round(4)
    cov.to_csv(C.REPORTS / "coverage_by_month.csv")
    non_target = [c for c in df.columns if not c.startswith("afrr")]
    missing = {c: int(df[c].isna().sum()) for c in non_target if df[c].isna().any()}
    R["covariate_missing_slots"] = missing
    R["covariate_missing_detail"] = {
        c: sorted(set(idx[df[c].isna()].tz_convert(C.DE_TZ).strftime("%Y-%m-%d")))[:40] for c in missing}

    # 4. SMARD raw files: rows per local day 92 (spring) / 100 (autumn) / 96
    days = smard.raw_local_day_counts()
    dd = pd.to_datetime(days["day"])
    n_exp = []
    for d in dd:
        a = pd.Timestamp(d).tz_localize(C.DE_TZ)
        b = (pd.Timestamp(d) + pd.Timedelta("1D")).tz_localize(C.DE_TZ)
        n_exp.append(int((b - a) / pd.Timedelta("15min")))
    days["expected"] = n_exp
    bad = days[days.rows != days.expected]
    R["smard_rows_per_local_day"] = _check(bad.empty, days=len(days), mismatches=bad.astype(str).values.tolist()[:20])

    # 5. hourly native series constant within each native interval: values per hour
    for c in ("ch_load_fc", "flow_fr_ch", "flow_it_ch"):
        res = info.get(f"{c}_resolutions")
        R[f"native_resolution_{c}"] = res

    # 6. ENTSO-E curve type A03 fills (values repeated for missing positions)
    R["curve_fill_counts"] = {k: v for k, v in info.items() if k.endswith("_curve_fill")}

    # 7. non-negativity and ranges
    rng = {}
    for c in ["de_wind_onshore_da", "de_wind_offshore_da", "de_solar_da", "de_wind_onshore_act",
              "de_wind_offshore_act", "de_solar_act", "de_load_fc", "ch_load_fc"] + \
             [f"flow_{k}_ch" for k in C.NEIGHBOURS] + [f"flow_ch_{k}" for k in C.NEIGHBOURS]:
        s = df[c]
        rng[c] = {"min": round(float(s.min()), 2), "p50": round(float(s.median()), 2),
                  "max": round(float(s.max()), 2), "n_negative": int((s < 0).sum())}
    R["ranges_MW"] = rng
    R["non_negative"] = _check(all(v["n_negative"] == 0 for v in rng.values()),
                               negatives={k: v["n_negative"] for k, v in rng.items() if v["n_negative"]})
    R["plausible_maxima"] = _check(
        rng["de_wind_onshore_act"]["max"] < 70000 and rng["de_wind_offshore_act"]["max"] < 12000
        and rng["de_solar_act"]["max"] < 90000 and 3000 < rng["ch_load_fc"]["p50"] < 12000
        and 30000 < rng["de_load_fc"]["p50"] < 80000)

    # 8. time alignment: best lag (-8..8 quarter-hours) of actual vs day-ahead forecast is 0,
    #    and the mean diurnal solar peak lies at 12:00-14:00 local (Europe/Berlin)
    lags = {}
    for t in ("wind_onshore", "wind_offshore", "solar"):
        a, f = df[f"de_{t}_act"], df[f"de_{t}_da"]
        cc = {k: a.corr(f.shift(k)) for k in range(-8, 9)}
        lags[t] = int(max(cc, key=cc.get))
    hb = idx.tz_convert(C.DE_TZ)
    peak = {c: int(df[c].groupby(hb.hour).mean().idxmax()) for c in ("de_solar_act", "de_solar_da")}
    # Solar has a sharp diurnal shape and identifies a time shift; the wind cross-correlation is
    # nearly flat across +-1 quarter-hour and is reported only.
    R["alignment"] = _check(lags["solar"] == 0 and all(12 <= v <= 14 for v in peak.values()),
                            best_lag_quarter_hours=lags, solar_peak_local_hour=peak)
    night = (hb.hour >= 0) & (hb.hour < 3)
    R["solar_act_00_03_local_MW_quantiles_by_year"] = {
        str(y): df.loc[night & (idx.year == y), "de_solar_act"].quantile([0.5, 0.99]).round(2).tolist()
        for y in sorted(set(idx.year))}

    # 9. day-ahead forecast vs actual: correlation per year
    corr = {}
    for t in ("wind_onshore", "wind_offshore", "solar"):
        a, f = df[f"de_{t}_act"], df[f"de_{t}_da"]
        corr[t] = {str(y): round(float(a[idx.year == y].corr(f[idx.year == y])), 4) for y in sorted(set(idx.year))}
    R["da_vs_actual_corr"] = corr
    R["da_vs_actual_corr_min_0.85"] = _check(min(v for d in corr.values() for v in d.values()) > 0.85)
    err = df["de_ws_error"]
    R["ws_error_identity"] = _check(np.allclose(
        err.dropna(), (df[["de_wind_onshore_act", "de_wind_offshore_act", "de_solar_act"]].sum(axis=1)
                       - df[["de_wind_onshore_da", "de_wind_offshore_da", "de_solar_da"]].sum(axis=1))[err.notna()]))

    # 10. flows: share of slots with both directions non-zero; net flow identity
    R["flows_both_directions_nonzero_share"] = {
        k: round(float(((df[f"flow_{k}_ch"] > 0) & (df[f"flow_ch_{k}"] > 0)).mean()), 4) for k in C.NEIGHBOURS}
    R["net_flow_identity"] = _check(all(np.allclose(
        df[f"net_flow_{k}"].dropna(), (df[f"flow_{k}_ch"] - df[f"flow_ch_{k}"]).dropna()) for k in C.NEIGHBOURS))
    # hourly series constant within the hour
    hourly_ok = {}
    for c in ("ch_load_fc", "flow_fr_ch", "flow_ch_fr", "flow_it_ch", "flow_ch_it"):
        h = df[c].groupby(idx.floor("h")).nunique()
        hourly_ok[c] = int((h > 1).sum())
    R["hours_with_varying_values"] = hourly_ok

    # 11. aFRR prices
    up, dn = df["afrr_up_price_raw"], df["afrr_down_price_raw"]
    R["afrr_price_stats"] = {
        "up": {"n": int(up.notna().sum()), "min": float(up.min()), "p50": float(up.median()),
               "p90": float(up.quantile(0.9)), "p99": float(up.quantile(0.99)), "max": float(up.max()),
               "n_negative": int((up < 0).sum()), "n_zero": int((up == 0).sum())},
        "down": {"n": int(dn.notna().sum()), "min": float(dn.min()), "p50": float(dn.median()),
                 "max": float(dn.max()), "n_negative": int((dn < 0).sum())},
        "afrr_attrs": info.get("afrr_attrs"),
        "resolutions_up": info.get("afrr_up_price_raw_resolutions"),
    }
    R["afrr_fill_consistency"] = _check(
        bool(((df["afrr_up_gap"] == 1) == up.isna()).all() and (df.loc[up.isna(), "afrr_up_price"] == 0).all()
             and np.allclose(df.loc[up.notna(), "afrr_up_price"], up.dropna())))

    # 12. availability sanity
    da_lead = (pd.Series(idx, index=idx) - av["de_solar_da"]) / pd.Timedelta("1h")
    R["da_publication_lead_hours"] = _check(da_lead.min() >= 6, min=float(da_lead.min()), max=float(da_lead.max()))
    lag = {c: float(((av[c] - pd.Series(idx, index=idx)) / pd.Timedelta("1min")).min())
           for c, (r, _, _) in A.RULES.items() if r == "end+1h"}
    R["end+1h_min_minutes_after_start"] = _check(min(lag.values()) >= 75, minutes=lag)
    hourly_lag = ((av["ch_load_fc"] - pd.Series(idx, index=idx)) / pd.Timedelta("1min"))
    R["ch_load_fc_availability_minutes_after_start"] = sorted(hourly_lag.unique().astype(int).tolist())[:10]

    # 13. 24 h stratum on full-hour origins (target in a period)
    T = pd.date_range(C.PERIODS["train"][0] - pd.Timedelta("24h"),
                      C.PERIODS["test_b"][1] - pd.Timedelta("24h"), freq="h", inclusive="left", tz="UTC")
    pub = A.published_24h(T)
    lh = T.tz_convert(C.LOCAL_TZ).hour
    by_hour = pd.crosstab(lh, pub)
    in_rule = (lh >= 18) & (lh <= 23)
    mism = np.asarray(pub != in_rule)
    exc = T[mism].tz_convert(C.LOCAL_TZ)

    def spring_saturday_23(e):
        sunday = pd.Timestamp(e.date()) + pd.Timedelta("1D")  # calendar arithmetic, naive
        length = (sunday + pd.Timedelta("1D")).tz_localize(C.LOCAL_TZ) - sunday.tz_localize(C.LOCAL_TZ)
        return e.hour == 23 and e.weekday() == 5 and length == pd.Timedelta("23h")

    def autumn_sunday_00(e):
        day = pd.Timestamp(e.date())
        length = (day + pd.Timedelta("1D")).tz_localize(C.LOCAL_TZ) - day.tz_localize(C.LOCAL_TZ)
        return e.hour == 0 and e.weekday() == 6 and length == pd.Timedelta("25h")

    # Under the rule, besides 18:00-23:00: 23:00 on spring Saturdays is not published (target
    # on Monday) and 00:00 on autumn Sundays is published (target 23:00 on the same 25 h day).
    pub_a = np.asarray(pub)
    R["stratum_24h"] = _check(
        all((spring_saturday_23(e) and not p) or (autumn_sunday_00(e) and p) for e, p in zip(exc, pub_a[mism])),
        published=int(np.asarray(pub).sum()), origins=len(T),
        published_by_local_hour={int(k): int(v) for k, v in by_hour[True].items()} if True in by_hour else {},
        exceptions=[str(e) for e in exc])

    R["pricetype_spans"] = spans.to_dict(orient="records")
    (C.REPORTS / "checks.json").write_text(json.dumps(R, indent=1, default=str))
    return R
