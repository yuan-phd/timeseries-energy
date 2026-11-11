"""ENTSO-E Transparency Platform: fetch raw XML per month and parse it.

Items (Regulation (EU) 543/2013 numbering), all on the free re-use list:
  17.1.f  prices of activated balancing energy, CH, aFRR    (A84 / A16 / A96)
  12.1.g  physical flows, CH <-> DE-LU, FR, IT             (A11)
  6.1.b   day-ahead total load forecast, CH                 (A65 / A01)

The security token is read from .env (ENTSOE_TOKEN) and is never written to
any file or log: stored query metadata excludes it.
"""
import json
import os
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from . import config as C

QUERIES = {
    "afrr_price": dict(documentType="A84", processType="A16", businessType="A96",
                       controlArea_Domain=C.EIC["CH"]),
    "ch_load_fc": dict(documentType="A65", processType="A01", outBiddingZone_Domain=C.EIC["CH"]),
}
for _k, _zone in C.NEIGHBOURS.items():
    QUERIES[f"flow_{_k}_ch"] = dict(documentType="A11", out_Domain=C.EIC[_zone], in_Domain=C.EIC["CH"])
    QUERIES[f"flow_ch_{_k}"] = dict(documentType="A11", out_Domain=C.EIC["CH"], in_Domain=C.EIC[_zone])

VALUE_TAGS = ("activation_Price.amount", "quantity", "price.amount")
RES = {"PT15M": pd.Timedelta("15min"), "PT30M": pd.Timedelta("30min"), "PT60M": pd.Timedelta("60min")}


def token():
    path = C.ROOT / ".env"
    for line in path.read_text().splitlines():
        if line.startswith("ENTSOE_TOKEN="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("ENTSOE_TOKEN not found in .env")


def months():
    m = pd.date_range(C.GRID_START, C.GRID_END, freq="MS", tz="UTC")
    return list(zip(m[:-1], m[1:]))


def raw_path(name, start):
    return C.RAW_ENTSOE / name / f"{name}_{start:%Y%m}.xml"


def fetch(name, log=print, sleep=0.3):
    """Download every month of query `name` that is not yet on disk."""
    tok = token()
    meta = {"query": QUERIES[name], "url": C.ENTSOE_URL, "months": {}}
    for start, end in months():
        path = raw_path(name, start)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            continue
        params = dict(QUERIES[name], periodStart=f"{start:%Y%m%d%H%M}", periodEnd=f"{end:%Y%m%d%H%M}")
        for attempt in range(6):
            try:
                r = requests.get(C.ENTSOE_URL, params=dict(params, securityToken=tok), timeout=180)
            except requests.RequestException as e:  # message may contain the URL: do not log it
                log(f"  {name} {start:%Y-%m} network error {type(e).__name__}, retry {attempt + 1}")
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 200 or "No matching data found" in r.text:
                break
            log(f"  {name} {start:%Y-%m} HTTP {r.status_code}, retry {attempt + 1}")
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"{name} {start:%Y-%m}: download failed")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        os.replace(tmp, path)
        meta["months"][f"{start:%Y-%m}"] = {
            "status": r.status_code, "bytes": len(r.content),
            "fetched_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
        log(f"  {name} {start:%Y-%m} {r.status_code} {len(r.content)} bytes")
        time.sleep(sleep)
    mpath = C.RAW_ENTSOE / name / "fetch_meta.json"
    old = json.loads(mpath.read_text()) if mpath.exists() else {"months": {}}
    old_months = old.get("months", {})
    old_months.update(meta["months"])
    meta["months"] = dict(sorted(old_months.items()))
    mpath.write_text(json.dumps(meta, indent=1))


def _strip(tag):
    return tag.split("}", 1)[-1]


def parse_xml(path):
    """Return (points, series_attrs).

    points: one row per native interval: ts_idx, start, end, value, curve_fill.
    For curveType A03 a missing position repeats the previous value (the value
    holds until the next position); such rows have curve_fill=True.
    series_attrs: one row per TimeSeries with all scalar child elements, plus
    the distinct point-level categorical elements (e.g. imbalance_Price.category).
    """
    root = ET.parse(path).getroot()
    if _strip(root.tag) == "Acknowledgement_MarketDocument":
        text = " ".join(e.text or "" for e in root.iter() if _strip(e.tag) == "text")
        if "No matching data found" in text:
            return pd.DataFrame(), pd.DataFrame()
        raise RuntimeError(f"{path}: {text}")
    rows, attrs = [], []
    for i, ts in enumerate(e for e in root if _strip(e.tag) == "TimeSeries"):
        a = {"ts_idx": i, "file": path.name}
        for child in ts:
            t = _strip(child.tag)
            if t != "Period" and len(child) == 0:
                a[t] = (child.text or "").strip()
        curve = a.get("curveType", "A01")
        point_cats = {}
        for per in (e for e in ts if _strip(e.tag) == "Period"):
            ti = next(e for e in per if _strip(e.tag) == "timeInterval")
            p0 = pd.Timestamp(next(e for e in ti if _strip(e.tag) == "start").text)
            p1 = pd.Timestamp(next(e for e in ti if _strip(e.tag) == "end").text)
            res_s = next(e for e in per if _strip(e.tag) == "resolution").text
            res = RES[res_s]
            n = int((p1 - p0) / res)
            vals = {}
            for pt in (e for e in per if _strip(e.tag) == "Point"):
                d = {_strip(e.tag): (e.text or "").strip() for e in pt}
                vals[int(d["position"])] = float(next(d[k] for k in VALUE_TAGS if k in d))
                for k, v in d.items():
                    if k not in VALUE_TAGS and k != "position":
                        point_cats.setdefault(k, {}).setdefault(v, 0)
                        point_cats[k][v] += 1
            last = None
            for pos in range(1, n + 1):
                fill = False
                if pos in vals:
                    last = vals[pos]
                    v = last
                elif curve == "A03" and last is not None:
                    v, fill = last, True
                else:
                    continue
                s = p0 + (pos - 1) * res
                rows.append((i, s, s + res, res_s, v, fill))
        for k, cnt in point_cats.items():
            a[f"point:{k}"] = json.dumps(cnt, sort_keys=True)
        attrs.append(a)
    pts = pd.DataFrame(rows, columns=["ts_idx", "start", "end", "resolution", "value", "curve_fill"])
    return pts, pd.DataFrame(attrs)


def parse_all(name):
    pts, attrs = [], []
    for start, _ in months():
        p, a = parse_xml(raw_path(name, start))
        if len(p):
            p["month"] = f"{start:%Y-%m}"
            a["month"] = f"{start:%Y-%m}"
            p = p.merge(a.drop(columns=["file", "month"]), on="ts_idx", how="left")
            pts.append(p)
            attrs.append(a)
    pts = pd.concat(pts, ignore_index=True)
    attrs = pd.concat(attrs, ignore_index=True)
    for col in ("start", "end"):
        pts[col] = pd.to_datetime(pts[col], utc=True)
    return pts, attrs


def to_series(pts, name, key=None):
    """One value per native interval; raise on conflicting duplicates."""
    p = pts if key is None else pts[key(pts)]
    p = p[(p.start >= C.GRID_START) & (p.start < C.GRID_END)]
    dup = p.duplicated("start", keep=False)
    if dup.any():
        conflict = p[dup].groupby("start").value.nunique()
        if (conflict > 1).any():
            raise RuntimeError(f"{name}: {int((conflict > 1).sum())} conflicting duplicate intervals")
        p = p.drop_duplicates("start")
    return p.set_index("start").sort_index()[["end", "resolution", "value", "curve_fill"]]
