"""Inventory of the descriptive codes in the Swiss 17.1.f documents.

For every month and flow direction: the distinct values of every TimeSeries
element (businessType, original/standard market product type, psrType,
curveType, units) and of point-level categorical elements
(imbalance_Price.category), with point counts. Reports whether any value
changes over the period.
"""
import json

import pandas as pd

from . import config as C
from . import entsoe


def inventory():
    pts, attrs = entsoe.parse_all("afrr_price")
    npts = pts.groupby(["month", "ts_idx"]).size().rename("n_points").reset_index()
    a = attrs.merge(npts, on=["month", "ts_idx"], how="left")
    skip = {"ts_idx", "file", "month", "mRID", "n_points", "flowDirection.direction"}
    rows = []
    for (month, direction), g in a.groupby(["month", "flowDirection.direction"], dropna=False):
        for col in sorted(c for c in a.columns if c not in skip):
            if col.startswith("point:"):
                cnt = {}
                for v in g[col].dropna():
                    for k, n in json.loads(v).items():
                        cnt[k] = cnt.get(k, 0) + n
                val = ",".join(f"{k}:{n}" for k, n in sorted(cnt.items())) or "<absent>"
            else:
                vals = sorted(set(g[col].fillna("<absent>")))
                val = ",".join(vals)
            rows.append({"month": month, "direction": direction, "element": col, "values": val,
                         "n_series": len(g), "n_points": int(g.n_points.sum())})
    inv = pd.DataFrame(rows)
    # value sets without counts, to detect changes
    inv["value_set"] = inv["values"].str.replace(r":\d+", "", regex=True)
    changes = (inv.groupby(["direction", "element"])["value_set"]
               .agg(lambda s: sorted(set(s))).reset_index())
    changes["changes"] = changes["value_set"].map(len) > 1
    spans = []
    for (d, el), g in inv.groupby(["direction", "element"]):
        g = g.sort_values("month")
        for vs, gg in g.groupby((g.value_set != g.value_set.shift()).cumsum()):
            spans.append({"direction": d, "element": el, "value_set": gg.value_set.iloc[0],
                          "from": gg.month.iloc[0], "to": gg.month.iloc[-1]})
    spans = pd.DataFrame(spans)
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    inv.drop(columns="value_set").to_csv(C.REPORTS / "pricetype_inventory_by_month.csv", index=False)
    spans.to_csv(C.REPORTS / "pricetype_spans.csv", index=False)
    return inv, spans


if __name__ == "__main__":
    _, spans = inventory()
    print(spans.to_string(index=False))
