"""Step 20: training-period price statistics, rebuild comparison and release column audit."""
import numpy as np
import pandas as pd

from tsenergy import release_audit as A
from tsenergy import step20
from tsenergy.rebuild import compare_csv


def test_sd_windows_matches_pandas():
    idx = pd.date_range("2022-10-01", "2026-10-01", freq="15min", tz="UTC", inclusive="left")
    price = pd.Series(np.random.default_rng(0).normal(100, 50, len(idx)), index=idx)
    w = step20.sd_windows(price)
    m = (idx >= pd.Timestamp("2025-01-01", tz="UTC")) & (idx < pd.Timestamp("2025-03-01", tz="UTC"))
    row = w[w["end_exclusive"] == "2025-03-01"].iloc[0]
    assert row["n_intervals"] == m.sum()
    assert np.isclose(row["sd"], price[m].std(ddof=1))


def test_compare_csv(tmp_path):
    a = pd.DataFrame({"model": ["x", "y"], "estimate": [1.0, np.nan]})
    a.to_csv(tmp_path / "a.csv", index=False)
    a.to_csv(tmp_path / "b.csv", index=False)
    assert compare_csv(tmp_path / "a.csv", tmp_path / "b.csv")["pass"]
    a.assign(estimate=[1.1, np.nan]).to_csv(tmp_path / "c.csv", index=False)
    assert not compare_csv(tmp_path / "c.csv", tmp_path / "b.csv")["pass"]
    a.assign(estimate=[1.0, 2.0]).to_csv(tmp_path / "d.csv", index=False)
    assert not compare_csv(tmp_path / "d.csv", tmp_path / "b.csv")["pass"]


def test_audit_provenance():
    assert A.provenance("y").startswith("ENTSO-E 17.1.f")
    assert A.provenance("q50") and A.provenance("p_holm_7d") and A.provenance("stratum")
    assert A.provenance("de_wind_onshore_da") is None
    assert A.FORBIDDEN.search("swissgrid_price") and A.FORBIDDEN.search("day_ahead_price")
    assert not A.FORBIDDEN.search("known_future")
