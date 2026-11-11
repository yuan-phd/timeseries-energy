import pandas as pd

from tsenergy import availability as A
from tsenergy import smard


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_da_publication_winter_and_summer():
    # 2025-01-15 00:00 CET = 2025-01-14 23:00 UTC; published 2025-01-14 18:00 CET = 17:00 UTC
    assert A.da_publication([ts("2025-01-14 23:00")])[0] == ts("2025-01-14 17:00")
    # 2025-07-15 12:00 UTC (14:00 CEST); published 2025-07-14 18:00 CEST = 16:00 UTC
    assert A.da_publication([ts("2025-07-15 12:00")])[0] == ts("2025-07-14 16:00")


def test_stratum_rule_and_spring_exception():
    # 18:00 local (17:00 UTC in winter) -> published; 17:00 local -> not
    assert A.published_24h([ts("2025-01-14 17:00")])[0]
    assert not A.published_24h([ts("2025-01-14 16:00")])[0]
    # Saturday 2025-03-29 23:00 CET = 22:00 UTC; target 2025-03-30 22:00 UTC = Monday 00:00 CEST
    assert not A.published_24h([ts("2025-03-29 22:00")])[0]
    # Saturday 22:00 CET still published (target Sunday 23:00 CEST)
    assert A.published_24h([ts("2025-03-29 21:00")])[0]


def test_hourly_native_interval_availability():
    idx = pd.date_range("2025-01-01 10:00", periods=4, freq="15min", tz="UTC")
    end = pd.Series(ts("2025-01-01 11:00"), index=idx)
    av = A.availability_times(idx, {"ch_load_fc": end})
    assert (av["ch_load_fc"] == ts("2025-01-01 12:00")).all()
    assert av["afrr_up_price"].iloc[0] == ts("2025-01-01 11:15")


def test_berlin_autumn_repeated_hour():
    local = ["2023-10-29 01:45", "2023-10-29 02:00", "2023-10-29 02:45", "2023-10-29 02:00",
             "2023-10-29 02:45", "2023-10-29 03:00"]
    u = smard.localize_berlin(local)
    assert list(u.dt.strftime("%H:%M")) == ["23:45", "00:00", "00:45", "01:00", "01:45", "02:00"]
