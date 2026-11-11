"""Information rule (ANALYSIS_PLAN.md section 2): when each value becomes available.

Every dataset column has one rule. `availability_times` returns, for every row
(15-minute interval, labelled by its UTC start), the UTC time at which the
column's value for that interval becomes available. A model at origin T may
use a value only if its availability time is <= T.
"""
import pandas as pd

from . import config as C

ALWAYS = pd.Timestamp("1970-01-01", tz="UTC")
LAG = pd.Timedelta("1h")

# column -> (rule, role, source). Rules:
#   end+1h      end of the native interval + 1 h
#   da_18       18:00 Europe/Berlin on the day before the local delivery day
#   always      calendar features
#   not_input   kept for checks only; never a model input (availability end+1h)
RULES = {
    "afrr_up_price": ("end+1h", "target", "ENTSO-E 17.1.f, up, gaps filled with 0"),
    "afrr_up_gap": ("end+1h", "target gap flag", "ENTSO-E 17.1.f, up"),
    "afrr_up_price_raw": ("end+1h", "check only", "ENTSO-E 17.1.f, up, NaN in gaps"),
    "afrr_down_price_raw": ("not_input", "check only", "ENTSO-E 17.1.f, down, NaN in gaps"),
    "de_wind_onshore_da": ("da_18", "known-ahead", "SMARD 123, DE-LU"),
    "de_wind_offshore_da": ("da_18", "known-ahead", "SMARD 3791, DE-LU"),
    "de_solar_da": ("da_18", "known-ahead", "SMARD 125, DE-LU"),
    "de_wind_onshore_act": ("end+1h", "component of past observation", "SMARD 4067, DE-LU"),
    "de_wind_offshore_act": ("end+1h", "component of past observation", "SMARD 1225, DE-LU"),
    "de_solar_act": ("end+1h", "component of past observation", "SMARD 4068, DE-LU"),
    "de_ws_error": ("end+1h", "past observation", "SMARD (4067+1225+4068) - (123+3791+125)"),
    "de_load_fc": ("end+1h", "past observation", "SMARD 411, DE-LU"),
    "ch_load_fc": ("end+1h", "past observation", "ENTSO-E 6.1.b, CH"),
    "flow_de_ch": ("end+1h", "component of past observation", "ENTSO-E 12.1.g, DE-LU -> CH"),
    "flow_ch_de": ("end+1h", "component of past observation", "ENTSO-E 12.1.g, CH -> DE-LU"),
    "flow_fr_ch": ("end+1h", "component of past observation", "ENTSO-E 12.1.g, FR -> CH"),
    "flow_ch_fr": ("end+1h", "component of past observation", "ENTSO-E 12.1.g, CH -> FR"),
    "flow_it_ch": ("end+1h", "component of past observation", "ENTSO-E 12.1.g, IT -> CH"),
    "flow_ch_it": ("end+1h", "component of past observation", "ENTSO-E 12.1.g, CH -> IT"),
    "net_flow_de": ("end+1h", "past observation", "ENTSO-E 12.1.g, DE-LU -> CH minus CH -> DE-LU"),
    "net_flow_fr": ("end+1h", "past observation", "ENTSO-E 12.1.g, FR -> CH minus CH -> FR"),
    "net_flow_it": ("end+1h", "past observation", "ENTSO-E 12.1.g, IT -> CH minus CH -> IT"),
    "cal_hour": ("always", "known-ahead", "derived, local time"),
    "cal_weekday": ("always", "known-ahead", "derived, local time"),
    "cal_month": ("always", "known-ahead", "derived, local time"),
    "cal_holiday": ("always", "known-ahead", "holidays.Switzerland(), nationwide"),
}


def da_publication(start_utc):
    """18:00 Europe/Berlin on the day before the local (Berlin) delivery day."""
    local = pd.DatetimeIndex(start_utc).tz_convert(C.DE_TZ)
    day = local.normalize().tz_localize(None)
    pub = (day - pd.Timedelta("1D") + pd.Timedelta("18h")).tz_localize(C.DE_TZ)
    return pub.tz_convert("UTC")


def availability_times(index, native_end):
    """index: grid (UTC starts). native_end: dict column -> Series of native interval ends
    (only needed for columns whose native resolution can be coarser than 15 min).
    Returns a DataFrame of UTC availability times, one column per RULES entry."""
    idx = pd.DatetimeIndex(index)
    end15 = pd.Series(idx + pd.Timedelta(C.FREQ), index=idx)
    out = {}
    for col, (rule, _role, _src) in RULES.items():
        if rule in ("end+1h", "not_input"):
            end = native_end.get(col, end15)
            out[col] = end.reindex(idx) + LAG
        elif rule == "da_18":
            out[col] = pd.Series(da_publication(idx), index=idx)
        elif rule == "always":
            out[col] = pd.Series(ALWAYS, index=idx)
    return pd.DataFrame(out, index=idx)


def published_24h(origins_utc, h_steps=96):
    """Stratum at 24 h: DE-LU day-ahead forecasts for the target are available at T."""
    T = pd.DatetimeIndex(origins_utc)
    target = T + h_steps * pd.Timedelta(C.FREQ)
    return da_publication(target) <= T
