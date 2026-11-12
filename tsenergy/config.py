"""Constants for the dataset pipeline. See DATA.md and ANALYSIS_PLAN.md."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_ENTSOE = RAW / "entsoe"
RAW_SMARD = RAW / "smard"
INTERIM = DATA / "interim"
REPORTS = DATA / "reports"
DATASET = DATA / "dataset.parquet"
AVAILABILITY = DATA / "availability.parquet"

# Grid: 15-minute intervals, labelled by start, UTC. Rows before HISTORY_END are history only.
GRID_START = pd.Timestamp("2022-10-01 00:00", tz="UTC")
GRID_END = pd.Timestamp("2026-10-01 00:00", tz="UTC")  # exclusive
FREQ = "15min"
LOCAL_TZ = "Europe/Zurich"
DE_TZ = "Europe/Berlin"

PERIODS = {  # by target interval start, UTC, [start, end)
    "train": (pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")),
    "test_a": (pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC")),
    "test_b": (pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-10-01", tz="UTC")),
}

# ENTSO-E Transparency Platform, RESTful API
ENTSOE_URL = "https://web-api.tp.entsoe.eu/api"
EIC = {
    "CH": "10YCH-SWISSGRIDZ",
    "DE_LU": "10Y1001A1001A82H",
    "FR": "10YFR-RTE------C",
    "IT": "10YIT-GRTN-----B",
}
NEIGHBOURS = {"de": "DE_LU", "fr": "FR", "it": "IT"}

# SMARD official download area (same request the download page's form sends)
SMARD_DOWNLOAD_URL = "https://www.smard.de/nip-download-manager/nip/download/market-data"
SMARD_REGION = "DE-LU"
SMARD_RESOLUTION = "quarterhour"
SMARD_LANGUAGE = "en"
# column name -> (SMARD filter id, download module id, file prefix, CSV column header)
SMARD_SERIES = {
    "de_wind_onshore_da": (123, 2000123, "Forecasted_generation_Day-Ahead", "Wind onshore [MWh] Original resolutions"),
    "de_wind_offshore_da": (3791, 2003791, "Forecasted_generation_Day-Ahead", "Wind offshore [MWh] Original resolutions"),
    "de_solar_da": (125, 2000125, "Forecasted_generation_Day-Ahead", "Photovoltaics [MWh] Original resolutions"),
    "de_wind_onshore_act": (4067, 1004067, "Actual_generation", "Wind onshore [MWh] Original resolutions"),
    "de_wind_offshore_act": (1225, 1001225, "Actual_generation", "Wind offshore [MWh] Original resolutions"),
    "de_solar_act": (4068, 1004068, "Actual_generation", "Photovoltaics [MWh] Original resolutions"),
    "de_load_fc": (411, 6000411, "Forecasted_consumption", "grid load [MWh] Original resolutions"),
}
# Download chunks, local (Europe/Berlin) dates [from, to); the form's "to" is the last day + 1.
SMARD_CHUNKS = [
    ("2022-09-30", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
    ("2025-01-01", "2026-01-01"),
    ("2026-01-01", "2026-10-02"),
]

QUANTILES = [0.01] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.99]

# Step 15 outputs (all git-ignored except CONFIGS)
RESULTS = ROOT / "results"
PREDICTIONS = ROOT / "predictions"
MODELS = ROOT / "models"
CACHE = ROOT / "cache"
CONFIGS = ROOT / "configs"
