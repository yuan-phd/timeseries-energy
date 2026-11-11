"""SMARD.de official download area: download and parse market data.

The download page (https://www.smard.de/en/downloadcenter/download-market-data)
posts a JSON form to SMARD_DOWNLOAD_URL; this module sends the same form. The
response is a ZIP with one semicolon-separated CSV per category, timestamps in
German local time (Europe/Berlin), values in MWh per quarter-hour, "-" for
missing values. The ZIP and every CSV are kept with their SHA-256 in
data/raw/smard/manifest.json.
"""
import hashlib
import io
import json
import time
import zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from . import config as C

BERLIN = ZoneInfo(C.DE_TZ)


def _ms(day):
    y, m, d = map(int, day.split("-"))
    return int(datetime(y, m, d, tzinfo=BERLIN).timestamp() * 1000)


def request_form(day_from, day_to):
    return {"request_form": [{
        "moduleIds": sorted(v[1] for v in C.SMARD_SERIES.values()),
        "region": C.SMARD_REGION,
        "resolution": C.SMARD_RESOLUTION,
        "format": "CSV",
        "timestamp_from": _ms(day_from),
        "timestamp_to": _ms(day_to),
        "type": "discrete",
        "language": C.SMARD_LANGUAGE,
    }]}


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def fetch(log=print):
    C.RAW_SMARD.mkdir(parents=True, exist_ok=True)
    mpath = C.RAW_SMARD / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"chunks": {}}
    manifest["url"] = C.SMARD_DOWNLOAD_URL
    for day_from, day_to in C.SMARD_CHUNKS:
        key = f"{day_from}_{day_to}"
        zpath = C.RAW_SMARD / f"smard_{key}.zip"
        if zpath.exists() and key in manifest["chunks"]:
            continue
        form = request_form(day_from, day_to)
        for attempt in range(5):
            try:
                r = requests.post(C.SMARD_DOWNLOAD_URL, json=form, timeout=300)
                if r.status_code == 200 and r.content[:2] == b"PK":
                    break
                log(f"  smard {key} HTTP {r.status_code}, retry {attempt + 1}")
            except requests.RequestException as e:
                log(f"  smard {key} {type(e).__name__}, retry {attempt + 1}")
            time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"SMARD download {key} failed")
        zpath.write_bytes(r.content)
        z = zipfile.ZipFile(io.BytesIO(r.content))
        manifest["chunks"][key] = {
            "request_form": form,
            "fetched_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            "zip": zpath.name, "zip_sha256": sha256(r.content),
            "content_disposition": r.headers.get("Content-Disposition"),
            "files": {n: {"bytes": z.getinfo(n).file_size, "sha256": sha256(z.read(n))} for n in z.namelist()},
        }
        log(f"  smard {key}: {len(r.content)} bytes, {len(z.namelist())} files")
        mpath.write_text(json.dumps(manifest, indent=1))
        time.sleep(2)
    return manifest


def _num(s):
    s = s.str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(s.where(s != "-"), errors="raise")


def localize_berlin(local_naive):
    """Local wall-clock times in file order -> UTC.

    In the autumn repeated hour the file lists the CEST quarter-hours first,
    then the CET ones: a repeated wall-clock time is DST on its first
    occurrence. Spring-forward times do not occur in the files.
    """
    s = pd.Series(pd.to_datetime(local_naive))
    first = ~s.duplicated(keep="first")
    out = s.dt.tz_localize(C.DE_TZ, ambiguous=first.to_numpy(), nonexistent="raise")
    return out.dt.tz_convert("UTC")


def parse_csv(raw_bytes):
    txt = raw_bytes.decode("utf-8-sig")
    df = pd.read_csv(io.StringIO(txt), sep=";", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    start_local = pd.to_datetime(df["Start date"], format="%b %d, %Y %I:%M %p")
    df.index = localize_berlin(start_local)
    df.index.name = "start"
    return df


def parse_all():
    manifest = json.loads((C.RAW_SMARD / "manifest.json").read_text())
    parts = {}
    for key, info in manifest["chunks"].items():
        z = zipfile.ZipFile(C.RAW_SMARD / info["zip"])
        for name in z.namelist():
            raw = z.read(name)
            if sha256(raw) != info["files"][name]["sha256"]:
                raise RuntimeError(f"checksum mismatch {key}/{name}")
            prefix = name.rsplit("_", 4)[0]
            parts.setdefault(prefix, []).append(parse_csv(raw))
    out = {}
    for col, (_fid, _mid, prefix, header) in C.SMARD_SERIES.items():
        frames = parts[prefix]
        s = pd.concat([_num(f[header]) for f in frames])
        s = s[~s.index.duplicated(keep="first")].sort_index()  # chunk overlap, if any
        out[col] = s * 4.0  # MWh per quarter-hour -> MW
    df = pd.DataFrame(out)
    df = df[(df.index >= C.GRID_START) & (df.index < C.GRID_END)]
    return df


def raw_local_day_counts():
    """Rows per local day in the raw files (92/96/100 expected), for checks."""
    manifest = json.loads((C.RAW_SMARD / "manifest.json").read_text())
    counts = []
    for info in manifest["chunks"].values():
        z = zipfile.ZipFile(C.RAW_SMARD / info["zip"])
        for name in z.namelist():
            df = pd.read_csv(io.BytesIO(z.read(name)), sep=";", dtype=str, encoding="utf-8-sig")
            d = pd.to_datetime(df["Start date"], format="%b %d, %Y %I:%M %p").dt.date
            c = d.value_counts()
            counts.append(pd.DataFrame({"file": name.rsplit("_", 4)[0], "day": c.index, "rows": c.values}))
    c = pd.concat(counts).drop_duplicates(["file", "day"])
    return c

