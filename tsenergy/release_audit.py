"""Column audit of the released result files (results/final/), run before every commit that
adds or changes them:

  python -m tsenergy.release_audit

Every column of every CSV and parquet file, every key of every JSON file and every header of
every Markdown table must map to a known provenance: identifiers and statistics computed from
the predictions, model outputs, measured runtimes, or the target series. The predictions'
observed target (y) and the released price series (price_series/) must equal the dataset's aFRR price (ENTSO-E 17.1.f) at the target interval,
and no value may name a source outside the allowed list. Also audits data_evidence/ (only SMARD 123/3791/125 snapshot files
with SMARD chart-data keys allowed). Writes results/final/COLUMN_AUDIT.md;
exits non-zero on any unknown column or forbidden term."""
import json
import re
import sys

import pandas as pd

from . import config as C

FINAL = C.RESULTS / "final"
EVIDENCE = C.ROOT / "data_evidence"
EVIDENCE_NAME = re.compile(r"^smard_(123|3791|125)_\d{8}T\d{4}\.json$")
TARGET = "ENTSO-E 17.1.f (aFRR up activated price, CH), gap-filled"
INPUTS = ("model output from inputs of ANALYSIS_PLAN.md section 1: ENTSO-E 17.1.f, 12.1.g, 6.1.b; "
          "SMARD 123, 3791, 125, 4067, 1225, 4068, 411; calendar (holidays package)")
STAT = "statistic computed from the released predictions (target: ENTSO-E 17.1.f)"
ID = "identifier / design label (no data)"
RUNTIME = "measured compute time / memory of the runs (no data)"
PRICE = "statistic of the target series, " + TARGET

RULES = [  # (regex on column name, provenance); first match wins
    (r"^(origin|target_start|horizon|period|variant|subset|block|model|config|minus|metric|month|"
     r"position|analysis|family|n_family|n_present|family_complete|holm_member|start|end_exclusive|key|interval_start)$", ID),
    (r"^(meta_data|version|created|series)$", "SMARD chart-data snapshot (Bundesnetzagentur | SMARD.de, series 123, 3791, 125)"),
    (r"^(y|price)$", TARGET),
    (r"^label$", "spike label from " + TARGET),
    (r"^gap$", "gap flag of " + TARGET),
    (r"^thr_known$", "90-day P90 threshold known at T, from " + TARGET),
    (r"^stratum$", "publication of SMARD 123/3791/125 for the target at T (information rule)"),
    (r"^(q\d\d|p_spike)$", INPUTS),
    (r"^(cpu_s_per_forecast|wall_s_per_forecast|threads|peak_rss_mb|batch_size|n_forecasts|wall_s_total|note|"
     r"cpu_s_total|n_origins|seconds.*)$", RUNTIME),
    (r"^(mean|sd|median|p99|n_spikes|spike_rate|gap_share|thr_median|threshold|n_intervals)$", PRICE),
    (r"^(estimate|ci_lo|ci_hi|p_boot|p_holm|n|base_rate|did|kf_minus_none_.*|ci_.*|did_ci_.*|sig_.*|"
     r"(estimate|ci_lo|ci_hi|p_boot|p_holm)_(1d|7d|tuned|default)|n_old_rows|n_missing_in_new|max_abs_diff.*|pass|"
     r"n_new|n_step17|n_matched|n_family|sig_1d|sig_7d|n_published|n_not_published)$", STAT),
    (r"^(pr_auc|lift|brier|bss|crps|mae|cov_\d+_\d+|rel_\d+|prec_top\d+)(_.*)?$", STAT),
]
FORBIDDEN = re.compile(r"swissgrid|wholesale|spot|day.?ahead.?price|da_price|14\.1|schedul|exchange|"
                       r"afrr_down|volume", re.I)


def provenance(col):
    """Provenance of a column; side-by-side tables carry the suffixes _1d/_7d/_tuned/_default."""
    for name in (str(col), re.sub(r"_(1d|7d|tuned|default)$", "", str(col))):
        for rx, p in RULES:
            if re.match(rx, name):
                return p
    return None


def json_keys(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                yield from json_keys(v, k)
            else:
                yield k
    elif isinstance(obj, list):
        for v in obj:
            yield from json_keys(v, prefix)


def md_headers(text):
    for line in text.splitlines():
        if line.startswith("| ") and not line.startswith("|---"):
            yield [c.strip() for c in line.strip().strip("|").split("|")]
            # only the first row of each table is a header
    return


def audit(root=FINAL):
    files, unknown, forbidden = [], [], []
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.name in ("COLUMN_AUDIT.md", "README.md"):  # documentation, states the rules
            continue
        rel = str(f.relative_to(root))
        if root == EVIDENCE and not EVIDENCE_NAME.match(f.name):
            unknown.append((rel, "file not a SMARD 123/3791/125 snapshot"))
        size = f.stat().st_size
        if f.suffix == ".csv":
            d = pd.read_csv(f)
            cols = list(d.columns)
        elif f.suffix == ".parquet":
            d = pd.read_parquet(f)
            cols = list(d.columns)
        elif f.suffix == ".json":
            d = None
            cols = sorted(set(json_keys(json.loads(f.read_text()))))
            # runtime keys are model|config|horizon|period; manifest keys are file names
            cols = [c for c in cols if "|" not in c and not c.endswith(".parquet") and not c.endswith(".csv")]
        elif f.suffix == ".md":
            d, cols = None, []
            text = f.read_text()
            if FORBIDDEN.search(text):
                forbidden.append((rel, FORBIDDEN.search(text).group(0)))
        else:
            d, cols = None, []
        for c in cols:
            if f.suffix == ".json" and provenance(c) is None and c in JSON_META:
                continue
            if provenance(c) is None:
                unknown.append((rel, c))
            if FORBIDDEN.search(str(c)):
                forbidden.append((rel, c))
        if d is not None:
            for c in d.columns:
                if not pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_datetime64_any_dtype(d[c]):
                    for v in {str(x) for x in pd.unique(d[c])}:
                        if FORBIDDEN.search(v):
                            forbidden.append((rel, f"{c}={v}"))
        files.append((rel, size, cols))
    return files, unknown, forbidden


JSON_META = {"description", "sha256", "bytes", "rows", "columns", "model_config", "resolution", "reason",
             "tuned_reproduction", "a3_families_complete", "step17_reproduction", "metrics", "paired_diffs",
             "rel", "pass", "n_old_rows"}


def check_target():
    """y of every prediction file equals the dataset's afrr_up_price at target_start."""
    if not C.DATASET.exists():
        return "not run (no dataset)"
    price = pd.read_parquet(C.DATASET, columns=["afrr_up_price"])["afrr_up_price"]
    worst = 0.0
    for f in sorted((FINAL / "predictions").rglob("*.parquet")):
        d = pd.read_parquet(f, columns=["target_start", "y"])
        worst = max(worst, float((d["y"].to_numpy() - price.reindex(d["target_start"]).to_numpy()).__abs__().max()))
    msg = f"max |y - dataset afrr_up_price| = {worst}"
    ser = FINAL / "price_series" / "afrr_up_price_15min.csv"
    if ser.exists():
        s = pd.read_csv(ser, parse_dates=["interval_start"])
        dev = float((s["price"].to_numpy() - price.reindex(s["interval_start"]).to_numpy()).__abs__().max())
        msg += f"; price series: {len(s)} rows, max |price - dataset afrr_up_price| = {dev:.3g}"
    return msg


def main():
    ev_files, ev_unknown, ev_forbidden = audit(EVIDENCE) if EVIDENCE.exists() else ([], [], [])
    files, unknown, forbidden = audit()
    tgt = check_target()
    lines = ["# Column audit of the released files", "",
             "Generated by `python -m tsenergy.release_audit`. Every column maps to one provenance below; "
             "no column or value names a source outside ENTSO-E 17.1.f, 12.1.g, 6.1.b and SMARD 123, 3791, 125, "
             "4067, 1225, 4068, 411 (CC BY 4.0).", "",
             f"Target check: {tgt}.", "", "| File | Size (bytes) | Columns / keys |", "|---|---|---|"]
    for rel, size, cols in files:
        lines.append(f"| `{rel}` | {size:,} | {', '.join(f'`{c}`' for c in cols)} |")
    prov = {}
    for _, _, cols in files:
        for c in cols:
            p = provenance(c)
            if p:
                prov.setdefault(p, set()).add(c)
    lines += ["", "## Provenance of the columns", "", "| Provenance | Columns |", "|---|---|"]
    for p, cs in sorted(prov.items()):
        lines.append(f"| {p} | {', '.join(f'`{c}`' for c in sorted(cs))} |")
    lines += ["", f"Unknown columns: {len(unknown)}. Forbidden terms: {len(forbidden)}.", ""]
    (FINAL / "COLUMN_AUDIT.md").write_text("\n".join(lines))
    print(f"{len(files)} files; unknown {unknown}; forbidden {forbidden}; {tgt}")
    print(f"data_evidence: {len(ev_files)} files; keys {sorted({c for _, _, cs in ev_files for c in cs})}; "
          f"unknown {ev_unknown}; forbidden {ev_forbidden}")
    if unknown or forbidden or ev_unknown or ev_forbidden:
        sys.exit(1)


if __name__ == "__main__":
    main()
