"""Construct Ang et al. (2006) daily market-excess and volatility factors.

Read VWRETD from the full raw CRSP export (not the screened stock panel).
Verify one consistent market return per date. Align VXO levels to the
original 1986-2000 CRSP/FF trading calendar before first differencing.
CRSP-derived files are written outside the repository, beside the input.
See Ang et al. (2006), Section I.B.1-2.
"""
import argparse
import csv
import gzip
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START, END = "1986-01-01", "2000-12-31"


def extract_market(source):
    """Audit the repeated market index field across all raw stock rows."""
    market = {}
    rows = missing = 0
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(set(header)) != len(header):
            raise ValueError("Duplicate input column names")
        date_idx, market_idx = header.index("DlyCalDt"), header.index("vwretd")
        for row in reader:
            rows += 1
            if len(row) != len(header):
                raise ValueError(f"Malformed CSV record at line {reader.line_num}")
            date, value = row[date_idx], row[market_idx].strip()
            if not START <= date <= END:
                raise ValueError("Unexpected date in original-period CRSP export")
            if date not in market:
                market[date] = None
            if not value or value.lower() in {"nan", "na", "."}:
                missing += 1
                continue
            ret = float(value)
            if not math.isfinite(ret) or ret < -1:
                raise ValueError(f"Invalid market return on {date}")
            if market[date] is None:
                market[date] = ret
            elif not math.isclose(market[date], ret, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Conflicting market returns on {date}")
    if not market:
        raise ValueError("Empty CRSP file")
    result = pd.Series(market, dtype=float, name="CRSP_Mkt")
    result.index = pd.to_datetime(result.index, format="%Y-%m-%d", errors="raise")
    result = result.sort_index()
    if result.index.has_duplicates or result.index.hasnans:
        raise ValueError("Invalid CRSP dates")
    print(f"Raw stock-day records checked: {rows:,}")
    print(f"Missing repeated market cells: {missing:,}")
    print(f"Unique CRSP trading dates: {len(result):,}")
    print(f"CRSP dates with no market return: {result.isna().sum():,}")
    return result


def read_daily(path, column):
    frame = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    if frame.index.has_duplicates or frame.index.hasnans:
        raise ValueError(f"Invalid dates in {path.name}")
    series = pd.to_numeric(frame[column], errors="raise")
    if series.isin([float("inf"), -float("inf")]).any():
        raise ValueError(f"Infinite values in {path.name}")
    return series.loc[START:END]


def align(market, rf, vxo_points):
    # A date-count match alone is not proof of identical calendars.
    crsp_only = market.index.difference(rf.index)
    ff_only = rf.index.difference(market.index)
    print(f"CRSP-only dates: {len(crsp_only)}; FF-only dates: {len(ff_only)}")
    if len(crsp_only) or len(ff_only):
        raise ValueError("CRSP and FF calendars differ; audit intervals before proceeding")
    if rf.isna().any():
        raise ValueError("Missing risk-free returns on CRSP dates")
    if (vxo_points.dropna() <= 0).any():
        raise ValueError("Nonpositive VXO index level")
    frame = market.to_frame()
    frame["RF"] = rf.reindex(frame.index)
    frame["CRSP_Mkt_RF"] = frame["CRSP_Mkt"] - frame["RF"]
    frame["VXO_Level_decimal"] = vxo_points.reindex(frame.index) / 100
    # Do not bridge a missing close. Both adjacent intervals become invalid.
    frame["Delta_VXO"] = frame["VXO_Level_decimal"].diff()
    frame["PreviousTradingDate"] = frame.index.to_series().shift()
    frame["FactorEligible"] = frame[["CRSP_Mkt_RF", "Delta_VXO"]].notna().all(axis=1).astype(int)
    if not frame["FactorEligible"].any():
        raise ValueError("No complete factor dates")
    print(f"Missing VXO closes: {frame['VXO_Level_decimal'].isna().sum():,}")
    print(f"Missing aligned VXO changes: {frame['Delta_VXO'].isna().sum():,}")
    print(f"Complete factor dates: {frame['FactorEligible'].sum():,}")
    print(f"Coverage: {frame.index.min():%Y-%m-%d} to {frame.index.max():%Y-%m-%d}")
    return frame


def save_local(frame, dest):
    if dest.exists():
        raise FileExistsError(f"Output already exists: {dest}")
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
    try:
        frame.to_csv(temp, index_label="Date", date_format="%Y-%m-%d")
        os.link(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path.home() /
                        "Documents/Finance_Research/CRSP/crsp_daily_1986_2000.csv.gz")
    parser.add_argument("--fetch-public", action="store_true",
                        help="Run existing FRED/French download scripts if their inputs are missing.")
    args = parser.parse_args()
    source = args.input.expanduser().resolve(strict=True)
    dest = source.with_name("crsp_market_factors_1986_2000.csv")
    repo = ROOT.parent
    if source.is_relative_to(repo) or dest.is_relative_to(repo):
        raise ValueError("Licensed data and CRSP-derived outputs must stay outside Git.")
    if dest.exists():
        raise FileExistsError(f"Output already exists: {dest}")
    data = ROOT / "data"
    for filename, script in (("vxo_daily.csv", "01_fetch_volatility_data.py"),
                             ("ff3_daily.csv", "03_fetch_daily_factors.py")):
        if not (data / filename).is_file():
            if not args.fetch_public:
                raise FileNotFoundError(f"Missing {filename}; rerun with --fetch-public")
            subprocess.run([sys.executable, str(ROOT / "code" / script)], check=True)
    market = extract_market(source)
    rf = read_daily(data / "ff3_daily.csv", "RF")
    vxo = read_daily(data / "vxo_daily.csv", "VXOCLS")
    frame = align(market, rf, vxo)
    save_local(frame, dest)
    print(f"Local output: {dest}")
    print("No stock-level regressions performed; no missing values imputed.")


if __name__ == "__main__":
    main()
