"""Prepare a local CRSP CIZ stock-day panel for Ang et al. (2006).

Usage: python 02_ang_et_al_2006/code/07_clean_crsp_daily.py [--input PATH]
Raw and derived licensed data must stay outside the Git repository.
The common-stock universe and regular/active trading filters are explicit
implementation choices; only the latter and return validity screen are used
to flag regression candidates, not to delete holding-period returns.
"""
import argparse
import csv
import gzip
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

RULES = {
    "PrimaryExch": {"N", "A", "Q"},
    "SecurityType": {"EQTY"},
    "SecuritySubType": {"COM"},
    "ShareType": {"NS"},
    "IssuerType": {"ACOR", "CORP"},
    "USIncFlg": {"Y"},
}
# CRSP CIZ RD flags: D1-D4 and DU span one trading day, even across holidays.
# DD denotes other delisting duration; P1-P9 span multiple trading periods.
SINGLE_DAY = {"D1", "D2", "D3", "D4", "DU"}
DISTRIBUTION_IDS = {"DisPERMNO", "DisPERMCO"}
REQUIRED = set(RULES) | {
    "PERMNO", "PERMCO", "DlyCalDt", "DlyRet", "DlyCap",
    "DlyPrc", "DlyVol", "ShrOut", "vwretd", "ConditionalType",
    "TradingStatusFlg", "DlyRetDurFlg",
}


def valid_return(value):
    try:
        ret = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(ret) and ret >= -1


def clean(source, dest):
    if dest.exists():
        raise FileExistsError(f"Output already exists: {dest}")
    counts = Counter()
    eligible_stocks = set()
    candidate_stocks = set()
    seen = {}
    date_bits = {}
    prev_key = prev_values = None
    # Publish only after a successful full scan (including gzip integrity).
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as fin, \
                gzip.open(temp, "wt", encoding="utf-8", newline="", compresslevel=3) as fout:
            reader = csv.reader(fin)
            header = next(reader)
            if len(set(header)) != len(header) or REQUIRED - set(header):
                raise ValueError(f"Invalid header; missing: {sorted(REQUIRED - set(header))}")
            idx = {name: k for k, name in enumerate(header)}
            keep = [k for k, name in enumerate(header) if name not in DISTRIBUTION_IDS]
            filters = [(idx[c], values) for c, values in RULES.items()]
            writer = csv.writer(fout)
            writer.writerow([header[k] for k in keep] + ["RegressionEligible"])
            for row in reader:
                counts["Raw records"] += 1
                if len(row) != len(header):
                    raise ValueError(f"Malformed record at row {reader.line_num}")
                stock, date = row[idx["PERMNO"]], row[idx["DlyCalDt"]]
                if not stock or not date:
                    raise ValueError(f"Missing key at row {reader.line_num}")
                key = (stock, date)
                values = tuple(row[k] for k in keep)
                if key == prev_key:
                    if values != prev_values:
                        raise ValueError("Conflicting duplicate: non-distribution fields differ")
                    counts["Identical excess records"] += 1
                    continue
                prev_key, prev_values = key, values
                if date not in date_bits:
                    date_bits[date] = 1 << len(date_bits)
                bit = date_bits[date]
                mask = seen.get(stock, 0)
                if mask & bit:
                    raise ValueError("Non-adjacent duplicate detected; investigate before cleaning")
                seen[stock] = mask | bit
                counts["Unique stock-day pairs"] += 1
                if not all(row[k] in allowed for k, allowed in filters):
                    counts["Excluded from common-stock universe"] += 1
                    continue
                counts["Eligible universe observations"] += 1
                eligible_stocks.add(stock)
                if row[idx["ConditionalType"]] != "RW":
                    counts["Not regular-way"] += 1
                    candidate = False
                elif row[idx["TradingStatusFlg"]] != "A":
                    counts["Not active (after regular-way filter)"] += 1
                    candidate = False
                elif row[idx["DlyRetDurFlg"]] not in SINGLE_DAY:
                    counts["Not single trading day (after trading filters)"] += 1
                    candidate = False
                elif not valid_return(row[idx["DlyRet"]]):
                    counts["Invalid return (after duration filter)"] += 1
                    candidate = False
                else:
                    candidate = True
                    counts["Regression candidates before factor merge"] += 1
                    candidate_stocks.add(stock)
                writer.writerow(values + (int(candidate),))
        # Exclusive creation prevents accidental replacement of an existing file.
        os.link(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    for label, count in counts.items():
        print(f"{label}: {count:,}")
    print(f"Unique eligible securities: {len(eligible_stocks):,}")
    print(f"Unique candidate securities: {len(candidate_stocks):,}")
    print(f"Trading dates in raw data: {len(date_bits):,}")
    print(f"Local output: {dest}")
    print("RegressionEligible is provisional until daily factor alignment.")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path.home() / "Documents/Finance_Research/CRSP/crsp_daily_1986_2000.csv.gz"
    parser.add_argument("--input", type=Path, default=default)
    args = parser.parse_args()
    source = args.input.expanduser().resolve(strict=True)
    dest = source.with_name("crsp_daily_1986_2000_clean.csv.gz")
    repo = Path(__file__).resolve().parents[2]
    if source.is_relative_to(repo) or dest.is_relative_to(repo):
        raise ValueError("Store licensed CRSP data outside the Git repository.")
    if source == dest:
        raise ValueError("Input and output must differ.")
    clean(source, dest)


if __name__ == "__main__":
    main()
