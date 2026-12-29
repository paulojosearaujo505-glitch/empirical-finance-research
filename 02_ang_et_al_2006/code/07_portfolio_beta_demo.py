"""Teaching exercise: monthly volatility betas for public FF 25 portfolios.

Implements Ang et al. (2006), equation (3), on size/book-to-market
portfolios instead of individual stocks. NOT a replication of Table I.
Uses current-vintage FF market excess returns and aligned original VXO.
Source: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
"""
import csv
import io
import re
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
       "25_Portfolios_5x5_Daily_CSV.zip")
MIN_OBS = 18


def parse_portfolios(text):
    """Extract the first value-weighted daily return section."""
    rows = list(csv.reader(io.StringIO(text)))
    marker = next((i for i, row in enumerate(rows)
                   if "value weighted" in " ".join(row).lower()), None)
    if marker is None:
        raise ValueError("Value-weighted section not found.")
    header = next((i for i in range(marker + 1, len(rows))
                   if len(rows[i]) == 26 and not rows[i][0].strip()), None)
    if header is None:
        raise ValueError("Portfolio header not found.")
    names = [v.strip() for v in rows[header][1:]]
    if len(set(names)) != 25 or not all(names):
        raise ValueError("Invalid portfolio labels.")
    values = []
    for row in rows[header + 1:]:
        if not row or not re.fullmatch(r"\d{8}", row[0].strip()):
            if values:
                break
            continue
        if len(row) != 26:
            raise ValueError("Malformed daily portfolio row.")
        values.append(row)
    if not values:
        raise ValueError("No portfolio observations.")
    df = pd.DataFrame(values, columns=["Date", *names])
    df["Date"] = pd.to_datetime(df["Date"].str.strip(), format="%Y%m%d")
    df = df.set_index("Date").sort_index().astype(float)
    if df.index.has_duplicates:
        raise ValueError("Duplicate portfolio dates.")
    return df.replace([-99.99, -999], np.nan) / 100


def estimate_monthly(portfolios, factors):
    """Estimate OLS separately for each portfolio and calendar month."""
    joined = factors.join(portfolios, how="inner", validate="one_to_one")
    records = []
    for month, group in joined.groupby(joined.index.to_period("M")):
        for name in portfolios.columns:
            sample = group[["Mkt-RF", "Delta_decimal", "RF", name]].dropna()
            if len(sample) < MIN_OBS:
                continue
            x = np.column_stack([np.ones(len(sample)),
                                 sample[["Mkt-RF", "Delta_decimal"]].to_numpy()])
            y = (sample[name] - sample["RF"]).to_numpy()
            coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
            if rank < x.shape[1]:
                continue
            residual = y - x @ coef
            tss = np.sum((y - y.mean()) ** 2)
            r2 = 1 - np.sum(residual ** 2) / tss if tss > 0 else np.nan
            records.append({"Month": str(month), "Portfolio": name,
                            "N_obs": len(sample), "Daily_intercept": coef[0],
                            "Market_beta": coef[1], "Volatility_beta": coef[2],
                            "R_squared": r2})
    if not records:
        raise ValueError("No eligible regressions.")
    return pd.DataFrame(records)


def main():
    with urlopen(URL, timeout=60) as response:
        payload = response.read()
    with ZipFile(io.BytesIO(payload)) as archive:
        member = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        portfolios = parse_portfolios(archive.read(member).decode("utf-8-sig"))
    portfolios = portfolios.loc["1986-01-01":"2000-12-31"]
    if portfolios.empty:
        raise ValueError("Original demonstration sample unavailable.")
    portfolios.to_csv(DATA / "ff25_daily_demo.csv")
    factors = pd.read_csv(DATA / "ff3_vxo_original_aligned.csv",
                          parse_dates=["Date"]).set_index("Date").sort_index()
    results = estimate_monthly(portfolios, factors)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "portfolio_volatility_beta_demo.csv"
    results.to_csv(path, index=False)
    print("--- Portfolio-level demonstration (NOT Table I replication) ---")
    print(f"Portfolio-month regressions: {len(results):,}")
    print(f"Months represented: {results['Month'].nunique()}")
    print(f"Portfolios represented: {results['Portfolio'].nunique()}")
    print("\nFirst month:")
    first = results.loc[results["Month"] == results["Month"].min()]
    print(first[["Portfolio", "N_obs", "Market_beta", "Volatility_beta",
                 "R_squared"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
