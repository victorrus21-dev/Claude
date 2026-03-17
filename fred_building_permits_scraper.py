"""
FRED Building Permits Scraper — JHX-Weighted Permit Tracker

Layers:
  1. State-level building permits (1-2 month lead on starts)
  2. NAHB Builder Confidence Index by region (2-3 month lead)
  3. Population migration + mortgage application proxies (6-12 month lead)

Usage:
  export FRED_API_KEY="your_key_here"
  python fred_building_permits_scraper.py
"""

import os
import sys
import json
import time
import datetime
import argparse
from typing import Optional

import requests
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FRED_API_BASE = "https://api.stlouisfed.org/fred/series/observations"
FRED_SERIES_BASE = "https://api.stlouisfed.org/fred/series"

# Layer 1 — State building permits (seasonally adjusted, private)
STATE_PERMITS = {
    "TXBPPRIVSA": {"state": "TX", "name": "Texas"},
    "FLBPPRIVSA": {"state": "FL", "name": "Florida"},
    "NCBPPRIVSA": {"state": "NC", "name": "North Carolina"},
    "GABPPRIVSA": {"state": "GA", "name": "Georgia"},
    "ALBPPRIVSA": {"state": "AL", "name": "Alabama"},
    "SCBPPRIVSA": {"state": "SC", "name": "South Carolina"},
    "VABPPRIVSA": {"state": "VA", "name": "Virginia"},
    "TNBPPRIVSA": {"state": "TN", "name": "Tennessee"},
    "CABPPRIVSA": {"state": "CA", "name": "California"},
    "WABPPRIVSA": {"state": "WA", "name": "Washington"},
    "NVBPPRIVSA": {"state": "NV", "name": "Nevada"},
}

# JHX revenue-weight estimates for the core 8 Southern/key states.
# These are illustrative — adjust to match actual JHX revenue exposure.
JHX_WEIGHTS = {
    "TX": 0.22,
    "FL": 0.18,
    "NC": 0.10,
    "GA": 0.10,
    "SC": 0.06,
    "AL": 0.04,
    "VA": 0.08,
    "TN": 0.06,
    "CA": 0.08,
    "WA": 0.04,
    "NV": 0.04,
}

# Layer 2 — NAHB / Housing Market Index series on FRED
# National HMI and regional sub-indices
NAHB_SERIES = {
    "NAHB_NATIONAL": {"id": "HOSINVUSM495N", "name": "NAHB Housing Market Index (National)"},
    "NAHB_SOUTH":    {"id": "HABORSONAQ", "name": "NAHB HMI — South (if available)"},
}

# Layer 3 — Migration / mortgage proxies available on FRED
MIGRATION_MORTGAGE_SERIES = {
    "MBA_PURCHASE": {"id": "MORTAPPW", "name": "MBA Mortgage Applications — Purchase Index"},
    "MBA_REFI":     {"id": "MORTREFIN", "name": "MBA Mortgage Applications — Refinance Index"},
    "PERMITS_NATIONAL": {"id": "PERMIT", "name": "National New Private Housing Permits (SAAR)"},
    "HOUSING_STARTS":   {"id": "HOUST", "name": "National Housing Starts (SAAR)"},
    "SOUTH_STARTS":     {"id": "HOUSTS", "name": "Housing Starts — South (SAAR)"},
}

RETRY_DELAYS = [2, 4, 8, 16]  # exponential back-off seconds


# ---------------------------------------------------------------------------
# FRED API helpers
# ---------------------------------------------------------------------------

def get_fred_api_key() -> str:
    key = os.environ.get("FRED_API_KEY", "")
    if not key:
        print("ERROR: Set the FRED_API_KEY environment variable.")
        print("  Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html")
        sys.exit(1)
    return key


def fetch_fred_series(
    series_id: str,
    api_key: str,
    observation_start: Optional[str] = None,
    observation_end: Optional[str] = None,
    frequency: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch a single FRED series and return a DataFrame with date + value."""
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
    }
    if observation_start:
        params["observation_start"] = observation_start
    if observation_end:
        params["observation_end"] = observation_end
    if frequency:
        params["frequency"] = frequency

    for attempt, delay in enumerate(RETRY_DELAYS):
        try:
            resp = requests.get(FRED_API_BASE, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            break
        except (requests.RequestException, json.JSONDecodeError) as exc:
            if attempt < len(RETRY_DELAYS) - 1:
                print(f"  Retry {attempt+1} for {series_id} after error: {exc}")
                time.sleep(delay)
            else:
                print(f"  FAILED to fetch {series_id}: {exc}")
                return pd.DataFrame(columns=["date", "value"])

    observations = data.get("observations", [])
    if not observations:
        print(f"  No observations returned for {series_id}")
        return pd.DataFrame(columns=["date", "value"])

    df = pd.DataFrame(observations)[["date", "value"]]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    return df


def fetch_series_metadata(series_id: str, api_key: str) -> dict:
    """Fetch metadata for a FRED series."""
    params = {"series_id": series_id, "api_key": api_key, "file_type": "json"}
    try:
        resp = requests.get(FRED_SERIES_BASE, params=params, timeout=30)
        resp.raise_for_status()
        serieses = resp.json().get("seriess", [])
        return serieses[0] if serieses else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Layer 1 — State Building Permits & JHX-Weighted Index
# ---------------------------------------------------------------------------

def fetch_all_state_permits(
    api_key: str,
    start: str = "2015-01-01",
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch building permits for all configured states, return wide DataFrame."""
    frames = {}
    for series_id, meta in STATE_PERMITS.items():
        label = meta["state"]
        print(f"  Fetching {series_id} ({meta['name']})...")
        df = fetch_fred_series(series_id, api_key, observation_start=start, observation_end=end)
        if not df.empty:
            frames[label] = df.set_index("date")["value"].rename(label)
        time.sleep(0.25)  # polite rate-limiting

    if not frames:
        return pd.DataFrame()

    wide = pd.concat(frames.values(), axis=1).sort_index()
    return wide


def compute_jhx_weighted_index(permits_df: pd.DataFrame) -> pd.Series:
    """
    Compute a JHX revenue-weighted permit index.

    For each month the index = sum(state_permits * weight) across available states,
    normalised so the first available month = 100.
    """
    available = [col for col in permits_df.columns if col in JHX_WEIGHTS]
    if not available:
        return pd.Series(dtype=float)

    weights = pd.Series({st: JHX_WEIGHTS[st] for st in available})
    weights = weights / weights.sum()  # re-normalise in case some states are missing

    weighted = permits_df[available].mul(weights)
    index = weighted.sum(axis=1)

    # Normalise to 100 at the first non-NaN observation
    first_valid = index.first_valid_index()
    if first_valid is not None:
        index = index / index.loc[first_valid] * 100

    index.name = "JHX_Weighted_Permit_Index"
    return index


def compute_yoy_changes(permits_df: pd.DataFrame) -> pd.DataFrame:
    """Compute year-over-year percent change for each state column."""
    return permits_df.pct_change(periods=12) * 100


def compute_mom_changes(permits_df: pd.DataFrame) -> pd.DataFrame:
    """Compute month-over-month percent change for each state column."""
    return permits_df.pct_change(periods=1) * 100


# ---------------------------------------------------------------------------
# Layer 2 — NAHB Builder Confidence
# ---------------------------------------------------------------------------

def fetch_nahb_data(api_key: str, start: str = "2015-01-01") -> dict[str, pd.DataFrame]:
    """Fetch NAHB HMI series. Returns dict of DataFrames keyed by label."""
    results = {}
    for label, meta in NAHB_SERIES.items():
        print(f"  Fetching {meta['id']} ({meta['name']})...")
        df = fetch_fred_series(meta["id"], api_key, observation_start=start)
        if not df.empty:
            results[label] = df.set_index("date")
        time.sleep(0.25)
    return results


# ---------------------------------------------------------------------------
# Layer 3 — Migration & Mortgage Proxies
# ---------------------------------------------------------------------------

def fetch_migration_mortgage_data(
    api_key: str, start: str = "2015-01-01"
) -> dict[str, pd.DataFrame]:
    """Fetch national-level housing / mortgage series as longer-lead indicators."""
    results = {}
    for label, meta in MIGRATION_MORTGAGE_SERIES.items():
        print(f"  Fetching {meta['id']} ({meta['name']})...")
        df = fetch_fred_series(meta["id"], api_key, observation_start=start)
        if not df.empty:
            results[label] = df.set_index("date")
        time.sleep(0.25)
    return results


# ---------------------------------------------------------------------------
# South vs. National divergence signal
# ---------------------------------------------------------------------------

def compute_south_vs_national(
    migration_data: dict[str, pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """
    If both South starts and national starts are available, compute the
    South share and its deviation from trailing 12-month average.
    """
    if "SOUTH_STARTS" not in migration_data or "HOUSING_STARTS" not in migration_data:
        return None

    south = migration_data["SOUTH_STARTS"]["value"]
    national = migration_data["HOUSING_STARTS"]["value"]

    combined = pd.DataFrame({"south": south, "national": national}).dropna()
    combined["south_share"] = combined["south"] / combined["national"]
    combined["south_share_ma12"] = combined["south_share"].rolling(12).mean()
    combined["divergence"] = combined["south_share"] - combined["south_share_ma12"]
    return combined


# ---------------------------------------------------------------------------
# Output / reporting
# ---------------------------------------------------------------------------

def print_summary(
    permits_df: pd.DataFrame,
    jhx_index: pd.Series,
    yoy: pd.DataFrame,
    nahb: dict,
    migration: dict,
):
    """Print a concise summary of the latest readings."""
    print("\n" + "=" * 72)
    print("  JHX-WEIGHTED BUILDING PERMIT TRACKER — SUMMARY")
    print("=" * 72)

    # Latest permits by state
    if not permits_df.empty:
        latest_date = permits_df.index[-1].strftime("%Y-%m")
        print(f"\n  Latest permits data: {latest_date}")
        print(f"  {'State':<8} {'Permits':>10} {'YoY %':>10}")
        print(f"  {'-'*28}")
        latest_permits = permits_df.iloc[-1]
        latest_yoy = yoy.iloc[-1] if not yoy.empty else pd.Series(dtype=float)
        for state in permits_df.columns:
            val = latest_permits.get(state, float("nan"))
            yoy_val = latest_yoy.get(state, float("nan"))
            yoy_str = f"{yoy_val:+.1f}%" if pd.notna(yoy_val) else "N/A"
            print(f"  {state:<8} {val:>10,.0f} {yoy_str:>10}")

    # JHX weighted index
    if not jhx_index.empty:
        latest_idx = jhx_index.iloc[-1]
        prev_idx = jhx_index.iloc[-2] if len(jhx_index) > 1 else float("nan")
        mom = (latest_idx / prev_idx - 1) * 100 if pd.notna(prev_idx) else float("nan")
        idx_12 = jhx_index.iloc[-13] if len(jhx_index) > 12 else float("nan")
        yoy_idx = (latest_idx / idx_12 - 1) * 100 if pd.notna(idx_12) else float("nan")
        print(f"\n  JHX-Weighted Permit Index:  {latest_idx:.1f}")
        print(f"    MoM change: {mom:+.1f}%")
        print(f"    YoY change: {yoy_idx:+.1f}%")

    # NAHB
    for label, df in nahb.items():
        if not df.empty:
            latest = df.iloc[-1]["value"]
            print(f"\n  {NAHB_SERIES[label]['name']}: {latest:.0f}")

    # South vs National
    south_div = compute_south_vs_national(migration)
    if south_div is not None and not south_div.empty:
        latest = south_div.iloc[-1]
        print(f"\n  South Share of National Starts: {latest['south_share']:.1%}")
        print(f"    12m avg: {latest['south_share_ma12']:.1%}")
        print(f"    Divergence: {latest['divergence']:+.3f}")

    print("\n" + "=" * 72)


def export_to_csv(
    permits_df: pd.DataFrame,
    jhx_index: pd.Series,
    yoy: pd.DataFrame,
    mom: pd.DataFrame,
    nahb: dict,
    migration: dict,
    output_dir: str = "output",
):
    """Export all data to CSV files."""
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d")

    if not permits_df.empty:
        permits_df.to_csv(os.path.join(output_dir, f"state_permits_{ts}.csv"))
        print(f"  Saved state_permits_{ts}.csv")

    if not jhx_index.empty:
        jhx_index.to_csv(os.path.join(output_dir, f"jhx_weighted_index_{ts}.csv"))
        print(f"  Saved jhx_weighted_index_{ts}.csv")

    if not yoy.empty:
        yoy.to_csv(os.path.join(output_dir, f"permits_yoy_change_{ts}.csv"))
        print(f"  Saved permits_yoy_change_{ts}.csv")

    if not mom.empty:
        mom.to_csv(os.path.join(output_dir, f"permits_mom_change_{ts}.csv"))
        print(f"  Saved permits_mom_change_{ts}.csv")

    for label, df in nahb.items():
        if not df.empty:
            fname = f"nahb_{label.lower()}_{ts}.csv"
            df.to_csv(os.path.join(output_dir, fname))
            print(f"  Saved {fname}")

    for label, df in migration.items():
        if not df.empty:
            fname = f"migration_{label.lower()}_{ts}.csv"
            df.to_csv(os.path.join(output_dir, fname))
            print(f"  Saved {fname}")

    south_div = compute_south_vs_national(migration)
    if south_div is not None and not south_div.empty:
        fname = f"south_vs_national_{ts}.csv"
        south_div.to_csv(os.path.join(output_dir, fname))
        print(f"  Saved {fname}")

    print(f"\n  All files written to {output_dir}/")


def export_to_json(
    permits_df: pd.DataFrame,
    jhx_index: pd.Series,
    output_dir: str = "output",
):
    """Export a JSON snapshot suitable for dashboards / APIs."""
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d")

    snapshot: dict = {"generated": datetime.datetime.now().isoformat(), "layers": {}}

    # Layer 1
    if not permits_df.empty and not jhx_index.empty:
        latest_date = permits_df.index[-1].strftime("%Y-%m-%d")
        state_data = {}
        for col in permits_df.columns:
            state_data[col] = {
                "latest_permits": float(permits_df[col].iloc[-1]),
                "weight": JHX_WEIGHTS.get(col, 0),
            }
        snapshot["layers"]["permits"] = {
            "date": latest_date,
            "jhx_weighted_index": float(jhx_index.iloc[-1]),
            "states": state_data,
        }

    fname = os.path.join(output_dir, f"jhx_tracker_snapshot_{ts}.json")
    with open(fname, "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"  Saved {fname}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="FRED Building Permits Scraper — JHX-Weighted Permit Tracker"
    )
    parser.add_argument(
        "--start",
        default="2015-01-01",
        help="Observation start date (YYYY-MM-DD). Default: 2015-01-01",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Observation end date (YYYY-MM-DD). Default: latest available",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for CSV/JSON output. Default: output/",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip CSV export",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Also export a JSON snapshot",
    )
    parser.add_argument(
        "--layer",
        choices=["1", "2", "3", "all"],
        default="all",
        help="Which layer(s) to fetch. Default: all",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    api_key = get_fred_api_key()

    permits_df = pd.DataFrame()
    jhx_index = pd.Series(dtype=float)
    yoy = pd.DataFrame()
    mom = pd.DataFrame()
    nahb: dict[str, pd.DataFrame] = {}
    migration: dict[str, pd.DataFrame] = {}

    # Layer 1
    if args.layer in ("1", "all"):
        print("\n[Layer 1] Fetching state-level building permits...")
        permits_df = fetch_all_state_permits(api_key, start=args.start, end=args.end)
        if not permits_df.empty:
            jhx_index = compute_jhx_weighted_index(permits_df)
            yoy = compute_yoy_changes(permits_df)
            mom = compute_mom_changes(permits_df)
            print(f"  Loaded {len(permits_df)} months of data for {len(permits_df.columns)} states.")
        else:
            print("  WARNING: No permits data retrieved.")

    # Layer 2
    if args.layer in ("2", "all"):
        print("\n[Layer 2] Fetching NAHB Builder Confidence data...")
        nahb = fetch_nahb_data(api_key, start=args.start)
        if nahb:
            print(f"  Loaded {len(nahb)} NAHB series.")
        else:
            print("  WARNING: No NAHB data retrieved (series may not be public).")

    # Layer 3
    if args.layer in ("3", "all"):
        print("\n[Layer 3] Fetching migration & mortgage proxy data...")
        migration = fetch_migration_mortgage_data(api_key, start=args.start)
        if migration:
            print(f"  Loaded {len(migration)} migration/mortgage series.")
        else:
            print("  WARNING: No migration/mortgage data retrieved.")

    # Summary
    print_summary(permits_df, jhx_index, yoy, nahb, migration)

    # Export
    if not args.no_csv:
        print("\nExporting to CSV...")
        export_to_csv(permits_df, jhx_index, yoy, mom, nahb, migration, output_dir=args.output_dir)

    if args.json:
        print("\nExporting JSON snapshot...")
        export_to_json(permits_df, jhx_index, output_dir=args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
