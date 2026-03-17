#!/usr/bin/env python3
"""
JHX-Weighted Single-Family Permit Index — Backtest vs JHX Revenue
Pulls FRED data, builds weighted index, runs regressions, outputs CSVs.
"""

import sys
import pandas as pd
import numpy as np
from fredapi import Fred
from scipy import stats

FRED_API_KEY = "bc3fac234d8b36cbc94a679fdb97ba23"
START_DATE = "2005-01-01"

# --- Series definitions ---
STATE_SERIES = {
    "TXBP1FHSA": ("TX", 0.20),
    "FLBP1FHSA": ("FL", 0.18),
    "NCBP1FHSA": ("NC", 0.12),
    "GABP1FHSA": ("GA", 0.10),
    "ALBP1FHSA": ("AL", 0.05),
    "SCBP1FHSA": ("SC", 0.05),
    "VABP1FHSA": ("VA", 0.05),
    "TNBP1FHSA": ("TN", 0.05),
    "CABP1FHSA": ("CA", 0.08),
    "WABP1FHSA": ("WA", 0.05),
    "NVBP1FHSA": ("NV", 0.02),
}

COMPARISON_SERIES = ["HOUST", "HOUSTS", "HOUST1F", "HOUSTS1F"]

# Normalize weights
total_w = sum(w for _, w in STATE_SERIES.values())
WEIGHTS = {sid: w / total_w for sid, (_, w) in STATE_SERIES.items()}

# --- JHX Revenue ($M) ---
JHX_REV = {
    "2007-Q2": 424.4, "2007-Q3": 390.1, "2007-Q4": 341.4,
    "2008-Q1": 357.6, "2008-Q2": 365.0, "2008-Q3": 341.9, "2008-Q4": 254.4,
    "2009-Q1": 241.3, "2009-Q2": 284.5, "2009-Q3": 304.2, "2009-Q4": 261.0,
    "2010-Q1": 274.9, "2010-Q2": 318.4, "2010-Q3": 287.6, "2010-Q4": 272.6,
    "2011-Q1": 288.4, "2011-Q2": 313.6, "2011-Q3": 331.6, "2011-Q4": 283.0,
    "2012-Q1": 309.3, "2012-Q2": 339.7, "2012-Q3": 334.4, "2012-Q4": 320.4,
    "2013-Q1": 326.8, "2013-Q2": 372.2, "2013-Q3": 392.0, "2013-Q4": 353.2,
    "2014-Q1": 376.4, "2014-Q2": 416.8, "2014-Q3": 440.4, "2014-Q4": 388.4,
    "2015-Q1": 411.3, "2015-Q2": 428.3, "2015-Q3": 450.2, "2015-Q4": 413.9,
    "2016-Q1": 435.8, "2016-Q2": 477.7, "2016-Q3": 495.8, "2016-Q4": 453.8,
    "2017-Q1": 494.3, "2017-Q2": 507.7, "2017-Q3": 525.8, "2017-Q4": 495.1,
    "2018-Q1": 525.9, "2018-Q2": 651.0, "2018-Q3": 644.6, "2018-Q4": 586.2,
    "2019-Q1": 624.8, "2019-Q2": 656.8, "2019-Q3": 660.1, "2019-Q4": 616.7,
    "2020-Q1": 673.2, "2020-Q2": 626.3, "2020-Q3": 736.8, "2020-Q4": 738.6,
    "2021-Q1": 807.0, "2021-Q2": 843.3, "2021-Q3": 903.2, "2021-Q4": 900.0,
    "2022-Q1": 968.2, "2022-Q2": 1000.9, "2022-Q3": 997.6, "2022-Q4": 860.8,
    "2023-Q1": 917.8, "2023-Q2": 954.3, "2023-Q3": 998.8, "2023-Q4": 978.3,
    "2024-Q1": 1004.9, "2024-Q2": 991.9, "2024-Q3": 960.8, "2024-Q4": 953.3,
    "2025-Q1": 971.5, "2025-Q2": 899.9,
}


def fetch_all_series(fred):
    """Fetch all FRED series into a single monthly DataFrame."""
    all_series = {}

    # State permit series
    for sid, (state, _) in STATE_SERIES.items():
        print(f"  Fetching {sid} ({state})...")
        try:
            s = fred.get_series(sid, observation_start=START_DATE)
            all_series[sid] = s
        except Exception as e:
            print(f"    FAILED: {e}")

    # Comparison series
    for sid in COMPARISON_SERIES:
        print(f"  Fetching {sid}...")
        try:
            s = fred.get_series(sid, observation_start=START_DATE)
            all_series[sid] = s
        except Exception as e:
            print(f"    FAILED: {e}")

    df = pd.DataFrame(all_series)
    df.index = pd.to_datetime(df.index)
    # Resample to month-end to align all series
    df = df.resample("ME").last()
    # Drop rows where all state permit series are NaN (incomplete months)
    state_cols = [s for s in STATE_SERIES.keys() if s in df.columns]
    df = df.dropna(subset=state_cols, how="all")
    print(f"  Loaded {len(df)} months, {len(df.columns)} series.\n")
    return df


def build_weighted_index(df):
    """Build JHX-weighted SF permit index from state series."""
    weighted = pd.Series(0.0, index=df.index)
    for sid, w in WEIGHTS.items():
        if sid in df.columns:
            weighted += df[sid].fillna(0) * w
    df["JHX_SF_PERMIT_IDX"] = weighted
    return df


def to_quarterly(df):
    """Aggregate monthly to quarterly by averaging within each calendar quarter."""
    qdf = df.resample("QE").mean()
    # Convert index to period for clean quarter labels
    qdf.index = qdf.index.to_period("Q")
    return qdf


def compute_yoy(series, name):
    """Compute YoY % change (current vs 4 quarters ago)."""
    return series.pct_change(4) * 100


def run_regression(y, x, label):
    """OLS regression of y on x, return stats dict."""
    mask = y.notna() & x.notna()
    y_clean, x_clean = y[mask], x[mask]
    n = len(y_clean)
    if n < 5:
        return None
    slope, intercept, r, p, se = stats.linregress(x_clean, y_clean)
    return {
        "Predictor": label,
        "R²": r ** 2,
        "Corr": r,
        "Beta": slope,
        "Intercept": intercept,
        "p-value": p,
        "n": n,
    }


def main():
    fred = Fred(api_key=FRED_API_KEY)

    # 1. Fetch data
    print("=" * 72)
    print("STEP 1: Fetching FRED data...")
    print("=" * 72)
    monthly = fetch_all_series(fred)

    # 2. Build weighted index
    print("STEP 2: Building JHX-weighted SF permit index...")
    monthly = build_weighted_index(monthly)
    print(f"  Latest month: {monthly.index[-1].strftime('%Y-%m')}")
    print(f"  JHX index latest: {monthly['JHX_SF_PERMIT_IDX'].iloc[-1]:,.0f}\n")

    # 3. Aggregate to quarterly
    print("STEP 3: Aggregating to quarterly...")
    qdf = to_quarterly(monthly)

    # Add lagged permit index (1Q and 2Q)
    qdf["JHX_IDX_LAG1"] = qdf["JHX_SF_PERMIT_IDX"].shift(1)
    qdf["JHX_IDX_LAG2"] = qdf["JHX_SF_PERMIT_IDX"].shift(2)
    print(f"  Quarterly observations: {len(qdf)}\n")

    # 4. Build JHX revenue series
    print("STEP 4: Building JHX revenue series...")
    rev_index = pd.PeriodIndex([pd.Period(k, freq="Q") for k in JHX_REV.keys()])
    rev_series = pd.Series(list(JHX_REV.values()), index=rev_index, name="JHX_Rev_M")
    qdf["JHX_Rev"] = rev_series
    print(f"  JHX revenue quarters: {rev_series.notna().sum()}\n")

    # 5. Compute YoY % changes
    print("STEP 5: Computing YoY % changes...")
    yoy_cols = {}

    # JHX revenue YoY
    qdf["JHX_Rev_YoY"] = compute_yoy(qdf["JHX_Rev"], "JHX Rev")

    # Predictor YoY series
    predictor_map = {
        "HOUST": "Nat Total Starts",
        "HOUST1F": "Nat SF Starts",
        "HOUSTS": "South Total Starts",
        "HOUSTS1F": "South SF Starts",
        "JHX_SF_PERMIT_IDX": "JHX Wtd SF Permits",
        "JHX_IDX_LAG1": "JHX Wtd SF Permits (L1Q)",
        "JHX_IDX_LAG2": "JHX Wtd SF Permits (L2Q)",
    }

    for col, label in predictor_map.items():
        yoy_name = f"{col}_YoY"
        qdf[yoy_name] = compute_yoy(qdf[col], label)
        yoy_cols[col] = yoy_name

    print(f"  YoY series computed for {len(predictor_map)} predictors.\n")

    # 6. Run regressions
    print("=" * 72)
    print("STEP 6: Running regressions — JHX Rev YoY vs each predictor YoY")
    print("=" * 72)

    windows = {
        "Full Sample": None,
        "2016-Q1 to 2025-Q2": (pd.Period("2016Q1", freq="Q"), pd.Period("2025Q2", freq="Q")),
        "2012-Q1 to 2025-Q2": (pd.Period("2012Q1", freq="Q"), pd.Period("2025Q2", freq="Q")),
    }

    all_results = {}

    for window_name, bounds in windows.items():
        print(f"\n--- Window: {window_name} ---")

        if bounds:
            mask = (qdf.index >= bounds[0]) & (qdf.index <= bounds[1])
            sub = qdf[mask]
        else:
            sub = qdf

        results = []
        for col, label in predictor_map.items():
            yoy_name = yoy_cols[col]
            res = run_regression(sub["JHX_Rev_YoY"], sub[yoy_name], label)
            if res:
                results.append(res)

        rdf = pd.DataFrame(results).sort_values("R²", ascending=False).reset_index(drop=True)
        rdf.index = rdf.index + 1
        all_results[window_name] = rdf

        print(rdf.to_string(
            formatters={
                "R²": "{:.4f}".format,
                "Corr": "{:+.4f}".format,
                "Beta": "{:+.4f}".format,
                "Intercept": "{:+.3f}".format,
                "p-value": "{:.2e}".format,
                "n": "{:.0f}".format,
            }
        ))

    # 7. Summary table — 2016+ window ranked by R²
    print("\n")
    print("=" * 72)
    print("SUMMARY: Predictors ranked by R² (2016-Q1 to 2025-Q2)")
    print("=" * 72)
    summary = all_results["2016-Q1 to 2025-Q2"]
    print(summary.to_string(
        formatters={
            "R²": "{:.4f}".format,
            "Corr": "{:+.4f}".format,
            "Beta": "{:+.4f}".format,
            "Intercept": "{:+.3f}".format,
            "p-value": "{:.2e}".format,
            "n": "{:.0f}".format,
        }
    ))

    # 8. Latest quarterly reading
    print("\n")
    print("=" * 72)
    print("LATEST QUARTERLY READINGS")
    print("=" * 72)

    last_q = qdf.index[-1]
    prev_q = qdf.index[-2] if len(qdf) > 1 else None

    print(f"  Quarter: {last_q}")
    print(f"  JHX-Weighted SF Permit Index: {qdf.loc[last_q, 'JHX_SF_PERMIT_IDX']:,.0f}")
    jhx_yoy = qdf.loc[last_q, "JHX_SF_PERMIT_IDX_YoY"]
    print(f"    YoY: {jhx_yoy:+.1f}%" if not np.isnan(jhx_yoy) else "    YoY: N/A")

    for sid, label in [("HOUST", "National Total Starts"), ("HOUST1F", "National SF Starts"),
                       ("HOUSTS", "South Total Starts"), ("HOUSTS1F", "South SF Starts")]:
        if sid in qdf.columns:
            val = qdf.loc[last_q, sid]
            yoy_val = qdf.loc[last_q, f"{sid}_YoY"]
            yoy_str = f"{yoy_val:+.1f}%" if not np.isnan(yoy_val) else "N/A"
            print(f"  {label}: {val:,.0f}  (YoY: {yoy_str})")

    if "JHX_Rev" in qdf.columns and not np.isnan(qdf.loc[last_q, "JHX_Rev"]):
        print(f"  JHX Revenue: ${qdf.loc[last_q, 'JHX_Rev']:,.1f}M")
        rev_yoy = qdf.loc[last_q, "JHX_Rev_YoY"]
        print(f"    YoY: {rev_yoy:+.1f}%" if not np.isnan(rev_yoy) else "    YoY: N/A")

    # 9. Save CSVs
    print("\n")
    print("=" * 72)
    print("SAVING CSV FILES")
    print("=" * 72)

    # Monthly CSV
    monthly_out = monthly.copy()
    monthly_out.index.name = "date"
    monthly_out.to_csv("output/jhx_permit_monthly.csv")
    print(f"  Saved output/jhx_permit_monthly.csv ({len(monthly_out)} rows)")

    # Quarterly backtest CSV
    qdf_out = qdf.copy()
    qdf_out.index.name = "quarter"
    qdf_out.to_csv("output/jhx_quarterly_backtest.csv")
    print(f"  Saved output/jhx_quarterly_backtest.csv ({len(qdf_out)} rows)")

    print("\nDone.")


if __name__ == "__main__":
    main()
