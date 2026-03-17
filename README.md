# FRED Building Permits Scraper — JHX-Weighted Permit Tracker

A proprietary JHX-weighted permit tracker using the states that account for the majority of JHX's North American revenue. Provides a 1-2 month forward read on the housing starts data the market reacts to.

## Three Layers

| Layer | Signal | Lead Time | Source |
|-------|--------|-----------|--------|
| 1 | State-level building permits (11 states) | 1-2 months | FRED `[ST]BPPRIVSA` series |
| 2 | NAHB Builder Confidence Index by region | 2-3 months | FRED (NAHB HMI) |
| 3 | Mortgage applications + housing starts mix | 6-12 months | FRED (MBA, Census) |

## States Tracked

TX, FL, NC, GA, AL, SC, VA, TN (core Southern/JHX), plus CA, WA, NV.

## Setup

```bash
pip install -r requirements.txt
export FRED_API_KEY="your_key_here"   # free at https://fred.stlouisfed.org/docs/api/api_key.html
```

## Usage

```bash
# Fetch all three layers, export CSV
python fred_building_permits_scraper.py

# Only Layer 1 (permits), with JSON snapshot
python fred_building_permits_scraper.py --layer 1 --json

# Custom date range
python fred_building_permits_scraper.py --start 2018-01-01 --end 2025-12-31

# Skip CSV export
python fred_building_permits_scraper.py --no-csv
```

## Output

CSV and optional JSON files are written to `output/` (configurable with `--output-dir`).

### Key outputs
- **`state_permits_YYYYMMDD.csv`** — Raw monthly permits by state
- **`jhx_weighted_index_YYYYMMDD.csv`** — JHX revenue-weighted composite index (base 100)
- **`permits_yoy_change_YYYYMMDD.csv`** — Year-over-year percent change by state
- **`south_vs_national_YYYYMMDD.csv`** — South share of national starts + divergence signal

## JHX Weights

Default weights (editable in `JHX_WEIGHTS`):

| State | Weight |
|-------|--------|
| TX | 22% |
| FL | 18% |
| NC | 10% |
| GA | 10% |
| VA | 8% |
| CA | 8% |
| SC | 6% |
| TN | 6% |
| AL | 4% |
| WA | 4% |
| NV | 4% |

## Permits Release Schedule

Building permits data drops on the **17th business day** of each month — before the housing starts print. This gives you a 1-2 month forward read on starts.
