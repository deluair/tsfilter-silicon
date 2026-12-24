#!/usr/bin/env python3
"""Fetch real public U.S. macroeconomic and state-level time series from FRED.

Primary source: Federal Reserve Economic Data (FRED), Federal Reserve Bank of St. Louis.
URL template: https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES_ID>

Builds two balanced, unimputed, LF-normalized primary-source panels:
  1. `data/fred_macro_quarterly.csv` — 32 canonical U.S. quarterly macroeconomic series
     (16 native quarterly NIPA/productivity series + 16 quarterly-averaged monthly macro
     indicators), transformed as ln(x) for positive real/price/quantity series and levels
     for interest/unemployment rates.
  2. `data/fred_panel_128_monthly.csv` — 128 real monthly U.S. macroeconomic & state-level
     series (50 state unemployment rates + 50 state nonfarm payrolls + 28 national monthly
     indicators) for multi-series NEON batch benchmarking.
  3. `data/usrec_quarterly.csv` & `data/usrec_monthly.csv` — official NBER recession dates.

All files are LF-normalized and SHA-256 pinned in `data/manifest.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import math
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="

# 50 U.S. state postal codes (alphabetical)
US_STATES = [
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "IA", "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD",
    "ME", "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE", "NH",
    "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
]

# 32 canonical U.S. quarterly macroeconomic series (16 native quarterly + 16 monthly->quarterly)
# Tuple: (series_id, title, units, native_freq, transform)
# transform: "log" -> ln(x), "level" -> x
QUARTERLY_SPECS: list[tuple[str, str, str, str, str]] = [
    # 16 Native Quarterly NIPA & Productivity Series
    ("GDPC1", "Real Gross Domestic Product", "Billions of Chained 2017 Dollars, SAAR", "Q", "log"),
    ("PCECC96", "Real Personal Consumption Expenditures", "Billions of Chained 2017 Dollars, SAAR", "Q", "log"),
    ("GPDIC1", "Real Gross Private Domestic Investment", "Billions of Chained 2017 Dollars, SAAR", "Q", "log"),
    ("GCEC1", "Real Government Consumption & Gross Investment", "Billions of Chained 2017 Dollars, SAAR", "Q", "log"),
    ("EXPGSC1", "Real Exports of Goods and Services", "Billions of Chained 2017 Dollars, SAAR", "Q", "log"),
    ("IMPGSC1", "Real Imports of Goods and Services", "Billions of Chained 2017 Dollars, SAAR", "Q", "log"),
    ("OUTNFB", "Nonfarm Business Sector: Real Output", "Index 2017=100, SA", "Q", "log"),
    ("COMPNFB", "Nonfarm Business Sector: Compensation Per Hour", "Index 2017=100, SA", "Q", "log"),
    ("FINSLC1", "Real Final Sales of Domestic Product", "Billions of Chained 2017 Dollars, SAAR", "Q", "log"),
    ("DPIC96", "Real Disposable Personal Income", "Billions of Chained 2017 Dollars, SAAR", "Q", "log"),
    ("ULCNFB", "Nonfarm Business Sector: Unit Labor Costs", "Index 2017=100, SA", "Q", "log"),
    ("PNFI", "Private Nonresidential Fixed Investment", "Billions of Dollars, SAAR", "Q", "log"),
    ("GDPDEF", "Gross Domestic Product: Implicit Price Deflator", "Index 2017=100, SA", "Q", "log"),
    ("PCECTPI", "Personal Consumption Expenditures: Chain-type Price Index", "Index 2017=100, SA", "Q", "log"),
    ("OPHNFB", "Nonfarm Business Sector: Labor Productivity (Output Per Hour)", "Index 2017=100, SA", "Q", "log"),
    ("HOANBS", "Nonfarm Business Sector: Hours Worked for All Workers", "Index 2017=100, SA", "Q", "log"),
    # 16 Monthly Macroeconomic Indicators (averaged to quarterly mean)
    ("INDPRO", "Industrial Production: Total Index", "Index 2017=100, SA", "M", "log"),
    ("PAYEMS", "All Employees, Total Nonfarm", "Thousands of Persons, SA", "M", "log"),
    ("UNRATE", "Unemployment Rate", "Percent, SA", "M", "level"),
    ("CPIAUCSL", "Consumer Price Index: All Urban Consumers (All Items)", "Index 1982-1984=100, SA", "M", "log"),
    ("FEDFUNDS", "Federal Funds Effective Rate", "Percent, NSA", "M", "level"),
    ("GS10", "Market Yield on U.S. Treasury Securities at 10-Year Constant Maturity", "Percent, NSA", "M", "level"),
    ("TB3MS", "3-Month Treasury Bill Secondary Market Rate", "Percent, NSA", "M", "level"),
    ("HOUST", "New Privately-Owned Housing Units Started", "Thousands of Units, SAAR", "M", "log"),
    ("M2SL", "M2 Money Stock", "Billions of Dollars, SA", "M", "log"),
    ("CE16OV", "Employment Level (Civilian)", "Thousands of Persons, SA", "M", "log"),
    ("MANEMP", "All Employees, Manufacturing", "Thousands of Persons, SA", "M", "log"),
    ("USPRIV", "All Employees, Total Private", "Thousands of Persons, SA", "M", "log"),
    ("AWHMAN", "Average Weekly Hours of Production Employees, Manufacturing", "Hours, SA", "M", "log"),
    ("PPIACO", "Producer Price Index by Commodity: All Commodities", "Index 1982=100, NSA", "M", "log"),
    ("AAA", "Moody's Seasoned Aaa Corporate Bond Yield", "Percent, NSA", "M", "level"),
    ("BAA", "Moody's Seasoned Baa Corporate Bond Yield", "Percent, NSA", "M", "level"),
]

# 12 additional national monthly indicators so 16 + 12 = 28 national + 50 state UR + 50 state NA = 128 monthly series
EXTRA_MONTHLY_SPECS: list[tuple[str, str, str, str, str]] = [
    ("RPI", "Real Personal Income", "Billions of Chained 2017 Dollars, SAAR", "M", "log"),
    ("W875RX1", "Real Personal Income Excluding Current Transfer Receipts", "Billions of Chained 2017 Dollars, SAAR", "M", "log"),
    ("DPCERA3M086SBEA", "Real Personal Consumption Expenditures (Quantity Index)", "Index 2017=100, SA", "M", "log"),
    ("IPCONGD", "Industrial Production: Consumer Goods", "Index 2017=100, SA", "M", "log"),
    ("IPBUSEQ", "Industrial Production: Business Equipment", "Index 2017=100, SA", "M", "log"),
    ("USGOOD", "All Employees, Goods-Producing", "Thousands of Persons, SA", "M", "log"),
    ("SRVPRD", "All Employees, Service-Providing", "Thousands of Persons, SA", "M", "log"),
    ("USTPU", "All Employees, Trade, Transportation, and Utilities", "Thousands of Persons, SA", "M", "log"),
    ("UEMPMEAN", "Average Weeks Unemployed", "Weeks, SA", "M", "level"),
    ("CLF16OV", "Civilian Labor Force Level", "Thousands of Persons, SA", "M", "log"),
    ("GS1", "Market Yield on U.S. Treasury Securities at 1-Year Constant Maturity", "Percent, NSA", "M", "level"),
    ("GS5", "Market Yield on U.S. Treasury Securities at 5-Year Constant Maturity", "Percent, NSA", "M", "level"),
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_fred_csv(series_id: str, path: pathlib.Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(header) != 2 or header[1] != series_id:
            raise ValueError(f"Unexpected FRED header for {series_id}: {header}")
        for date_str, val_str in reader:
            s = val_str.strip()
            if s and s != ".":
                out[date_str.strip()] = float(s)
    return out


def fetch_one(series_id: str, dst: pathlib.Path, local_only: bool) -> tuple[str, dict[str, float]]:
    if not local_only:
        url = f"{FRED_BASE}{series_id}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "30", "-A", "curl/8.7", url],
            check=True,
            capture_output=True,
        )
        # Normalize CRLF -> LF immediately so SHA-256 is deterministic across platforms
        raw_lf = res.stdout.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        dst.write_bytes(raw_lf)
    if not dst.is_file():
        raise FileNotFoundError(f"Missing raw CSV for {series_id}: {dst}")
    return series_id, parse_fred_csv(series_id, dst)


def monthly_to_quarterly(m_data: dict[str, float]) -> dict[str, float]:
    """Average monthly observations into YYYY-MM-01 quarter-start dates (requires all 3 months)."""
    buckets: dict[str, list[float]] = {}
    for d_str, val in m_data.items():
        year = int(d_str[0:4])
        month = int(d_str[5:7])
        q_month = ((month - 1) // 3) * 3 + 1
        q_key = f"{year:04d}-{q_month:02d}-01"
        buckets.setdefault(q_key, []).append(val)
    return {k: sum(vs) / len(vs) for k, vs in buckets.items() if len(vs) == 3}


def write_lf_csv(path: pathlib.Path, header: list[str], rows: list[list[str]]) -> None:
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(row))
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch primary-source FRED datasets for tsfilter-silicon.")
    ap.add_argument(
        "--local",
        action="store_true",
        help="Rebuild quarterly panel & USREC CSVs from data/raw/ (keeps pinned 128-series monthly panel when its 112 monthly-only raw CSVs are not retained).",
    )
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Full list of series to fetch
    monthly_specs_128: list[tuple[str, str, str, str, str]] = []
    for sp in QUARTERLY_SPECS:
        if sp[3] == "M":
            monthly_specs_128.append(sp)
    monthly_specs_128.extend(EXTRA_MONTHLY_SPECS)
    for st in US_STATES:
        monthly_specs_128.append((f"{st}UR", f"Unemployment Rate in {st}", "Percent, SA", "M", "level"))
    for st in US_STATES:
        monthly_specs_128.append((f"{st}NA", f"All Employees: Total Nonfarm in {st}", "Thousands of Persons, SA", "M", "log"))
    assert len(monthly_specs_128) == 128, f"Expected 128 monthly series, got {len(monthly_specs_128)}"

    all_ids: list[str] = ["USREC"]
    seen = {"USREC"}
    for sp in QUARTERLY_SPECS + monthly_specs_128:
        if sp[0] not in seen:
            all_ids.append(sp[0])
            seen.add(sp[0])

    if args.local:
        # In --local mode, only require the 33 pinned quarterly raw CSVs if 128-series panel exists
        m_path_existing = DATA_DIR / "fred_panel_128_monthly.csv"
        usrec_m_existing = DATA_DIR / "usrec_monthly.csv"
        if m_path_existing.is_file() and usrec_m_existing.is_file():
            all_ids = ["USREC"] + [sp[0] for sp in QUARTERLY_SPECS]
            rebuild_monthly = False
        else:
            rebuild_monthly = True
    else:
        rebuild_monthly = True

    print(f"Fetching {len(all_ids)} primary-source FRED series ({'local' if args.local else 'live'})...")
    series_data: dict[str, dict[str, float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futs = {
            pool.submit(fetch_one, sid, RAW_DIR / f"{sid}.csv", args.local): sid
            for sid in all_ids
        }
        for fut in concurrent.futures.as_completed(futs):
            sid = futs[fut]
            try:
                _, data = fut.result()
                series_data[sid] = data
            except Exception as exc:
                print(f"ERROR fetching {sid}: {exc}", file=sys.stderr)
                raise

    # 1. Build 32-series balanced Quarterly Macroeconomic Panel (1960-01-01 .. longest contiguous run)
    q_maps: dict[str, dict[str, float]] = {}
    for sid, _, _, freq, _ in QUARTERLY_SPECS:
        if freq == "Q":
            q_maps[sid] = series_data[sid]
        else:
            q_maps[sid] = monthly_to_quarterly(series_data[sid])

    common_q_all = sorted(
        d for d in set.intersection(*(set(m.keys()) for m in q_maps.values()))
        if d >= "1960-01-01"
    )
    common_q: list[str] = []
    for d in common_q_all:
        if not common_q:
            common_q.append(d)
            continue
        prev = common_q[-1]
        py, pm = int(prev[0:4]), int(prev[5:7])
        ny, nm = (py + 1, 1) if pm == 10 else (py, pm + 3)
        if d == f"{ny:04d}-{nm:02d}-01":
            common_q.append(d)
        else:
            break
    if len(common_q) < 200:
        raise RuntimeError(f"Too few contiguous common quarters: {len(common_q)}")

    q_header = ["date"] + [sp[0] for sp in QUARTERLY_SPECS]
    q_rows: list[list[str]] = []
    for d in common_q:
        row = [d]
        for sid, _, _, _, xform in QUARTERLY_SPECS:
            val = q_maps[sid][d]
            if xform == "log":
                if val <= 0.0:
                    raise ValueError(f"Non-positive value for log series {sid} at {d}: {val}")
                val = math.log(val)
            row.append(f"{val:.12f}")
        q_rows.append(row)
    q_path = DATA_DIR / "fred_macro_quarterly.csv"
    write_lf_csv(q_path, q_header, q_rows)

    # Quarterly USREC (1 if any month in the quarter is in NBER recession)
    usrec_m = series_data["USREC"]
    usrec_q_rows: list[list[str]] = []
    for d in common_q:
        yr = int(d[0:4])
        m0 = int(d[5:7])
        ms = [f"{yr:04d}-{m0 + k:02d}-01" for k in range(3)]
        flag = 1 if any(usrec_m.get(mk, 0.0) >= 0.5 for mk in ms) else 0
        usrec_q_rows.append([d, str(flag)])
    usrec_q_path = DATA_DIR / "usrec_quarterly.csv"
    write_lf_csv(usrec_q_path, ["date", "USREC"], usrec_q_rows)

    # 2. Build 128-series balanced Monthly Macro + 50-State Panel (1990-01-01 .. longest contiguous run)
    m_path = DATA_DIR / "fred_panel_128_monthly.csv"
    usrec_m_path = DATA_DIR / "usrec_monthly.csv"
    if rebuild_monthly:
        m_sets = [set(series_data[sp[0]].keys()) for sp in monthly_specs_128]
        common_m_all = sorted(d for d in set.intersection(*m_sets) if d >= "1990-01-01")
        common_m: list[str] = []
        for d in common_m_all:
            if not common_m:
                common_m.append(d)
                continue
            prev = common_m[-1]
            py, pm = int(prev[0:4]), int(prev[5:7])
            ny, nm = (py + 1, 1) if pm == 12 else (py, pm + 1)
            if d == f"{ny:04d}-{nm:02d}-01":
                common_m.append(d)
            else:
                break
        if len(common_m) < 360:
            raise RuntimeError(f"Too few contiguous common months: {len(common_m)}")

        m_header = ["date"] + [sp[0] for sp in monthly_specs_128]
        m_rows: list[list[str]] = []
        for d in common_m:
            row = [d]
            for sid, _, _, _, xform in monthly_specs_128:
                val = series_data[sid][d]
                if xform == "log":
                    if val <= 0.0:
                        raise ValueError(f"Non-positive value for log series {sid} at {d}: {val}")
                    val = math.log(val)
                row.append(f"{val:.12f}")
            m_rows.append(row)
        write_lf_csv(m_path, m_header, m_rows)

        usrec_m_rows = [[d, str(int(usrec_m.get(d, 0.0) >= 0.5))] for d in common_m]
        write_lf_csv(usrec_m_path, ["date", "USREC"], usrec_m_rows)
    else:
        with m_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            common_m = [r[0] for r in reader]
        usrec_m_rows = [[d, str(int(usrec_m.get(d, 0.0) >= 0.5))] for d in common_m]
        write_lf_csv(usrec_m_path, ["date", "USREC"], usrec_m_rows)

    # Save SHA-256 manifest for the 33 retained quarterly+USREC raw CSVs and all 4 derived panels.
    # For the 128-series monthly panel, 16 national series share raw CSVs with the quarterly panel;
    # the remaining 112 state/national series are pinned via the derived panel CSV + IDs/transforms.
    raw_manifest: dict[str, dict] = {}
    for sp in QUARTERLY_SPECS:
        sid, title, units, freq, xform = sp
        rp = RAW_DIR / f"{sid}.csv"
        raw_manifest[sid] = {
            "path": f"data/raw/{sid}.csv",
            "url": f"{FRED_BASE}{sid}",
            "title": title,
            "units": units,
            "native_frequency": freq,
            "transform": xform,
            "obs_count": len(series_data[sid]),
            "sha256": sha256_file(rp),
            "bytes": rp.stat().st_size,
        }
    rp_rec = RAW_DIR / "USREC.csv"
    raw_manifest["USREC"] = {
        "path": "data/raw/USREC.csv",
        "url": f"{FRED_BASE}USREC",
        "title": "NBER based Recession Indicators for the United States",
        "units": "+1 or 0",
        "native_frequency": "M",
        "transform": "indicator",
        "obs_count": len(series_data["USREC"]),
        "sha256": sha256_file(rp_rec),
        "bytes": rp_rec.stat().st_size,
    }

    # Remove non-manifest extra raw CSVs to keep repo lean (derived 128-series panel CSV is pinned!)
    keep_raw = {f"{sid}.csv" for sid in raw_manifest}
    for p in RAW_DIR.glob("*.csv"):
        if p.name not in keep_raw:
            p.unlink()

    manifest = {
        "source": "Federal Reserve Economic Data (FRED), Federal Reserve Bank of St. Louis",
        "retrieved_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "references": [
            "Hodrick, R. J., & Prescott, E. C. (1997). Postwar U.S. Business Cycles: An Empirical Investigation. Journal of Money, Credit and Banking, 29(1), 1-16.",
            "Baxter, M., & King, R. G. (1999). Measuring Business Cycles: Approximate Band-Pass Filters for Macroeconomic Time Series. Review of Economics and Statistics, 81(4), 575-593.",
            "Christiano, L. J., & Fitzgerald, T. J. (2003). The Band Pass Filter. International Economic Review, 44(2), 435-465.",
            "Hamilton, J. D. (2018). Why You Should Never Use the Hodrick-Prescott Filter. Review of Economics and Statistics, 100(5), 831-843.",
        ],
        "quarterly_raw_series": raw_manifest,
        "monthly_provenance_note": (
            "16 of 128 monthly series (national macro series shared with the quarterly panel) have raw CSVs "
            "retained in data/raw/. The remaining 112 monthly-only state/national series are pinned via the "
            "derived panel CSV (data/fred_panel_128_monthly.csv) with exact FRED IDs and transforms listed below; "
            "full regeneration of all 128 raw series requires live `python3 scripts/fetch_fred_data.py`."
        ),
        "monthly_128_series_ids": [sp[0] for sp in monthly_specs_128],
        "monthly_128_transforms": {sp[0]: sp[4] for sp in monthly_specs_128},
        "derived_datasets": {
            "fred_macro_quarterly": {
                "path": "data/fred_macro_quarterly.csv",
                "n_series": len(QUARTERLY_SPECS),
                "n_obs": len(common_q),
                "start_date": common_q[0],
                "end_date": common_q[-1],
                "sha256": sha256_file(q_path),
                "bytes": q_path.stat().st_size,
            },
            "fred_panel_128_monthly": {
                "path": "data/fred_panel_128_monthly.csv",
                "n_series": len(monthly_specs_128),
                "n_obs": len(common_m),
                "start_date": common_m[0],
                "end_date": common_m[-1],
                "sha256": sha256_file(m_path),
                "bytes": m_path.stat().st_size,
            },
            "usrec_quarterly": {
                "path": "data/usrec_quarterly.csv",
                "n_obs": len(usrec_q_rows),
                "start_date": common_q[0],
                "end_date": common_q[-1],
                "sha256": sha256_file(usrec_q_path),
                "bytes": usrec_q_path.stat().st_size,
            },
            "usrec_monthly": {
                "path": "data/usrec_monthly.csv",
                "n_obs": len(usrec_m_rows),
                "start_date": common_m[0],
                "end_date": common_m[-1],
                "sha256": sha256_file(usrec_m_path),
                "bytes": usrec_m_path.stat().st_size,
            },
        },
    }
    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(
        f"DONE: Quarterly panel {len(QUARTERLY_SPECS)}x{len(common_q)} "
        f"({common_q[0]}..{common_q[-1]}), Monthly panel 128x{len(common_m)} "
        f"({common_m[0]}..{common_m[-1]})."
    )


if __name__ == "__main__":
    main()
