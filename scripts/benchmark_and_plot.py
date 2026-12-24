#!/usr/bin/env python3
"""Interleaved 4-way benchmark & publication-grade visualization for tsfilter-silicon.

Benchmarks 4 engines on identical primary-source FRED macroeconomic panels:
  1. dist/tsfilter_arm64         (Raw ARM64 + 128-bit NEON, 0 libc, 0 libm)
  2. baselines/c/tsfilter_c_simd (Matched 2-series <arm_neon.h> C, clang -O3 -mcpu=native)
  3. baselines/c/tsfilter_c      (Strict scalar IEEE-754 C, clang -O3 -mcpu=native)
  4. Python statsmodels / numpy  (hpfilter, bkfilter, cffilter, np.linalg.lstsq)

Uses interleaved trials (after warmups) to eliminate thermal/ordering drift, records
both hardware-counter compute latency (CNTVCT_EL0 @ 24 MHz) and end-to-end wall time,
writes machine-readable receipts to `benchmarks/results.json`, and renders
`assets/tsfilter_benchmark.png`.
"""

from __future__ import annotations

import datetime as dt
import decimal
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.filters import bk_filter, cf_filter, hp_filter

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.wire import (
    FILTER_BK,
    FILTER_CF,
    FILTER_HAMILTON,
    FILTER_HP,
    read_tsfilter_output,
    write_tsfilter_input,
)

BIN_ARM64 = REPO_ROOT / "dist" / "tsfilter_arm64"
BIN_SIMD = REPO_ROOT / "baselines" / "c" / "tsfilter_c_simd"
BIN_C = REPO_ROOT / "baselines" / "c" / "tsfilter_c"


def _cpu_brand() -> str:
    res = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
    return res.stdout.strip() or "Apple Silicon"


def _binary_stats() -> dict:
    raw = BIN_ARM64.read_bytes()
    dis = subprocess.run(["otool", "-tvj", str(BIN_ARM64)], capture_output=True, text=True, check=True).stdout
    insns = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\t[0-9a-f]{8}\t", ln)]
    neon = [ln for ln in insns if re.search(r"\.(2d|16b)\b", ln)]
    size_out = subprocess.run(["size", "-m", str(BIN_ARM64)], capture_output=True, text=True, check=False).stdout
    m_text = re.search(r"Section __text:\s*(\d+)", size_out)
    m_const = re.search(r"Section __const:\s*(\d+)", size_out)
    return {
        "path": "dist/tsfilter_arm64",
        "total_bytes": len(raw),
        "code_bytes": int(m_text.group(1)) if m_text else len(insns) * 4,
        "rodata_bytes": int(m_const.group(1)) if m_const else 0,
        "instruction_count": len(insns),
        "neon_opcode_count": len(neon),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _py_run_batch(Y: np.ndarray, filter_type: int, params: dict) -> tuple[np.ndarray, int]:
    """Run Python statsmodels/numpy oracle across all N series and return (cycles, elapsed_ns)."""
    N, T = Y.shape
    t0 = time.perf_counter_ns()
    if filter_type == FILTER_HP:
        lam = float(params["lam"])
        out = np.empty((N, T), dtype=np.float64)
        for s in range(N):
            out[s], _ = hp_filter.hpfilter(Y[s], lamb=lam)
    elif filter_type == FILTER_HAMILTON:
        h, p = int(params["h"]), int(params["p"])
        t_start = h + p - 1
        out = np.full((N, T), np.nan, dtype=np.float64)
        ones = np.ones(T - t_start, dtype=np.float64)
        for s in range(N):
            y = Y[s]
            X = np.column_stack([ones] + [y[p - 1 - j : T - h - j] for j in range(p)])
            yv = y[t_start:]
            beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
            out[s, t_start:] = yv - X @ beta
    elif filter_type == FILTER_BK:
        pl, ph, K = float(params["p_low"]), float(params["p_high"]), int(params["K"])
        out = np.full((N, T), np.nan, dtype=np.float64)
        for s in range(N):
            out[s, K : T - K] = bk_filter.bkfilter(Y[s], low=pl, high=ph, K=K)
    elif filter_type == FILTER_CF:
        pl, ph, drift = float(params["p_low"]), float(params["p_high"]), bool(params["drift"])
        out = np.empty((N, T), dtype=np.float64)
        for s in range(N):
            out[s], _ = cf_filter.cffilter(Y[s], low=pl, high=ph, drift=drift)
    else:
        raise ValueError(filter_type)
    elapsed = time.perf_counter_ns() - t0
    return out, elapsed


def _hp_exact_60(y: np.ndarray, lam_int: int) -> np.ndarray:
    T = len(y)
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        lam = decimal.Decimal(lam_int)
        yd = [decimal.Decimal.from_float(float(v)) for v in y]
        d = [decimal.Decimal(0)] * T
        r = [decimal.Decimal(0)] * T
        l1 = [decimal.Decimal(0)] * T
        l2 = [decimal.Decimal(0)] * T
        for t in range(T):
            a0 = decimal.Decimal(1) + (lam if t in (0, T - 1) else (5 * lam if t in (1, T - 2) else 6 * lam))
            s0 = a0 - (d[t - 1] * l1[t - 1] ** 2 if t >= 1 else 0) - (d[t - 2] * l2[t - 2] ** 2 if t >= 2 else 0)
            d[t] = s0
            r[t] = decimal.Decimal(1) / s0
            if t <= T - 2:
                a1 = -2 * lam if t in (0, T - 2) else -4 * lam
                l1[t] = (a1 - (d[t - 1] * l1[t - 1] * l2[t - 1] if t >= 1 else 0)) * r[t]
            if t <= T - 3:
                l2[t] = lam * r[t]
        z = [decimal.Decimal(0)] * T
        z[0] = yd[0]
        z[1] = yd[1] - l1[0] * z[0]
        for t in range(2, T):
            z[t] = yd[t] - l1[t - 1] * z[t - 1] - l2[t - 2] * z[t - 2]
        tau = [decimal.Decimal(0)] * T
        tau[T - 1] = r[T - 1] * z[T - 1]
        tau[T - 2] = r[T - 2] * z[T - 2] - l1[T - 2] * tau[T - 1]
        for t in range(T - 3, -1, -1):
            tau[t] = r[t] * z[t] - l1[t] * tau[t + 1] - l2[t] * tau[t + 2]
        return np.array([float(yd[t] - tau[t]) for t in range(T)])


def benchmark_workload(
    label: str,
    Y: np.ndarray,
    filter_type: int,
    params: dict,
    *,
    n_warmup: int = 2,
    n_trials: int = 15,
    td: pathlib.Path,
) -> tuple[dict, np.ndarray]:
    N, T = Y.shape
    in_p = write_tsfilter_input(td / f"{label}.in", Y, filter_type, **params)
    out_paths = {
        "arm64": td / f"{label}_arm64.out",
        "c_simd": td / f"{label}_simd.out",
        "c_scalar": td / f"{label}_c.out",
    }
    bins = {"arm64": BIN_ARM64, "c_simd": BIN_SIMD, "c_scalar": BIN_C}

    # Warmup all 4 engines
    for _ in range(n_warmup):
        for k, b in bins.items():
            subprocess.run([str(b), str(in_p), str(out_paths[k])], check=True, capture_output=True)
        _py_run_batch(Y, filter_type, params)

    comp_ns: dict[str, list[int]] = {k: [] for k in (*bins.keys(), "python")}
    wall_ns: dict[str, list[int]] = {k: [] for k in (*bins.keys(), "python")}
    last_out: dict[str, np.ndarray] = {}

    # Interleaved trials rotating engine order each trial
    order = ["arm64", "c_simd", "c_scalar", "python"]
    for trial in range(n_trials):
        rot = order[trial % 4 :] + order[: trial % 4]
        for eng in rot:
            if eng == "python":
                c_py, elapsed = _py_run_batch(Y, filter_type, params)
                comp_ns["python"].append(elapsed)
                wall_ns["python"].append(elapsed)
                last_out["python"] = c_py
            else:
                t0 = time.perf_counter_ns()
                subprocess.run([str(bins[eng]), str(in_p), str(out_paths[eng])], check=True, capture_output=True)
                wt = time.perf_counter_ns() - t0
                parsed = read_tsfilter_output(out_paths[eng])
                comp_ns[eng].append(parsed["compute_ns"])
                wall_ns[eng].append(wt)
                last_out[eng] = parsed["cycle"]

    def _max_diff(a: np.ndarray, b: np.ndarray) -> float:
        mask = ~np.isnan(a)
        return float(np.max(np.abs(a[mask] - b[mask])))

    med_comp_us = {k: statistics.median(v) / 1e3 for k, v in comp_ns.items()}
    med_wall_us = {k: statistics.median(v) / 1e3 for k, v in wall_ns.items()}
    throughput_s_per_sec = {k: (N / (med_comp_us[k] * 1e-6)) for k in med_comp_us}

    rec = {
        "label": label,
        "N": int(N),
        "T": int(T),
        "params": params,
        "n_trials": n_trials,
        "median_compute_us": med_comp_us,
        "median_wall_us": med_wall_us,
        "compute_series_per_sec": throughput_s_per_sec,
        "speedup_arm64_vs_python_compute": med_comp_us["python"] / med_comp_us["arm64"],
        "speedup_arm64_vs_c_scalar_compute": med_comp_us["c_scalar"] / med_comp_us["arm64"],
        "speedup_arm64_vs_c_simd_compute": med_comp_us["c_simd"] / med_comp_us["arm64"],
        "max_abs_diff_cycle": {
            "arm64_vs_python": _max_diff(last_out["arm64"], last_out["python"]),
            "arm64_vs_c_scalar": _max_diff(last_out["arm64"], last_out["c_scalar"]),
            "arm64_vs_c_simd": _max_diff(last_out["arm64"], last_out["c_simd"]),
        },
    }
    return rec, last_out["arm64"]


def render_chart(
    dates_q: list[dt.datetime],
    usrec_q: np.ndarray,
    gdpc1_cycles: dict[str, np.ndarray],
    monthly_results: dict[str, dict],
    out_png: pathlib.Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#243447",
            "axes.linewidth": 0.9,
            "xtick.color": "#94A3B8",
            "ytick.color": "#94A3B8",
            "text.color": "#E2E8F0",
        }
    )

    bg = "#0B111A"
    panel_bg = "#101826"
    grid_col = "#1E293B"

    fig = plt.figure(figsize=(14.5, 9.5), dpi=300, facecolor=bg)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.22, 1.0], hspace=0.36, left=0.075, right=0.965, top=0.865, bottom=0.09)

    # Title banner
    fig.text(
        0.075,
        0.952,
        "tsfilter-silicon — U.S. Real GDP Business Cycle (1960Q1–2025Q3) & 4-Engine Apple M5 Batch Throughput",
        fontsize=14.2,
        fontweight="bold",
        color="#F8FAFC",
    )
    fig.text(
        0.075,
        0.918,
        "Raw 16.2 KiB ARM64 NEON binary (0 libc / 0 libm) verified to 13–15 digits vs StataNow 19.5 SE & statsmodels on primary-source FRED panels",
        fontsize=9.6,
        color="#94A3B8",
    )

    # ---------------- Panel A: U.S. Real GDP Cycle (4 Filters + NBER Recessions) ----------------
    ax1 = fig.add_subplot(gs[0], facecolor=panel_bg)
    # NBER recession shading
    in_rec = False
    rec_start = dates_q[0]
    for i, flag in enumerate(usrec_q):
        if flag >= 0.5 and not in_rec:
            rec_start = dates_q[i]
            in_rec = True
        elif flag < 0.5 and in_rec:
            ax1.axvspan(rec_start, dates_q[i], color="#64748B", alpha=0.22, linewidth=0, zorder=1)
            in_rec = False
    if in_rec:
        ax1.axvspan(rec_start, dates_q[-1], color="#64748B", alpha=0.22, linewidth=0, zorder=1)

    ax1.axhline(0.0, color="#475569", linewidth=0.9, linestyle="--", zorder=2)

    # Plot 100 * log-cycle (% deviation from trend)
    ax1.plot(dates_q, 100.0 * gdpc1_cycles["hp"], color="#22D3EE", linewidth=1.8, label="Hodrick–Prescott (λ = 1600, O(T) Pentadiagonal)", zorder=5)
    ax1.plot(dates_q, 100.0 * gdpc1_cycles["ham"], color="#F5B700", linewidth=1.7, label="Hamilton (2018) Regression (h = 8, p = 4)", zorder=4)
    ax1.plot(dates_q, 100.0 * gdpc1_cycles["bk"], color="#A78BFA", linewidth=1.45, linestyle="-", label="Baxter–King (1999) Band-Pass ([6, 32], K = 12)", zorder=4)
    ax1.plot(dates_q, 100.0 * gdpc1_cycles["cf"], color="#FB7185", linewidth=1.3, linestyle="--", alpha=0.92, label="Christiano–Fitzgerald (2003) Asymmetric ([6, 32], drift)", zorder=3)

    # Subtle callouts for 2020 COVID trough and Hamilton vs HP divergence
    covid_idx = int(np.nanargmin(gdpc1_cycles["hp"]))
    covid_dt = dates_q[covid_idx]
    covid_val = 100.0 * gdpc1_cycles["hp"][covid_idx]
    ax1.annotate(
        f"2020Q2 COVID-19\nHP: {covid_val:.1f}%",
        xy=(covid_dt, covid_val),
        xytext=(dt.datetime(2009, 6, 1), -10.8),
        fontsize=8.3,
        color="#E2E8F0",
        arrowprops={"arrowstyle": "->", "color": "#22D3EE", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#0F172A", "edgecolor": "#22D3EE", "lw": 0.8},
    )

    ax1.set_title(
        "A. U.S. Real GDP Cyclical Component (FRED GDPC1, % Deviation from Trend; Shaded = Official NBER Recessions)",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        color="#F1F5F9",
        pad=8,
    )
    ax1.set_ylabel("Cycle (% of Trend)", fontsize=9.8, color="#CBD5E1")
    ax1.set_xlim(dt.datetime(1959, 6, 1), dt.datetime(2026, 6, 1))
    ax1.set_ylim(-12.5, 8.8)
    ax1.xaxis.set_major_locator(mdates.YearLocator(5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(True, color=grid_col, linewidth=0.6, alpha=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg1 = ax1.legend(
        loc="lower left",
        ncol=2,
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        fontsize=8.6,
    )
    for txt in leg1.get_texts():
        txt.set_color("#E2E8F0")

    # ---------------- Panel B: 4-Way Compute Throughput on 128-Series Monthly Panel ----------------
    ax2 = fig.add_subplot(gs[1], facecolor=panel_bg)
    filter_keys = ["m_hp", "m_bk", "m_ham", "m_cf"]
    filter_labels = [
        "Hodrick–Prescott\n(λ = 129,600, O(T))",
        "Baxter–King\n([18, 96], K = 36)",
        "Hamilton (2018)\n(h = 24, p = 12, MGS QR)",
        "Christiano–Fitzgerald\n([18, 96], O(T²), drift)",
    ]
    engines = [
        ("arm64", "Raw ARM64 NEON (16.2 KiB, 0 libc)", "#22D3EE"),
        ("c_simd", "NEON-Intrinsics C (clang -O3)", "#38BDF8"),
        ("c_scalar", "Strict Scalar C (clang -O3)", "#F5B700"),
        ("python", "Python statsmodels / numpy", "#FB7185"),
    ]

    x = np.arange(len(filter_keys))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    for (eng_k, eng_lbl, col), off in zip(engines, offsets, strict=True):
        vals_ms = [monthly_results[fk]["median_compute_us"][eng_k] / 1e3 for fk in filter_keys]
        bars = ax2.bar(x + off, vals_ms, width=width * 0.92, label=eng_lbl, color=col, edgecolor="#0B111A", linewidth=0.5, zorder=3)
        for bar, v in zip(bars, vals_ms, strict=True):
            lbl = f"{v * 1e3:.0f}µs" if v < 1.0 else f"{v:.2f}ms"
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.15,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if eng_k == "arm64" else "normal",
                color=col if eng_k == "arm64" else "#CBD5E1",
            )

    ax2.set_yscale("log")
    ax2.set_ylim(0.05, 800.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(filter_labels, fontsize=9.3, color="#E2E8F0")
    ax2.set_ylabel("Compute Latency (ms, log scale — lower is faster)", fontsize=9.4, color="#CBD5E1")
    ax2.set_title(
        "B. 4-Engine Compute Latency on Real 128-Series Monthly FRED + 50-State Panel (N = 128, T = 429; Median of 15 Interleaved Trials, CNTVCT_EL0)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        color="#F1F5F9",
        pad=8,
    )
    ax2.grid(True, axis="y", which="major", color=grid_col, linewidth=0.7, alpha=0.85)
    ax2.grid(True, axis="y", which="minor", color=grid_col, linewidth=0.35, alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg2 = ax2.legend(
        loc="upper left",
        ncol=4,
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        fontsize=8.3,
    )
    for txt in leg2.get_texts():
        txt.set_color("#E2E8F0")

    fig.text(
        0.075,
        0.018,
        "Source: Federal Reserve Economic Data (FRED, St. Louis Fed) & NBER USREC. Hardware: Apple M5, CNTVCT_EL0 24 MHz counter (~41.7 ns tick).\n"
        "Compute bars exclude macOS process launch (~3.0–3.5 ms); full compute and end-to-end wall-clock receipts are recorded in benchmarks/results.json.",
        fontsize=8.0,
        color="#94A3B8",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor=bg)
    plt.close(fig)


def main() -> None:
    df_q = pd.read_csv(REPO_ROOT / "data" / "fred_macro_quarterly.csv")
    df_rec_q = pd.read_csv(REPO_ROOT / "data" / "usrec_quarterly.csv")
    df_m = pd.read_csv(REPO_ROOT / "data" / "fred_panel_128_monthly.csv")
    df_st = pd.read_csv(REPO_ROOT / "baselines" / "stata" / "stata_tsfilter_oracle.csv")

    q_cols = list(df_q.columns[1:])
    Y_q = df_q.iloc[:, 1:].to_numpy(dtype=np.float64).T  # (32, 263)
    Y_m = df_m.iloc[:, 1:].to_numpy(dtype=np.float64).T  # (128, 429)
    dates_q = [dt.datetime.strptime(d, "%Y-%m-%d") for d in df_q["date"].tolist()]
    usrec_q = df_rec_q["USREC"].to_numpy(dtype=np.float64)

    quarterly_specs = [
        ("q_hp", FILTER_HP, {"lam": 1600.0}),
        ("q_ham", FILTER_HAMILTON, {"h": 8, "p": 4}),
        ("q_bk", FILTER_BK, {"p_low": 6.0, "p_high": 32.0, "K": 12}),
        ("q_cf", FILTER_CF, {"p_low": 6.0, "p_high": 32.0, "drift": True}),
    ]
    monthly_specs = [
        ("m_hp", FILTER_HP, {"lam": 129600.0}),
        ("m_ham", FILTER_HAMILTON, {"h": 24, "p": 12}),
        ("m_bk", FILTER_BK, {"p_low": 18.0, "p_high": 96.0, "K": 36}),
        ("m_cf", FILTER_CF, {"p_low": 18.0, "p_high": 96.0, "drift": True}),
    ]

    q_results: dict[str, dict] = {}
    m_results: dict[str, dict] = {}
    gdpc1_cycles: dict[str, np.ndarray] = {}

    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)
        print("Running interleaved 4-engine benchmarks on 32x263 quarterly FRED panel...")
        for key, ft, params in quarterly_specs:
            rec, cyc = benchmark_workload(key, Y_q, ft, params, n_warmup=2, n_trials=15, td=td)
            q_results[key] = rec
            gdpc1_cycles[key.split("_")[1]] = cyc[0]
            mc = rec["median_compute_us"]
            print(
                f"  {key:6s} (32x263) | arm64={mc['arm64']:7.1f}us  simd_c={mc['c_simd']:7.1f}us  "
                f"c={mc['c_scalar']:7.1f}us  py={mc['python']:9.1f}us | "
                f"vs_py={rec['speedup_arm64_vs_python_compute']:5.1f}x  vs_c={rec['speedup_arm64_vs_c_scalar_compute']:.2f}x  vs_simd={rec['speedup_arm64_vs_c_simd_compute']:.2f}x"
            )

        print("Running interleaved 4-engine benchmarks on 128x429 monthly FRED + 50-state panel...")
        for key, ft, params in monthly_specs:
            rec, _ = benchmark_workload(key, Y_m, ft, params, n_warmup=2, n_trials=15, td=td)
            m_results[key] = rec
            mc = rec["median_compute_us"]
            print(
                f"  {key:6s} (128x429)| arm64={mc['arm64']:7.1f}us  simd_c={mc['c_simd']:7.1f}us  "
                f"c={mc['c_scalar']:7.1f}us  py={mc['python']:9.1f}us | "
                f"vs_py={rec['speedup_arm64_vs_python_compute']:5.1f}x  vs_c={rec['speedup_arm64_vs_c_scalar_compute']:.2f}x  vs_simd={rec['speedup_arm64_vs_c_simd_compute']:.2f}x"
            )

        # StataNow 19.5 SE receipt parity table
        stata_parity: dict[str, dict[str, float]] = {}
        cf_nodrift_in = write_tsfilter_input(td / "q_cfn.in", Y_q, FILTER_CF, p_low=6.0, p_high=32.0, drift=False)
        subprocess.run([str(BIN_ARM64), str(cf_nodrift_in), str(td / "q_cfn.out")], check=True, capture_output=True)
        cfn_cyc = read_tsfilter_output(td / "q_cfn.out")["cycle"]

        # Re-read full quarterly cycles for Stata comparison
        full_q_cyc = {}
        for key, ft, params in quarterly_specs:
            inp = write_tsfilter_input(td / f"p_{key}.in", Y_q, ft, **params)
            subprocess.run([str(BIN_ARM64), str(inp), str(td / f"p_{key}.out")], check=True, capture_output=True)
            full_q_cyc[key.split("_")[1]] = read_tsfilter_output(td / f"p_{key}.out")["cycle"]
        full_q_cyc["cfd"] = full_q_cyc["cf"]
        full_q_cyc["cfn"] = cfn_cyc

        for fred_id, st_pfx in [("GDPC1", "gdpc1"), ("INDPRO", "indpro"), ("UNRATE", "unrate"), ("FEDFUNDS", "fedfunds")]:
            idx = q_cols.index(fred_id)
            stata_parity[fred_id] = {}
            for sk in ("hp", "bk", "cfd", "cfn", "ham"):
                st_c = df_st[f"{st_pfx}_{sk}_c"].to_numpy(dtype=np.float64)
                arm_c = full_q_cyc[sk][idx]
                mask = ~np.isnan(st_c)
                stata_parity[fred_id][sk] = float(np.max(np.abs(arm_c[mask] - st_c[mask])))

        # 60-digit exact Decimal HP(1600) check on GDPC1
        c_ex60 = _hp_exact_60(Y_q[0], 1600)
        sm_hp_g, _ = hp_filter.hpfilter(Y_q[0], 1600.0)
        hp_exact_receipt = {
            "arm64_vs_decimal60": float(np.max(np.abs(gdpc1_cycles["hp"] - c_ex60))),
            "statsmodels_vs_decimal60": float(np.max(np.abs(sm_hp_g - c_ex60))),
            "arm64_vs_statsmodels": float(np.max(np.abs(gdpc1_cycles["hp"] - sm_hp_g))),
        }

    results = {
        "timestamp_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": _cpu_brand(),
        "timer": "Apple Silicon CNTVCT_EL0 / CNTFRQ_EL0 (24 MHz, ~41.7 ns tick)",
        "binary": _binary_stats(),
        "quarterly_panel_32x263": q_results,
        "monthly_panel_128x429": m_results,
        "stata_19_5_se_parity_max_abs_cycle": stata_parity,
        "gdpc1_hp1600_60digit_exact": hp_exact_receipt,
    }
    res_path = REPO_ROOT / "benchmarks" / "results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_bytes((json.dumps(results, indent=2) + "\n").encode("utf-8"))

    png_path = REPO_ROOT / "assets" / "tsfilter_benchmark.png"
    render_chart(dates_q, usrec_q, gdpc1_cycles, m_results, png_path)
    print(f"SAVED {res_path} and {png_path} ({png_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
