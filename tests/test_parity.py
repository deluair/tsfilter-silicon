"""Mathematical parity, StataNow 19.5 SE receipt, statsmodels, C/SIMD C, and safety tests."""

from __future__ import annotations

import decimal
import math
import pathlib
import struct
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.filters import bk_filter, cf_filter, hp_filter

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.wire import (
    FILTER_BK,
    FILTER_CF,
    FILTER_HAMILTON,
    FILTER_HP,
    TSFILT_MAGIC,
    read_tsfilter_output,
    write_tsfilter_input,
)

BIN_ARM64 = REPO_ROOT / "dist" / "tsfilter_arm64"
BIN_C = REPO_ROOT / "baselines" / "c" / "tsfilter_c"
BIN_SIMD = REPO_ROOT / "baselines" / "c" / "tsfilter_c_simd"
ALL_BINS = [BIN_ARM64, BIN_C, BIN_SIMD]


def _run_bin(binary: pathlib.Path, in_path: pathlib.Path, out_path: pathlib.Path) -> tuple[subprocess.CompletedProcess, dict]:
    proc = subprocess.run([str(binary), str(in_path), str(out_path)], check=True, capture_output=True, text=True)
    return proc, read_tsfilter_output(out_path)


def _hamilton_numpy(Y: np.ndarray, h: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    N, T = Y.shape
    t0 = h + p - 1
    cycles = np.full((N, T), np.nan, dtype=np.float64)
    trends = np.full((N, T), np.nan, dtype=np.float64)
    for s in range(N):
        y = Y[s]
        X = np.column_stack([np.ones(T - t0, dtype=np.float64)] + [y[p - 1 - j : T - h - j] for j in range(p)])
        yv = y[t0:]
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        fit = X @ beta
        trends[s, t0:] = fit
        cycles[s, t0:] = yv - fit
    return cycles, trends


def _hp_decimal_exact(y: np.ndarray, lam_int: int) -> tuple[np.ndarray, np.ndarray]:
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
            a0 = decimal.Decimal(1) + (
                lam if t in (0, T - 1) else (5 * lam if t in (1, T - 2) else 6 * lam)
            )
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
        return (
            np.array([float(yd[t] - tau[t]) for t in range(T)]),
            np.array([float(tau[t]) for t in range(T)]),
        )


@pytest.fixture(scope="module")
def quarterly_panel() -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(REPO_ROOT / "data" / "fred_macro_quarterly.csv")
    cols = list(df.columns[1:])
    Y = df.iloc[:, 1:].to_numpy(dtype=np.float64).T
    return cols, Y


@pytest.fixture(scope="module")
def monthly_panel() -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(REPO_ROOT / "data" / "fred_panel_128_monthly.csv")
    cols = list(df.columns[1:])
    Y = df.iloc[:, 1:].to_numpy(dtype=np.float64).T
    return cols, Y


def test_quarterly_32_series_all_filters_parity(
    quarterly_panel: tuple[list[str], np.ndarray], tmp_path: pathlib.Path
) -> None:
    _cols, Y = quarterly_panel
    N, T = Y.shape
    assert N == 32 and T >= 250

    # 1. Hodrick-Prescott (lambda = 1600, 6.25, and 0.0 identity)
    inp_hp = write_tsfilter_input(tmp_path / "hp1600.in", Y, FILTER_HP, lam=1600.0)
    _, out_arm = _run_bin(BIN_ARM64, inp_hp, tmp_path / "hp1600_arm.out")
    _, out_c = _run_bin(BIN_C, inp_hp, tmp_path / "hp1600_c.out")
    _, out_simd = _run_bin(BIN_SIMD, inp_hp, tmp_path / "hp1600_simd.out")

    assert out_arm["valid_obs"] == T
    assert np.max(np.abs(out_arm["cycle"] + out_arm["trend"] - Y)) < 1e-12
    assert np.max(np.abs(out_arm["cycle"] - out_c["cycle"])) < 5e-12
    assert np.max(np.abs(out_arm["cycle"] - out_simd["cycle"])) < 5e-12
    for s in range(N):
        sm_c, sm_t = hp_filter.hpfilter(Y[s], lamb=1600.0)
        scale = max(1.0, float(np.max(np.abs(Y[s]))))
        assert np.max(np.abs(out_arm["cycle"][s] - sm_c)) / scale < 1e-12
        assert np.max(np.abs(out_arm["trend"][s] - sm_t)) / scale < 1e-12

    # 60-digit exact Decimal oracle on GDPC1: linear pre-detrending delivers < 1e-13 absolute!
    c_ex, t_ex = _hp_decimal_exact(Y[0], 1600)
    assert np.max(np.abs(out_arm["cycle"][0] - c_ex)) < 1e-13
    assert np.max(np.abs(out_arm["trend"][0] - t_ex)) < 5e-13

    # Annual Ravn-Uhlig lambda = 6.25
    inp_hp6 = write_tsfilter_input(tmp_path / "hp625.in", Y, FILTER_HP, lam=6.25)
    _, out_hp6 = _run_bin(BIN_ARM64, inp_hp6, tmp_path / "hp625.out")
    for s in range(N):
        sm_c, _ = hp_filter.hpfilter(Y[s], lamb=6.25)
        assert np.max(np.abs(out_hp6["cycle"][s] - sm_c)) < 1e-12

    # Edge case lambda = 0.0 -> tau == y, c == 0
    inp_hp0 = write_tsfilter_input(tmp_path / "hp0.in", Y[:4], FILTER_HP, lam=0.0)
    _, out_hp0 = _run_bin(BIN_ARM64, inp_hp0, tmp_path / "hp0.out")
    assert np.max(np.abs(out_hp0["cycle"])) < 1e-13
    assert np.max(np.abs(out_hp0["trend"] - Y[:4])) < 1e-13

    # 2. Hamilton (2018) (h=8, p=4)
    inp_ham = write_tsfilter_input(tmp_path / "ham.in", Y, FILTER_HAMILTON, h=8, p=4)
    _, ham_arm = _run_bin(BIN_ARM64, inp_ham, tmp_path / "ham_arm.out")
    _, ham_c = _run_bin(BIN_C, inp_ham, tmp_path / "ham_c.out")
    _, ham_simd = _run_bin(BIN_SIMD, inp_ham, tmp_path / "ham_simd.out")
    ref_c, ref_t = _hamilton_numpy(Y, h=8, p=4)
    t0 = 8 + 4 - 1
    assert ham_arm["valid_obs"] == T - t0
    assert np.all(np.isnan(ham_arm["cycle"][:, :t0]))
    assert np.all(np.isnan(ham_arm["trend"][:, :t0]))
    assert np.max(np.abs(ham_arm["cycle"][:, t0:] - ref_c[:, t0:])) < 1e-12
    assert np.max(np.abs(ham_arm["trend"][:, t0:] - ref_t[:, t0:])) < 1e-12
    assert np.max(np.abs(ham_arm["cycle"][:, t0:] - ham_c["cycle"][:, t0:])) < 1e-12
    assert np.max(np.abs(ham_arm["cycle"][:, t0:] - ham_simd["cycle"][:, t0:])) < 1e-13

    # 3. Baxter-King (1999) ([6, 32], K=12)
    inp_bk = write_tsfilter_input(tmp_path / "bk.in", Y, FILTER_BK, p_low=6.0, p_high=32.0, K=12)
    _, bk_arm = _run_bin(BIN_ARM64, inp_bk, tmp_path / "bk_arm.out")
    _, bk_c = _run_bin(BIN_C, inp_bk, tmp_path / "bk_c.out")
    _, bk_simd = _run_bin(BIN_SIMD, inp_bk, tmp_path / "bk_simd.out")
    assert bk_arm["valid_obs"] == T - 24
    assert np.all(np.isnan(bk_arm["cycle"][:, :12])) and np.all(np.isnan(bk_arm["cycle"][:, -12:]))
    for s in range(N):
        sm_bk = bk_filter.bkfilter(Y[s], low=6, high=32, K=12)
        assert np.max(np.abs(bk_arm["cycle"][s, 12:-12] - sm_bk)) < 1e-13
    assert np.max(np.abs(bk_arm["cycle"][:, 12:-12] - bk_c["cycle"][:, 12:-12])) < 1e-13
    assert np.max(np.abs(bk_arm["cycle"][:, 12:-12] - bk_simd["cycle"][:, 12:-12])) < 1e-13

    # 4. Christiano-Fitzgerald (2003) ([6, 32], drift=True and False)
    for drift in (True, False):
        inp_cf = write_tsfilter_input(tmp_path / f"cf_{int(drift)}.in", Y, FILTER_CF, p_low=6.0, p_high=32.0, drift=drift)
        _, cf_arm = _run_bin(BIN_ARM64, inp_cf, tmp_path / f"cf_{int(drift)}_arm.out")
        _, cf_c = _run_bin(BIN_C, inp_cf, tmp_path / f"cf_{int(drift)}_c.out")
        _, cf_simd = _run_bin(BIN_SIMD, inp_cf, tmp_path / f"cf_{int(drift)}_simd.out")
        assert cf_arm["valid_obs"] == T
        for s in range(N):
            sm_c, sm_t = cf_filter.cffilter(Y[s], low=6, high=32, drift=drift)
            assert np.max(np.abs(cf_arm["cycle"][s] - sm_c)) < 1e-13
            # tsfilter_arm64 follows Stata tsfilter cf additive decomposition: trend = y - cycle
            assert np.max(np.abs(cf_arm["trend"][s] - (Y[s] - sm_c))) < 1e-13
            if drift:
                mu = (Y[s, -1] - Y[s, 0]) / (T - 1)
                expected_sm_t = cf_arm["trend"][s] - mu * np.arange(T, dtype=np.float64)
                assert np.max(np.abs(expected_sm_t - sm_t)) < 1e-13
            else:
                assert np.max(np.abs(cf_arm["trend"][s] - sm_t)) < 1e-13
        assert np.max(np.abs(cf_arm["cycle"] - cf_c["cycle"])) < 1e-13
        assert np.max(np.abs(cf_arm["cycle"] - cf_simd["cycle"])) < 1e-13


def test_statanow_19_5_se_saved_receipt_parity(
    quarterly_panel: tuple[list[str], np.ndarray], tmp_path: pathlib.Path
) -> None:
    cols, Y = quarterly_panel
    df_st = pd.read_csv(REPO_ROOT / "baselines" / "stata" / "stata_tsfilter_oracle.csv")
    targets = [("GDPC1", "gdpc1"), ("INDPRO", "indpro"), ("UNRATE", "unrate"), ("FEDFUNDS", "fedfunds")]

    runs: dict[str, dict] = {}
    for key, ft, kw in [
        ("hp", FILTER_HP, {"lam": 1600.0}),
        ("bk", FILTER_BK, {"p_low": 6.0, "p_high": 32.0, "K": 12}),
        ("cfd", FILTER_CF, {"p_low": 6.0, "p_high": 32.0, "drift": True}),
        ("cfn", FILTER_CF, {"p_low": 6.0, "p_high": 32.0, "drift": False}),
        ("ham", FILTER_HAMILTON, {"h": 8, "p": 4}),
    ]:
        inp = write_tsfilter_input(tmp_path / f"st_{key}.in", Y, ft, **kw)
        _, runs[key] = _run_bin(BIN_ARM64, inp, tmp_path / f"st_{key}.out")

    for fred_id, st_pfx in targets:
        idx = cols.index(fred_id)
        for key in ("hp", "bk", "cfd", "cfn", "ham"):
            st_c = df_st[f"{st_pfx}_{key}_c"].to_numpy(dtype=np.float64)
            st_t = df_st[f"{st_pfx}_{key}_t"].to_numpy(dtype=np.float64)
            arm_c = runs[key]["cycle"][idx]
            arm_t = runs[key]["trend"][idx]
            assert np.array_equal(np.isnan(st_c), np.isnan(arm_c))
            mask = ~np.isnan(st_c)
            scale = max(1.0, float(np.max(np.abs(Y[idx]))))
            assert np.max(np.abs(arm_c[mask] - st_c[mask])) / scale < 1e-12
            assert np.max(np.abs(arm_t[mask] - st_t[mask])) / scale < 1e-12
            if fred_id == "GDPC1":
                assert np.max(np.abs(arm_c[mask] - st_c[mask])) < 1e-12


def test_monthly_128_series_batch_parity(
    monthly_panel: tuple[list[str], np.ndarray], tmp_path: pathlib.Path
) -> None:
    _, Y = monthly_panel
    N, T = Y.shape
    assert N == 128 and T >= 400

    # HP (lambda = 129600): verify against independent statsmodels oracle & both C baselines across all 128 series
    inp_hp = write_tsfilter_input(tmp_path / "m_hp.in", Y, FILTER_HP, lam=129600.0)
    _, out_arm = _run_bin(BIN_ARM64, inp_hp, tmp_path / "m_hp_arm.out")
    _, out_c = _run_bin(BIN_C, inp_hp, tmp_path / "m_hp_c.out")
    _, out_simd = _run_bin(BIN_SIMD, inp_hp, tmp_path / "m_hp_simd.out")
    assert np.all(np.isfinite(out_arm["cycle"])) and np.all(np.isfinite(out_arm["trend"]))
    assert np.max(np.abs(out_arm["cycle"] + out_arm["trend"] - Y)) < 1e-12
    # High lambda=129600 has cond(A) ~ 2.07e6; LDL^T reassociation (d*(l1*l1) vs d*l1*l1) agrees to < 2e-10
    assert np.max(np.abs(out_arm["cycle"] - out_c["cycle"])) < 2e-10
    assert np.max(np.abs(out_arm["cycle"] - out_simd["cycle"])) < 2e-10
    for s in range(N):
        sm_c, sm_t = hp_filter.hpfilter(Y[s], lamb=129600.0)
        assert np.max(np.abs(out_arm["cycle"][s] - sm_c)) < 2.5e-10
        assert np.max(np.abs(out_arm["trend"][s] - sm_t)) < 2.5e-10

    # Hamilton (h=24, p=12): all 128 series vs numpy oracle with exact NaN-mask identity
    inp_ham = write_tsfilter_input(tmp_path / "m_ham.in", Y, FILTER_HAMILTON, h=24, p=12)
    _, ham_arm = _run_bin(BIN_ARM64, inp_ham, tmp_path / "m_ham_arm.out")
    ref_c, ref_t = _hamilton_numpy(Y, h=24, p=12)
    t0 = 24 + 12 - 1
    assert np.array_equal(np.isnan(ham_arm["cycle"]), np.isnan(ref_c))
    assert np.array_equal(np.isnan(ham_arm["trend"]), np.isnan(ref_t))
    assert np.max(np.abs(ham_arm["cycle"][:, t0:] - ref_c[:, t0:])) < 1e-12
    assert np.max(np.abs(ham_arm["trend"][:, t0:] - ref_t[:, t0:])) < 1e-12

    # BK ([18, 96], K=36): independent statsmodels oracle across ALL 128 series
    inp_bk = write_tsfilter_input(tmp_path / "m_bk.in", Y, FILTER_BK, p_low=18.0, p_high=96.0, K=36)
    _, bk_arm = _run_bin(BIN_ARM64, inp_bk, tmp_path / "m_bk_arm.out")
    assert np.all(np.isnan(bk_arm["cycle"][:, :36])) and np.all(np.isnan(bk_arm["cycle"][:, -36:]))
    assert np.all(np.isfinite(bk_arm["cycle"][:, 36:-36]))
    for s in range(N):
        sm_bk = bk_filter.bkfilter(Y[s], low=18, high=96, K=36)
        assert np.max(np.abs(bk_arm["cycle"][s, 36:-36] - sm_bk)) < 1e-13

    # CF ([18, 96], drift=True): independent statsmodels oracle across ALL 128 series
    inp_cf = write_tsfilter_input(tmp_path / "m_cf.in", Y, FILTER_CF, p_low=18.0, p_high=96.0, drift=True)
    _, cf_arm = _run_bin(BIN_ARM64, inp_cf, tmp_path / "m_cf_arm.out")
    assert np.all(np.isfinite(cf_arm["cycle"])) and np.all(np.isfinite(cf_arm["trend"]))
    for s in range(N):
        sm_c, _ = cf_filter.cffilter(Y[s], low=18, high=96, drift=True)
        assert np.max(np.abs(cf_arm["cycle"][s] - sm_c)) < 1e-13


@pytest.mark.parametrize("N", [1, 3, 7])
def test_odd_batch_sizes_and_minimal_boundaries(N: int, tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(123 + N)
    Y = np.cumsum(rng.normal(0.05, 1.0, size=(N, 40)), axis=1) + 10.0

    for name, ft, kw in [
        ("hp", FILTER_HP, {"lam": 1600.0}),
        ("ham", FILTER_HAMILTON, {"h": 4, "p": 3}),
        ("bk", FILTER_BK, {"p_low": 6.0, "p_high": 20.0, "K": 6}),
        ("cf", FILTER_CF, {"p_low": 6.0, "p_high": 20.0, "drift": True}),
    ]:
        inp = write_tsfilter_input(tmp_path / f"odd_{N}_{name}.in", Y, ft, **kw)
        _, a = _run_bin(BIN_ARM64, inp, tmp_path / f"odd_{N}_{name}_a.out")
        _, s = _run_bin(BIN_SIMD, inp, tmp_path / f"odd_{N}_{name}_s.out")
        assert np.array_equal(np.isnan(a["cycle"]), np.isnan(s["cycle"]))
        mask = ~np.isnan(a["cycle"])
        assert np.max(np.abs(a["cycle"][mask] - s["cycle"][mask])) < 1e-11

    # Minimal valid T for each filter
    Y_min_hp = rng.normal(0.0, 1.0, size=(N, 4))
    inp = write_tsfilter_input(tmp_path / f"min_hp_{N}.in", Y_min_hp, FILTER_HP, lam=100.0)
    _, out = _run_bin(BIN_ARM64, inp, tmp_path / f"min_hp_{N}.out")
    assert np.all(np.isfinite(out["cycle"]))

    Y_min_bk = rng.normal(0.0, 1.0, size=(N, 5))  # T = 2*K + 1 with K=2
    inp = write_tsfilter_input(tmp_path / f"min_bk_{N}.in", Y_min_bk, FILTER_BK, p_low=2.0, p_high=8.0, K=2)
    _, out = _run_bin(BIN_ARM64, inp, tmp_path / f"min_bk_{N}.out")
    assert out["valid_obs"] == 1 and np.all(np.isfinite(out["cycle"][:, 2]))

    Y_min_ham = rng.normal(0.0, 1.0, size=(N, 6))  # T = h + 2*p with h=2, p=2
    inp = write_tsfilter_input(tmp_path / f"min_ham_{N}.in", Y_min_ham, FILTER_HAMILTON, h=2, p=2)
    _, out = _run_bin(BIN_ARM64, inp, tmp_path / f"min_ham_{N}.out")
    assert out["valid_obs"] == 3 and np.all(np.isfinite(out["cycle"][:, 3:]))


def test_malformed_nan_bounds_singularity_and_printer_guards(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(7)
    Y_ok = np.cumsum(rng.normal(0.0, 1.0, size=(2, 30)), axis=1)

    for binary in ALL_BINS:
        # 1. Wrong argc -> exit 1
        r = subprocess.run([str(binary)], capture_output=True, check=False)
        assert r.returncode == 1

        # 2. Missing file / tiny file -> exit 2
        r = subprocess.run([str(binary), str(tmp_path / "nope.bin"), str(tmp_path / "o.bin")], capture_output=True, check=False)
        assert r.returncode == 2
        tiny = tmp_path / "tiny.bin"
        tiny.write_bytes(b"short")
        r = subprocess.run([str(binary), str(tiny), str(tmp_path / "o.bin")], capture_output=True, check=False)
        assert r.returncode == 2

        # 3. Bad magic -> exit 10
        bad_m = tmp_path / "bad_magic.bin"
        bad_m.write_bytes(struct.pack("<4Q2d2Q", 0xDEADBEEF, 0, 2, 30, 1600.0, 0.0, 0, 0) + Y_ok.tobytes())
        r = subprocess.run([str(binary), str(bad_m), str(tmp_path / "o.bin")], capture_output=True, check=False)
        assert r.returncode == 10

        # 4. Bad filter_type -> exit 11
        bad_f = tmp_path / "bad_ftype.bin"
        bad_f.write_bytes(struct.pack("<4Q2d2Q", TSFILT_MAGIC, 4, 2, 30, 1600.0, 0.0, 0, 0) + Y_ok.tobytes())
        r = subprocess.run([str(binary), str(bad_f), str(tmp_path / "o.bin")], capture_output=True, check=False)
        assert r.returncode == 11

        # 5. Out-of-bounds N/T -> exit 12
        for bad_n, bad_t in [(0, 30), (65537, 30), (2, 3), (2, 65537)]:
            p_oob = tmp_path / f"oob_{bad_n}_{bad_t}.bin"
            p_oob.write_bytes(struct.pack("<4Q2d2Q", TSFILT_MAGIC, 0, bad_n, bad_t, 1600.0, 0.0, 0, 0))
            r = subprocess.run([str(binary), str(p_oob), str(tmp_path / "o.bin")], capture_output=True, check=False)
            assert r.returncode == 12

        # 6. Truncated payload -> exit 13
        trunc = tmp_path / "trunc.bin"
        trunc.write_bytes(struct.pack("<4Q2d2Q", TSFILT_MAGIC, 0, 2, 30, 1600.0, 0.0, 0, 0) + Y_ok.tobytes()[:-8])
        r = subprocess.run([str(binary), str(trunc), str(tmp_path / "o.bin")], capture_output=True, check=False)
        assert r.returncode == 13

        # 7. NaN / Inf in input series -> exit 14
        for bad_val in (math.nan, math.inf, -math.inf):
            Y_bad = Y_ok.copy()
            Y_bad[1, 15] = bad_val
            p_bad = write_tsfilter_input(tmp_path / "bad_val.in", Y_bad, FILTER_HP, lam=1600.0)
            r = subprocess.run([str(binary), str(p_bad), str(tmp_path / "o.bin")], capture_output=True, check=False)
            assert r.returncode == 14

        # 8. Invalid filter parameters -> exit 15
        bad_params = [
            (FILTER_HP, 2, 30, -1.0, 0.0, 0, 0),
            (FILTER_HP, 2, 30, math.nan, 0.0, 0, 0),
            (FILTER_HP, 2, 30, math.inf, 0.0, 0, 0),
            (FILTER_HAMILTON, 2, 30, 0.0, 0.0, 0, 4),       # h == 0
            (FILTER_HAMILTON, 2, 30, 0.0, 0.0, 8, 0),       # p == 0
            (FILTER_HAMILTON, 2, 30, 0.0, 0.0, 8, 65),      # p > 64
            (FILTER_HAMILTON, 2, 30, 0.0, 0.0, 26, 4),      # T == h + p (not enough obs!)
            (FILTER_HAMILTON, 2, 30, 0.0, 0.0, 23, 4),      # T < h + 2*p
            (FILTER_BK, 2, 30, 1.5, 32.0, 12, 0),           # p_low < 2
            (FILTER_BK, 2, 30, 32.0, 32.0, 12, 0),          # p_high == p_low
            (FILTER_BK, 2, 30, 6.0, 32.0, 0, 0),            # K == 0
            (FILTER_BK, 2, 30, 6.0, 32.0, 15, 0),           # T == 2*K (< 2*K + 1)
            (FILTER_CF, 2, 30, 1.0, 32.0, 1, 0),            # p_low < 2
            (FILTER_CF, 2, 30, 10.0, 8.0, 1, 0),            # p_high < p_low
            (FILTER_CF, 2, 30, 6.0, 32.0, 2, 0),            # drift not in {0, 1}
        ]
        for idx, (ft, n, t, f0, f1, u0, u1) in enumerate(bad_params):
            bp = tmp_path / f"badp_{idx}.bin"
            bp.write_bytes(struct.pack("<4Q2d2Q", TSFILT_MAGIC, ft, n, t, f0, f1, u0, u1) + Y_ok.tobytes())
            r = subprocess.run([str(binary), str(bp), str(tmp_path / "o.bin")], capture_output=True, check=False)
            assert r.returncode == 15, f"binary={binary.name} bad_param[{idx}] returned {r.returncode}"

        # 9. Singular Hamilton regressors (constant series -> zero rank!) -> exit 16
        Y_const = np.full((2, 30), 7.5, dtype=np.float64)
        p_sing = write_tsfilter_input(tmp_path / "sing.in", Y_const, FILTER_HAMILTON, h=8, p=4)
        r = subprocess.run([str(binary), str(p_sing), str(tmp_path / "o.bin")], capture_output=True, check=False)
        assert r.returncode == 16

        # 10. HP lambda == 0.0 exact identity (zero detrending cancellation or overflow!)
        for tag, arr in [
            ("cancel", np.array([[1e16, 1.0, 1.0, 1e16]], dtype=np.float64)),
            ("extreme", np.array([[-1e308, 1.0, 1.0, 1e308]], dtype=np.float64)),
        ]:
            p_l0 = write_tsfilter_input(tmp_path / f"hp0_{tag}.in", arr, FILTER_HP, lam=0.0)
            proc_l0, out_l0 = _run_bin(binary, p_l0, tmp_path / f"hp0_{tag}_{binary.name}.out")
            assert "cntfrq_hz=" in proc_l0.stdout
            assert np.array_equal(out_l0["trend"], arr), f"{binary.name} HP lam=0 trend mismatch on {tag}"
            assert np.array_equal(out_l0["cycle"], np.zeros_like(arr)), f"{binary.name} HP lam=0 cycle non-zero on {tag}"

        # 11. Extreme-input & extreme-lambda overflow guards -> exit 16 consistently across all 3 binaries
        Y_ext = np.array([[-1e308, 1.0, 1.0, 1e308]], dtype=np.float64)
        p_hp_ext = write_tsfilter_input(tmp_path / "hp_ext.in", Y_ext, FILTER_HP, lam=1600.0)
        r = subprocess.run([str(binary), str(p_hp_ext), str(tmp_path / "o.bin")], capture_output=True, check=False)
        assert r.returncode == 16, f"{binary.name} failed to reject HP extreme-input overflow (rc={r.returncode})"

        p_hp_hugelam = write_tsfilter_input(tmp_path / "hp_hugelam.in", Y_ok, FILTER_HP, lam=1e308)
        r = subprocess.run([str(binary), str(p_hp_hugelam), str(tmp_path / "o.bin")], capture_output=True, check=False)
        assert r.returncode == 16, f"{binary.name} failed to reject HP lambda=1e308 pivot overflow (rc={r.returncode})"

        p_cf_ext = write_tsfilter_input(tmp_path / "cf_ext.in", Y_ext, FILTER_CF, p_low=2.0, p_high=4.0, drift=True)
        r = subprocess.run([str(binary), str(p_cf_ext), str(tmp_path / "o.bin")], capture_output=True, check=False)
        assert r.returncode == 16, f"{binary.name} failed to reject CF extreme-input drift overflow (rc={r.returncode})"

    # 12. Printer guard test on ARM64: c0_mid is NaN (Hamilton with t0 > T//2) and huge magnitude (> 9e18)
    Y_short_ham = rng.normal(0.0, 1.0, size=(2, 20))
    p_nan_mid = write_tsfilter_input(tmp_path / "nan_mid.in", Y_short_ham, FILTER_HAMILTON, h=10, p=3)
    proc_nan, _ = _run_bin(BIN_ARM64, p_nan_mid, tmp_path / "nan_mid.out")
    assert "c0_mid=nan" in proc_nan.stdout

    Y_huge = Y_ok * 1e20
    p_huge = write_tsfilter_input(tmp_path / "huge.in", Y_huge, FILTER_HP, lam=1600.0)
    proc_huge, _ = _run_bin(BIN_ARM64, p_huge, tmp_path / "huge.out")
    assert "overflow" in proc_huge.stdout
