#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
# Mandatory 6-Gate Local Verification Pipeline for tsfilter-silicon (100% local, $0 CI spend).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Gate 1/6: Primary-source FRED dataset SHA-256 manifest verification (read-only) ==="
python3 - <<'EOF'
import hashlib, json, pathlib

root = pathlib.Path(".")
manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))

def check(entry: dict) -> None:
    p = root / entry["path"]
    if not p.is_file():
        raise SystemExit(f"FAIL: Missing data file: {p}")
    raw = p.read_bytes()
    if b"\r" in raw:
        raise SystemExit(f"FAIL: Non-LF line ending found in {p}")
    got = hashlib.sha256(raw).hexdigest()
    if got != entry["sha256"]:
        raise SystemExit(f"FAIL: SHA-256 mismatch for {p}: {got} != {entry['sha256']}")

for sid, entry in manifest["quarterly_raw_series"].items():
    check(entry)
for name, entry in manifest["derived_datasets"].items():
    check(entry)
print(
    f"PASS: Verified LF + SHA-256 of {len(manifest['quarterly_raw_series'])} raw FRED CSVs "
    f"and {len(manifest['derived_datasets'])} derived panels."
)
EOF

echo ""
echo "=== Gate 2/6: Build raw ARM64 NEON binary, Portable C (-O3 -mcpu=native), & Fair NEON-C (-O3 -mcpu=native, strict IEEE-754) ==="
python3 silicon/build_tsfilter.py
clang -O3 -mcpu=native -Wall -Wextra -Werror -o baselines/c/tsfilter_c baselines/c/tsfilter_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror -o baselines/c/tsfilter_c_simd baselines/c/tsfilter_c_simd.c -lm

echo ""
echo "=== Gate 3/6: Binary hygiene, codesign, nm -u, NEON opcodes, reg-31 scan & privacy scan ==="
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo ""
echo "=== Gate 4/6: Mathematical parity, StataNow 19.5 SE receipt, statsmodels, Fair-C (-O3 -mcpu=native) live timing & safety tests ==="
uv run --with pytest --with statsmodels --with numpy --with pandas pytest -q tests/test_parity.py
uv run --with numpy --with pandas python3 - <<'EOF'
import math, pathlib, statistics, subprocess, tempfile
import numpy as np
import pandas as pd
from silicon.wire import FILTER_BK, FILTER_CF, FILTER_HAMILTON, FILTER_HP, read_tsfilter_output, write_tsfilter_input

df_q = pd.read_csv("data/fred_macro_quarterly.csv")
df_m = pd.read_csv("data/fred_panel_128_monthly.csv")
Y_q = df_q.iloc[:, 1:].to_numpy(dtype=np.float64).T
Y_m = df_m.iloc[:, 1:].to_numpy(dtype=np.float64).T

specs = [
    ("q_hp", Y_q, FILTER_HP, {"lam": 1600.0}, 5e-12),
    ("q_ham", Y_q, FILTER_HAMILTON, {"h": 8, "p": 4}, 1e-13),
    ("q_bk", Y_q, FILTER_BK, {"p_low": 6.0, "p_high": 32.0, "K": 12}, 1e-13),
    ("q_cf", Y_q, FILTER_CF, {"p_low": 6.0, "p_high": 32.0, "drift": True}, 1e-13),
    ("m_hp", Y_m, FILTER_HP, {"lam": 129600.0}, 2e-10),
    ("m_ham", Y_m, FILTER_HAMILTON, {"h": 24, "p": 12}, 1e-13),
    ("m_bk", Y_m, FILTER_BK, {"p_low": 18.0, "p_high": 96.0, "K": 36}, 1e-13),
    ("m_cf", Y_m, FILTER_CF, {"p_low": 18.0, "p_high": 96.0, "drift": True}, 1e-13),
]

ratios = []
with tempfile.TemporaryDirectory() as td:
    td_p = pathlib.Path(td)
    print("Live Fair-C (-O3 -mcpu=native, strict IEEE-754) 5-rep interleaved receipt:")
    for label, Y, ft, params, tol in specs:
        inp = write_tsfilter_input(td_p / f"{label}.in", Y, ft, **params)
        oa, os_ = td_p / f"{label}_a.out", td_p / f"{label}_s.out"
        subprocess.run(["dist/tsfilter_arm64", str(inp), str(oa)], check=True, capture_output=True)
        subprocess.run(["baselines/c/tsfilter_c_simd", str(inp), str(os_)], check=True, capture_output=True)
        ta, ts = [], []
        for i in range(5):
            pair = [("a", "dist/tsfilter_arm64", oa), ("s", "baselines/c/tsfilter_c_simd", os_)]
            if i % 2 == 1:
                pair.reverse()
            for _, b, o in pair:
                subprocess.run([b, str(inp), str(o)], check=True, capture_output=True)
            out_a = read_tsfilter_output(oa)
            out_s = read_tsfilter_output(os_)
            ta.append(out_a["compute_ns"] / 1e6)
            ts.append(out_s["compute_ns"] / 1e6)
        ca, cs = out_a["cycle"], out_s["cycle"]
        assert np.array_equal(np.isnan(ca), np.isnan(cs)), f"NaN mismatch in {label}"
        mask = ~np.isnan(ca)
        max_abs = float(np.max(np.abs(ca[mask] - cs[mask])))
        max_rel = max_abs / max(1e-15, float(np.max(np.abs(cs[mask]))))
        assert max_abs < tol, f"Parity failure in {label}: {max_abs} >= {tol}"
        med_a, med_s = statistics.median(ta), statistics.median(ts)
        ratio = med_s / med_a
        ratios.append(ratio)
        print(
            f"  {label:6s} | arm64={med_a:.4f} ms  fair_c={med_s:.4f} ms  ratio={ratio:.3f}x  "
            f"max_abs={max_abs:.2e}  max_rel={max_rel:.2e}"
        )
geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
print(f"PASS: Live Fair-C parity & timing verified across 8 workloads (geomean ratio={geomean:.3f}x).")
EOF

echo ""
echo "=== Gate 5/6: Ruff static lint across silicon/, scripts/, tests/ ==="
uvx ruff check silicon scripts tests

echo ""
echo "=== Gate 6/6: Zero-spend local CI guard (no hosted GitHub Actions workflows) ==="
if [ -d "$REPO_ROOT/.github/workflows" ] && [ -n "$(ls -A "$REPO_ROOT/.github/workflows" 2>/dev/null)" ]; then
    echo "FAIL: .github/workflows is non-empty"
    exit 1
fi
echo "BILLABLE: none"

echo ""
echo "ALL 6 VERIFICATION GATES PASSED."
