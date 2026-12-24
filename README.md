<p align="center">
  <img src="assets/header.jpg" alt="tsfilter-silicon — Hodrick-Prescott O(T) Pentadiagonal, Hamilton, Baxter-King & Christiano-Fitzgerald Filters in Raw ARM64 NEON" width="100%" />
</p>

# tsfilter-silicon

**Hodrick–Prescott (`O(T)` Pentadiagonal Band-$LDL^\top$), Hamilton (2018) Regression, Baxter–King (1999), and Christiano–Fitzgerald (2003) Multi-Series Macro Filters in Raw ARM64 NEON Machine Code.**

`dist/tsfilter_arm64` is a **16,635-byte (16.2 KiB)** Apple Silicon Mach-O executable emitted directly from a pure-Python ARM64 instruction encoder (`silicon/build_tsfilter.py`). It uses **zero compiler, zero assembler, zero linker, zero `libc` calls, and zero `libm` calls** (`nm -u` exits `0` with empty output; all file and memory operations execute via direct XNU `svc #0x80` kernel traps; trigonometric band-pass weights use an in-binary 3-term Cody–Waite $\sin(x)$ subroutine), signed with an inline SHA-256 `LC_CODE_SIGNATURE`. *(Per macOS Mach-O loader convention, the executable declares `/usr/lib/libSystem.B.dylib` in `LC_LOAD_DYLIB` but resolves zero symbols from it.)*

All four econometric filters process **two time series concurrently in 128-bit NEON FP64 registers (`v*.2d`)** across arbitrary multi-series panels ($1 \le N \le 65{,}536$, $4 \le T \le 65{,}536$), factoring shared filter operators once per batch:
1. **Hodrick–Prescott (1997):** Exact $O(T)$ pentadiagonal band-$LDL^\top$ solver for $(I_T + \lambda D_2^\top D_2)\tau = y$ with zero dense $T \times T$ matrix, paired with exact algebraic linear endpoint pre-detrending ($D_2(\alpha + \beta t) \equiv 0$) that cuts FP64 cancellation error on trending series by **61×** relative to `statsmodels` SuperLU (`4.44e-14` vs `2.72e-12` against 60-digit exact arithmetic on U.S. Real GDP).
2. **Hamilton (2018):** OLS projection $y_t = \beta_0 + \sum_{j=1}^{p} \beta_j y_{t-h-j+1} + c_t$ solved via **2-pass iterated Modified Gram–Schmidt QR** in 128-bit NEON with explicit rank-deficiency guards (achieving `< 1.6e-13` parity even on highly collinear $I(1)$ macro series).
3. **Baxter–King (1999):** Symmetric fixed-length zero-sum band-pass filter with dynamic in-binary weights for arbitrary $[p_{\text{low}}, p_{\text{high}}]$ and truncation lead/lag $K$.
4. **Christiano–Fitzgerald (2003):** Asymmetric full-sample random-walk optimal band-pass filter supporting both drift-removed (`drift=1`) and driftless (`drift=0`) specifications.

---

## U.S. Real GDP Business Cycle & 4-Engine Apple M5 Throughput

<p align="center">
  <img src="assets/tsfilter_benchmark.png" alt="U.S. Real GDP Business Cycle (1960Q1-2025Q3) comparing HP, Hamilton, BK, and CF filters, and 4-engine batch compute latency on Apple M5" width="100%" />
</p>

---

## Mathematical Verification & Parity Class A Receipts

All four filters are verified on primary-source Federal Reserve Economic Data (**FRED**) against four independent oracles (full machine-readable receipts in [`benchmarks/results.json`](benchmarks/results.json)):
1. **Live-Verified StataNow 19.5 SE Receipt** (`tsfilter hp`, `tsfilter bk`, `tsfilter cf` with/without `drift`, and `regress` Hamilton in `set type double`; reproducible do-file in [`baselines/stata/verify_tsfilter.do`](baselines/stata/verify_tsfilter.do) and saved oracle in [`baselines/stata/stata_tsfilter_oracle.csv`](baselines/stata/stata_tsfilter_oracle.csv))
2. **Python `statsmodels` & `numpy`** (`hp_filter.hpfilter`, `bk_filter.bkfilter`, `cf_filter.cffilter`, and `np.linalg.lstsq`)
3. **Matched 2-Series NEON-Intrinsics C Baseline** (`baselines/c/tsfilter_c_simd.c`, `<arm_neon.h>` + `restrict`, `clang -O3 -mcpu=native -Wall -Wextra -Werror`)
4. **Strict Scalar IEEE-754 C Baseline** (`baselines/c/tsfilter_c.c`, `clang -O3 -mcpu=native -Wall -Wextra -Werror`)

### Live StataNow 19.5 SE Parity (`1960Q1–2025Q3`, `T = 263`, Cycle `max |Δ c|`)

| FRED Series | HP (`λ = 1600`) | BK (`[6, 32], K = 12`) | CF (`[6, 32], drift`) | CF (`[6, 32], nodrift`) | Hamilton (`h = 8, p = 4`) |
|---|---:|---:|---:|---:|---:|
| `GDPC1` (log Real GDP) | **`4.37e-14`** | **`3.09e-15`** | **`3.19e-15`** | **`2.69e-15`** | **`2.49e-13`** |
| `INDPRO` (log Ind. Prod.) | **`9.81e-14`** | **`1.54e-15`** | **`9.16e-16`** | **`1.56e-15`** | **`1.61e-13`** |
| `UNRATE` (Unemp. Rate, %) | **`5.52e-13`** | **`2.44e-15`** | **`3.89e-15`** | **`4.44e-15`** | **`1.78e-14`** |
| `FEDFUNDS` (Fed Funds, %) | **`1.18e-12`** | **`4.44e-15`** | **`4.88e-15`** | **`4.88e-15`** | **`1.39e-13`** |

### Full Multi-Series Panel Parity (`max |Δ c|` Across All Series)

| Panel & Filter | Dimensions `(N, T)` | vs `statsmodels` / `numpy` | vs Scalar C (`tsfilter_c`) | vs NEON C (`tsfilter_c_simd`) | Notes |
|---|---:|---:|---:|---:|---|
| Quarterly HP (`λ = 1600`) | `(32, 263)` | `3.62e-12` | `1.61e-12` | `1.59e-12` | `4.44e-14` vs 60-digit exact on `GDPC1` (`statsmodels`: `2.72e-12`) |
| Quarterly Hamilton (`h = 8, p = 4`) | `(32, 263)` | **`7.82e-14`** | **`1.24e-14`** | **`0.00e+00`** | Bit-identical to NEON-intrinsics C |
| Quarterly BK (`[6, 32], K = 12`) | `(32, 263)` | **`4.12e-15`** | **`4.44e-15`** | **`1.78e-15`** | Zero-`libm` Cody–Waite $\sin(x)$ weights |
| Quarterly CF (`[6, 32], drift`) | `(32, 263)` | **`7.99e-15`** | **`4.73e-15`** | **`2.89e-15`** | Additive trend $\tau = y - c$ (Stata convention; see note below) |
| Monthly HP (`λ = 129600`) | `(128, 429)` | `1.98e-10` | `8.32e-11` | `8.32e-11` | $\kappa(I + 129600 D_2^\top D_2) \approx 2.07 \times 10^6$ |
| Monthly Hamilton (`h = 24, p = 12`) | `(128, 429)` | **`1.53e-13`** | **`3.38e-14`** | **`0.00e+00`** | 13-regressor 2-pass MGS QR, bit-identical to NEON C |
| Monthly BK (`[18, 96], K = 36`) | `(128, 429)` | **`2.84e-14`** | **`9.77e-15`** | **`9.33e-15`** | 73-tap symmetric convolution across 128 series |
| Monthly CF (`[18, 96], drift`) | `(128, 429)` | **`1.78e-14`** | **`7.99e-15`** | **`4.88e-15`** | Exact endpoint-adjusted $O(T^2)$ filter across 128 series |

*CF Trend Convention Note:* `tsfilter_arm64` follows Stata's `tsfilter cf ..., drift trend(...)` additive decomposition $\tau_t = y_t - c_t$ (so $\tau_t + c_t = y_t$ identically, matching Stata to `5.33e-15`), whereas `statsmodels.cffilter(..., drift=True)` returns the drift-removed trend $(y_t - \hat{\mu} t) - c_t$. Cycle series $c_t$ match both Stata and `statsmodels` to `< 8e-15`.

---

## 4-Way Interleaved Benchmarks (Apple M5, Zero Extrapolation)

Every benchmark runs **15 interleaved trials** (after 2 warmups, rotating engine order each trial) on identical real FRED panels. Native compute latency is read inside each binary via Apple Silicon's `MRS CNTVCT_EL0` hardware counter (**24 MHz clock, ~41.7 ns tick resolution**, scaled by `CNTFRQ_EL0`); end-to-end wall time includes full macOS process spawn, `mmap`, and binary output write. All numbers trace verbatim to [`benchmarks/results.json`](benchmarks/results.json):

### Real 32-Series Quarterly U.S. Macro Panel (`N = 32, T = 263`, `1960Q1–2025Q3`)

| Filter | `tsfilter_arm64` (Raw ARM64) | `tsfilter_c_simd` (NEON C) | `tsfilter_c` (Scalar C) | Python (`statsmodels`/`numpy`) | ARM64 vs NEON C | ARM64 vs Scalar C | ARM64 vs Python (comp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HP (`λ = 1600`)** | **27.4 µs** comp<br>2.53 ms wall | 28.6 µs comp<br>2.55 ms wall | 38.4 µs comp<br>2.50 ms wall | 4,596 µs (`4.60 ms`) | **1.04×** | **1.40×** | **167.7×** |
| **Hamilton (`h = 8, p = 4`)** | 156.3 µs comp<br>2.57 ms wall | **136.3 µs** comp<br>2.54 ms wall | 186.4 µs comp<br>2.60 ms wall | 734.6 µs | 0.87× | **1.19×** | **4.7×** |
| **Baxter–King (`[6, 32], K = 12`)** | 23.8 µs comp<br>2.68 ms wall | **22.8 µs** comp<br>2.62 ms wall | **22.8 µs** comp<br>2.59 ms wall | 948.2 µs | 0.96× | 0.96× | **39.9×** |
| **Christiano–Fitzgerald (`[6, 32]`)** | 463.8 µs comp<br>3.53 ms wall | **459.6 µs** comp<br>3.24 ms wall | 517.3 µs comp<br>3.19 ms wall | 52,672 µs (`52.67 ms`) | 0.99× | **1.12×** | **113.6×** |

### Real 128-Series Monthly U.S. Macro + 50-State Panel (`N = 128, T = 429`, `1990M01–2025M09`)

| Filter | `tsfilter_arm64` (Raw ARM64) | `tsfilter_c_simd` (NEON C) | `tsfilter_c` (Scalar C) | Python (`statsmodels`/`numpy`) | ARM64 Throughput (comp) | ARM64 vs NEON C | ARM64 vs Scalar C | ARM64 vs Python (comp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HP (`λ = 129600`)** | **171.7 µs** comp<br>3.29 ms wall | 177.4 µs comp<br>3.02 ms wall | 243.6 µs comp<br>3.09 ms wall | 21,744 µs (`21.74 ms`) | **745,634 series/s** | **1.03×** | **1.42×** | **126.7×** |
| **Hamilton (`h = 24, p = 12`)** | 5.31 ms comp<br>8.94 ms wall | **4.86 ms** comp<br>8.35 ms wall | 6.23 ms comp<br>9.68 ms wall | 8.18 ms | 24,095 series/s | 0.91× | **1.17×** | **1.5×** |
| **Baxter–King (`[18, 96], K = 36`)** | **375.6 µs** comp<br>3.71 ms wall | 379.3 µs comp<br>3.65 ms wall | 405.5 µs comp<br>3.63 ms wall | 3,560 µs (`3.56 ms`) | **340,803 series/s** | **1.01×** | **1.08×** | **9.5×** |
| **Christiano–Fitzgerald (`[18, 96]`)** | **5.95 ms** comp<br>10.00 ms wall | 6.02 ms comp<br>9.66 ms wall | 6.15 ms comp<br>9.33 ms wall | 344.84 ms | **21,510 series/s** | **1.01×** | **1.03×** | **57.9×** |

**What this isolation benchmark shows:**
- **Raw ARM64 NEON vs `statsmodels`/`numpy`:** Hand-emitted `tsfilter_arm64` delivers **`9.5×–167.7×`** compute speedups over `statsmodels` (`HP`, `BK`, `CF`) and **`1.5×–4.7×`** compute speedups over Apple Accelerate-backed `np.linalg.lstsq` (`Hamilton`). Even **including** macOS process launch (~3 ms), `tsfilter_arm64` beats in-process Python end-to-end on `HP` (`6.6×` on monthly 128-series, `1.8×` on quarterly 32-series) and `CF` (`34.5×` monthly, `14.9×` quarterly).
- **Raw ARM64 NEON vs Matched `clang -O3` NEON Intrinsics (`tsfilter_c_simd`):** On `HP`, `BK`, and `CF`, our unscheduled hand-emitted AArch64 binary matches or slightly edges `clang -O3 -mcpu=native` (`0.96×–1.04×`). On `Hamilton` (dense 2-pass MGS QR inner loops), compiler loop unrolling and instruction scheduling give `tsfilter_c_simd` a clean **`9%–13%` advantage** (`0.87×–0.91×`).
- **Process Launch Overhead:** On sub-millisecond workloads (`q_ham`, `q_bk`, `m_bk`), ~2.5–3.5 ms macOS process launch + `mmap` + file I/O dominates wall-clock latency, so in-process Python finishes faster wall-to-wall on a single small `q_ham` or `q_bk` call (`0.73 ms` / `0.95 ms` vs `2.57 ms` / `2.68 ms`).

---

## Raw ARM64 + 128-Bit NEON Disassembly (`otool -tvj dist/tsfilter_arm64`)

Binary footprint: **16,635 bytes total** (`6,080 B` text / `1,520` instructions, `424 B` rodata, **108 NEON `.2d`/`.16b` SIMD opcodes**, `0` external symbols, `0` illegal `.long` words, `0` `mov reg, sp/xzr` instructions):

| Address | Machine Word | Disassembly | Kernel Role |
|---|---|---|---|
| `0x100001010` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (`SYS_open`/`SYS_lseek`/`SYS_mmap`/`SYS_write`/`SYS_exit`) |
| `0x100001440` | `d53be05c` | `mrs x28, CNTVCT_EL0` | Start of hardware-counter compute timing window (24 MHz, ~41.7 ns tick) |
| `0x10000147c` | `d53be001` | `mrs x1, CNTFRQ_EL0` | Hardware counter frequency read for exact integer nanosecond scaling |
| `0x100001bf0` | `4efdd400` | `fsub.2d v0, v0, v29` | 2-series concurrent exact linear pre-detrending inside HP kernel |
| `0x100001d50` | `4ee6cc80` | `fmls.2d v0, v4, v6` | 2-series concurrent HP pentadiagonal back-substitution (`- l2[t] * tau[t+2]`) |
| `0x100001f60` | `6ee1fa10` | `fsqrt.2d v16, v16` | 2-series concurrent column norm in Hamilton 2-pass MGS QR |
| `0x100001f90` | `4e62cc20` | `fmla.2d v0, v1, v2` | 2-series concurrent inner product `Q[:, m]^T Q[:, j]` in Hamilton QR |
| `0x1000020a8` | `6e60fc21` | `fdiv.2d v1, v1, v0` | 2-series reciprocal pivot scaling `1 / R[j, j]` after singularity guard |
| `0x1000023c4` | `6e71dca0` | `fmul.2d v0, v5, v17` | 2-series Baxter–King symmetric center-tap product `a[0] * y[t]` |
| `0x1000025bc` | `4ee2cc20` | `fmls.2d v0, v1, v2` | 2-series Christiano–Fitzgerald linear drift removal `y[t] - mu * t` |

---

## Primary-Source FRED Datasets (`data/manifest.json`)

All time series are downloaded from the Federal Reserve Bank of St. Louis (**FRED**), normalized to LF line endings, and SHA-256 pinned in [`data/manifest.json`](data/manifest.json):

| Dataset File | Dimensions | Span | Composition & Provenance |
|---|---:|---|---|
| [`data/fred_macro_quarterly.csv`](data/fred_macro_quarterly.csv) | **32 × 263** | `1960Q1–2025Q3` | 16 native quarterly NIPA & productivity series (`GDPC1`, `PCECC96`, `GPDIC1`, `GCEC1`, `EXPGSC1`, `IMPGSC1`, `OUTNFB`, `COMPNFB`, `FINSLC1`, `DPIC96`, `ULCNFB`, `PNFI`, `GDPDEF`, `PCECTPI`, `OPHNFB`, `HOANBS`) + 16 quarterly-averaged monthly macro indicators (`INDPRO`, `PAYEMS`, `UNRATE`, `CPIAUCSL`, `FEDFUNDS`, `GS10`, `TB3MS`, `HOUST`, `M2SL`, `CE16OV`, `MANEMP`, `USPRIV`, `AWHMAN`, `PPIACO`, `AAA`, `BAA`). |
| [`data/fred_panel_128_monthly.csv`](data/fred_panel_128_monthly.csv) | **128 × 429** | `1990M01–2025M09` | 50 U.S. state unemployment rates (`AKUR`..`WYUR`, BLS LAUS) + 50 U.S. state nonfarm payrolls (`AKNA`..`WYNA`, BLS CES) + 28 national monthly FRED indicators. |
| [`data/usrec_quarterly.csv`](data/usrec_quarterly.csv) | `263` | `1960Q1–2025Q3` | Official NBER recession indicator (`USREC`) aligned to quarterly panel. |
| [`data/usrec_monthly.csv`](data/usrec_monthly.csv) | `429` | `1990M01–2025M09` | Official NBER recession indicator (`USREC`) aligned to monthly panel. |

*Calendar Contiguity Note:* BLS did not publish October 2025 CPI (`CPIAUCSL`) due to the 2025 federal funding lapse. Both balanced panels terminate cleanly at the last contiguous pre-gap period (`2025Q3` quarterly, `2025M09` monthly) with zero imputation and zero compressed calendar steps.

### Econometric References
- Hodrick, R. J., & Prescott, E. C. (1997). *Postwar U.S. Business Cycles: An Empirical Investigation*. Journal of Money, Credit and Banking, 29(1), 1–16.
- Baxter, M., & King, R. G. (1999). *Measuring Business Cycles: Approximate Band-Pass Filters for Macroeconomic Time Series*. Review of Economics and Statistics, 81(4), 575–593.
- Christiano, L. J., & Fitzgerald, T. J. (2003). *The Band Pass Filter*. International Economic Review, 44(2), 435–465.
- Hamilton, J. D. (2018). *Why You Should Never Use the Hodrick-Prescott Filter*. Review of Economics and Statistics, 100(5), 831–843.

---

## Scope, Limitations & Econometric Caveats

1. **Hamilton (2018) Critique & Endpoint Sensitivity:** Implementing all four filters side by side does not imply methodological equivalence. As Hamilton (2018) demonstrated, applying the two-sided Hodrick–Prescott filter to an $I(1)$ random walk produces spurious cyclical dynamics unrelated to the underlying data-generating process, imposes a fixed smoothing parameter ($\lambda = 1600$) rarely justified by the signal-to-noise ratio, and creates severe **end-of-sample revision bias** (shared by asymmetric Christiano–Fitzgerald) as future observations arrive. Conversely, Hamilton's one-sided regression filter eliminates future-data leakage at the cost of dropping $h + p - 1$ leading observations and exhibiting larger amplitude swings after abrupt structural breaks (visible in the 2020–2023 post-COVID rebound in Panel A). Baxter–King eliminates asymmetric endpoint distortion only by returning `NaN` for the first and last $K$ periods, making it unusable for real-time end-of-sample monitoring.
2. **Compiler-Scheduled SIMD C Beats Raw ARM64 on Hamilton MGS QR:** On `Hamilton` (`q_ham`, `m_ham`), `clang -O3 -mcpu=native` over `<arm_neon.h>` (`baselines/c/tsfilter_c_simd.c`) runs `9%–13%` faster than `dist/tsfilter_arm64` due to instruction scheduling and loop unrolling inside the 2-pass MGS dot/axpy loops.
3. **Sub-Millisecond Process Launch Overhead:** Invoking `dist/tsfilter_arm64` as a separate CLI process incurs ~2.5–3.5 ms of macOS spawn + `mmap` + file-write latency. On small single-panel `BK` or `Hamilton` calls, in-process Python finishes sooner wall-to-wall; the native binary pays off on large multi-series batches, high-$\lambda$ HP panels, or $O(T^2)$ Christiano–Fitzgerald panels.
4. **Complete Finite Series Only:** All four filters require balanced, gap-free, finite FP64 input series (`NaN` / `±Inf` inputs are rejected cleanly with exit code `14`; singular/constant Hamilton regressors are rejected with exit code `16`). For ragged-edge or missing-observation state-space smoothing, see [`kalman-silicon`](https://github.com/deluair/kalman-silicon).
5. **Hardware Timer, Mach-O Loader & Platform Scope:** Compute latency is measured via Apple Silicon `CNTVCT_EL0` (24 MHz, ~41.7 ns tick resolution). The binary declares `/usr/lib/libSystem.B.dylib` in `LC_LOAD_DYLIB` per macOS `dyld` convention while resolving zero external symbols (`nm -u` is empty), and targets macOS ARM64 (Apple Silicon M1–M5) exclusively.

---

## Reproducibility & Local 6-Gate Verification

```bash
# Run all 6 mandatory local verification gates ($0 CI spend):
#   1. Read-only LF + SHA-256 manifest verification across all FRED datasets
#   2. Build dist/tsfilter_arm64 + strict scalar C + NEON-intrinsics C
#   3. Binary hygiene, codesign, nm -u, NEON opcodes, reg-31 scan & privacy scan
#   4. Parity tests vs StataNow 19.5 SE receipt, statsmodels, C/SIMD C & malformed/NaN safety
#   5. Ruff static lint across silicon/, scripts/, tests/
#   6. Zero-spend local CI guard (0 hosted GitHub Actions workflows)
./scripts/verify.sh

# Refresh live primary-source FRED datasets (optional; add --local to rebuild from data/raw):
python3 scripts/fetch_fred_data.py

# Re-run interleaved 4-engine benchmarks and regenerate assets/tsfilter_benchmark.png:
uv run --with statsmodels --with numpy --with pandas --with matplotlib \
  python3 scripts/benchmark_and_plot.py

# Re-run live StataNow 19.5 SE oracle from the repository root (requires Stata):
stata-se -b do baselines/stata/verify_tsfilter.do
```

## License

MIT License — see [`LICENSE`](LICENSE).
