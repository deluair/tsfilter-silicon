<p align="center">
  <img src="assets/header.jpg" alt="tsfilter-silicon — Hodrick-Prescott O(T) Pentadiagonal, Hamilton, Baxter-King & Christiano-Fitzgerald Filters in Raw ARM64 NEON" width="100%" />
</p>

# tsfilter-silicon

**Hodrick–Prescott (`O(T)` Pentadiagonal Band-$LDL^\top$), Hamilton (2018) Regression, Baxter–King (1999), and Christiano–Fitzgerald (2003) Multi-Series Macro Filters in Raw ARM64 NEON Machine Code.**

`dist/tsfilter_arm64` is a **16,635-byte (16.2 KiB)** Apple Silicon Mach-O executable emitted directly from a pure-Python ARM64 instruction encoder (`silicon/build_tsfilter.py`). It uses **zero compiler, zero assembler, zero linker, zero `libc` calls, and zero `libm` calls** (`nm -u` exits `0` with empty output; all file and memory operations execute via direct XNU `svc #0x80` kernel traps; trigonometric band-pass weights use an in-binary 3-term Cody–Waite $\sin(x)$ subroutine achieving $\le 1.6 \times 10^{-16}$ max abs error, ~2.1 ULP random / ~13.1 ULP near zeros), signed with an inline SHA-256 `LC_CODE_SIGNATURE`. *(Per macOS Mach-O loader convention, the executable declares `/usr/lib/libSystem.B.dylib` in `LC_LOAD_DYLIB` but resolves zero symbols from it.)*

All four econometric filters process **two time series concurrently in 128-bit NEON FP64 registers (`v*.2d`)** across arbitrary multi-series panels ($1 \le N \le 65{,}536$, $4 \le T \le 65{,}536$), factoring shared filter operators once per batch:
1. **Hodrick–Prescott (1997):** Exact $O(T)$ pentadiagonal band-$LDL^\top$ solver for $(I_T + \lambda D_2^\top D_2)\tau = y$ with zero dense $T \times T$ matrix, special-casing $\lambda = 0$ identically ($\tau = y, c = 0$) and pairing $\lambda > 0$ with exact algebraic linear endpoint pre-detrending ($D_2(\alpha + \beta t) \equiv 0$) that cuts FP64 cancellation error on trending series by **61×** relative to `statsmodels` SuperLU (`4.44e-14` vs `2.72e-12` against 60-digit exact arithmetic on U.S. Real GDP).
2. **Hamilton (2018):** Full-sample OLS projection $y_t = \beta_0 + \sum_{j=1}^{p} \beta_j y_{t-h-j+1} + c_t$ solved via **2-pass iterated Modified Gram–Schmidt QR** in 128-bit NEON with explicit rank-deficiency and finiteness guards (achieving `<= 2.49e-13` cycle parity vs saved StataNow 19.5 SE receipts and `<= 1.53e-13` vs `numpy` even on highly collinear $I(1)$ macro series).
3. **Baxter–King (1999):** Symmetric fixed-length zero-sum band-pass filter with dynamic in-binary weights for arbitrary $[p_{\text{low}}, p_{\text{high}}]$ and truncation lead/lag $K$.
4. **Christiano–Fitzgerald (2003):** Asymmetric full-sample random-walk optimal band-pass filter supporting both drift-removed (`drift=1`) and driftless (`drift=0`) specifications.

---

## U.S. Real GDP Business Cycle & 4-Engine Apple M5 Max Throughput

<p align="center">
  <img src="assets/tsfilter_benchmark.png" alt="U.S. Real GDP Business Cycle (1960Q1-2025Q3) comparing HP, Hamilton, BK, and CF filters, and 4-engine batch compute latency on Apple M5 Max" width="100%" />
</p>

---

## Mathematical Verification & Parity Class A Receipts

All four filters are verified on primary-source Federal Reserve Economic Data (**FRED**) against **two independent econometric oracles plus two matched native C ports** (full machine-readable receipts in [`benchmarks/results.json`](benchmarks/results.json)):
1. **Saved StataNow 19.5 SE Receipt** (`tsfilter hp`, `tsfilter bk`, `tsfilter cf` with/without `drift`, and `regress` Hamilton in `set type double`; reproducible do-file in [`baselines/stata/verify_tsfilter.do`](baselines/stata/verify_tsfilter.do) and saved oracle output in [`baselines/stata/stata_tsfilter_oracle.csv`](baselines/stata/stata_tsfilter_oracle.csv))
2. **Python `statsmodels` & `numpy`** (`hp_filter.hpfilter`, `bk_filter.bkfilter`, `cf_filter.cffilter`, and `np.linalg.lstsq`, run live across all 32 quarterly and all 128 monthly series in `tests/test_parity.py`)
3. **Matched 2-Series NEON-Intrinsics C Port** (`baselines/c/tsfilter_c_simd.c`, `<arm_neon.h>`, `clang -O3 -mcpu=native -Wall -Wextra -Werror`)
4. **Portable C Port (`clang -O3`, auto-vectorized)** (`baselines/c/tsfilter_c.c`, `clang -O3 -mcpu=native -Wall -Wextra -Werror`; Clang auto-vectorizes and FMA-contracts hot loops)

### Saved StataNow 19.5 SE Receipt Parity (`1960Q1–2025Q3`, `T = 263`, Cycle `max |Δ c|`)

| FRED Series | HP (`λ = 1600`) | BK (`[6, 32], K = 12`) | CF (`[6, 32], drift`) | CF (`[6, 32], nodrift`) | Hamilton (`h = 8, p = 4`) |
|---|---:|---:|---:|---:|---:|
| `GDPC1` (log Real GDP) | **`4.37e-14`** | **`3.09e-15`** | **`3.19e-15`** | **`2.69e-15`** | **`2.49e-13`** |
| `INDPRO` (log Ind. Prod.) | **`9.81e-14`** | **`1.54e-15`** | **`9.16e-16`** | **`1.56e-15`** | **`1.61e-13`** |
| `UNRATE` (Unemp. Rate, %) | **`5.52e-13`** | **`2.44e-15`** | **`3.89e-15`** | **`4.44e-15`** | **`1.78e-14`** |
| `FEDFUNDS` (Fed Funds, %) | **`1.18e-12`** | **`4.44e-15`** | **`4.88e-15`** | **`4.88e-15`** | **`1.39e-13`** |

### Full Multi-Series Panel Parity (`max |Δ c|` Across All Series)

| Panel & Filter | Dimensions `(N, T)` | vs `statsmodels` / `numpy` | vs Portable C (`tsfilter_c`) | vs NEON C (`tsfilter_c_simd`) | Notes |
|---|---:|---:|---:|---:|---|
| Quarterly HP (`λ = 1600`) | `(32, 263)` | `3.62e-12` | `1.61e-12` | `1.59e-12` | `4.44e-14` vs 60-digit exact on `GDPC1` (`statsmodels`: `2.72e-12`) |
| Quarterly Hamilton (`h = 8, p = 4`) | `(32, 263)` | **`7.82e-14`** | **`1.24e-14`** | **`0.00e+00`** | Bit-identical to NEON-intrinsics C |
| Quarterly BK (`[6, 32], K = 12`) | `(32, 263)` | **`4.12e-15`** | **`4.44e-15`** | **`1.78e-15`** | Zero-`libm` Cody–Waite $\sin(x)$ weights |
| Quarterly CF (`[6, 32], drift`) | `(32, 263)` | **`7.99e-15`** | **`4.73e-15`** | **`2.89e-15`** | Additive trend $\tau = y - c$ (Stata convention; see note below) |
| Monthly HP (`λ = 129600`) | `(128, 429)` | `1.98e-10` | `8.32e-11` | `8.32e-11` | $\kappa(I + 129600 D_2^\top D_2) \approx 2.07 \times 10^6$ |
| Monthly Hamilton (`h = 24, p = 12`) | `(128, 429)` | **`1.53e-13`** | **`3.38e-14`** | **`0.00e+00`** | 13-regressor 2-pass MGS QR, bit-identical to NEON C |
| Monthly BK (`[18, 96], K = 36`) | `(128, 429)` | **`2.84e-14`** | **`9.77e-15`** | **`9.33e-15`** | 73-tap symmetric convolution across all 128 series |
| Monthly CF (`[18, 96], drift`) | `(128, 429)` | **`1.78e-14`** | **`7.99e-15`** | **`4.88e-15`** | Exact endpoint-adjusted $O(T^2)$ filter across all 128 series |

*CF Trend Convention Note:* `tsfilter_arm64` follows Stata's `tsfilter cf ..., drift trend(...)` additive decomposition $\tau_t = y_t - c_t$ (matching the saved Stata trend receipt to `5.33e-15` on `GDPC1` and `<= 7.11e-15` across all four receipt series, recorded in `benchmarks/results.json`), whereas `statsmodels.cffilter(..., drift=True)` returns the drift-removed trend $(y_t - \hat{\mu} t) - c_t$. Cycle series $c_t$ match both Stata and `statsmodels` to `<= 7.99e-15` on quarterly panels and `<= 1.78e-14` on the 128-series monthly panel.

---

## 4-Way Interleaved Benchmarks (Apple M5 Max, Fair `-O3 -mcpu=native` C, Zero Extrapolation)

Every benchmark runs **25 interleaved trials** (after 3 warmups, rotating engine order each trial) on identical real FRED panels. Native compute latency is read inside each binary via Apple Silicon's `MRS CNTVCT_EL0` hardware counter scaled by each binary's own `CNTFRQ_EL0` using overflow-safe integer arithmetic (`(dt / freq) * 1e9 + ((dt % freq) * 1e9) / freq`): `dist/tsfilter_arm64` stamps `LC_BUILD_VERSION` macOS 14.0 SDK (`24 MHz` virtualized `CNTFRQ_EL0`, ~41.7 ns tick), while Clang-built C baselines (`clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`, strict IEEE-754, zero `-ffast-math`) link against the host macOS SDK (`1 GHz` `CNTFRQ_EL0`, 1 ns tick). Python timings use `time.perf_counter_ns()`. End-to-end wall time includes full macOS process spawn, `mmap`, and binary output write. Relative FP64 cycle error is $L_\infty$-normalized ($\max |c_{\text{arm}} - c_{\text{simd}}| / \max |c_{\text{simd}}|$ on non-NaN observations). All numbers and per-binary clock frequencies trace verbatim to [`benchmarks/results.json`](benchmarks/results.json):

### Real 32-Series Quarterly U.S. Macro Panel (`N = 32, T = 263`, `1960Q1–2025Q3`)

| Filter | `tsfilter_arm64` (Raw ARM64) | `tsfilter_c_simd` (Fair NEON-C, `-O3 -mcpu=native`) | `tsfilter_c` (Portable C, `-O3 -mcpu=native`) | Python (`statsmodels`/`numpy`) | ARM64 vs Fair NEON-C (comp) | ARM64 vs Portable C (comp) | ARM64 vs Python (comp) | FP64 Parity vs NEON-C (`max_abs` / `max_rel`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HP (`λ = 1600`)** | **27.6 µs** (`0.0276 ms`) comp<br>2.99 ms wall | 28.5 µs (`0.0285 ms`) comp<br>3.05 ms wall | 38.8 µs (`0.0388 ms`) comp<br>**2.92 ms** wall | 4,672 µs (`4.67 ms`) | **1.03×** (`1.034×`) | **1.41×** | **169.4×** | `1.59e-12` / `1.98e-13` |
| **Hamilton (`h = 8, p = 4`)** | 155.5 µs (`0.1555 ms`) comp<br>3.14 ms wall | **137.8 µs** (`0.1378 ms`) comp<br>**3.11 ms** wall | 186.6 µs (`0.1866 ms`) comp<br>3.11 ms wall | **760.6 µs** (`0.76 ms`) | 0.89× (`0.886×`) | **1.20×** | **4.9×** | **`0.00e+00`** / **`0.00e+00`** |
| **Baxter–King (`[6, 32], K = 12`)** | 24.2 µs (`0.0242 ms`) comp<br>3.72 ms wall | 23.6 µs (`0.0236 ms`) comp<br>3.62 ms wall | **23.5 µs** (`0.0235 ms`) comp<br>**3.56 ms** wall | **1,017 µs** (`1.02 ms`) | 0.98× (`0.978×`) | 0.97× | **42.1×** | `1.78e-15` / `3.91e-16` |
| **Christiano–Fitzgerald (`[6, 32]`)** | 460.0 µs (`0.4600 ms`) comp<br>4.52 ms wall | **459.8 µs** (`0.4598 ms`) comp<br>**4.19 ms** wall | 520.8 µs (`0.5208 ms`) comp<br>4.23 ms wall | 51,477 µs (`51.48 ms`) | 1.00× (`1.000×`) | **1.13×** | **111.9×** | `2.89e-15` / `6.27e-16` |

### Real 128-Series Monthly U.S. Macro + 50-State Panel (`N = 128, T = 429`, `1990M01–2025M09`)

| Filter | `tsfilter_arm64` (Raw ARM64) | `tsfilter_c_simd` (Fair NEON-C, `-O3 -mcpu=native`) | `tsfilter_c` (Portable C, `-O3 -mcpu=native`) | Python (`statsmodels`/`numpy`) | ARM64 Throughput (comp) | ARM64 vs Fair NEON-C (comp) | ARM64 vs Portable C (comp) | ARM64 vs Python (comp) | FP64 Parity vs NEON-C (`max_abs` / `max_rel`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HP (`λ = 129600`)** | **174.9 µs** (`0.1749 ms`) comp<br>4.52 ms wall | 177.6 µs (`0.1776 ms`) comp<br>**3.98 ms** wall | 242.0 µs (`0.2420 ms`) comp<br>4.03 ms wall | 21,584 µs (`21.58 ms`) | **731,951 series/s** | **1.02×** (`1.016×`) | **1.38×** | **123.4×** | `8.32e-11` / `3.53e-12` |
| **Hamilton (`h = 24, p = 12`)** | 5.11 ms comp<br>9.20 ms wall | **4.66 ms** comp<br>**8.76 ms** wall | 5.98 ms comp<br>9.97 ms wall | **7.84 ms** | 25,045 series/s | 0.91× (`0.913×`) | **1.17×** | **1.5×** | **`0.00e+00`** / **`0.00e+00`** |
| **Baxter–King (`[18, 96], K = 36`)** | 372.1 µs (`0.3721 ms`) comp<br>4.40 ms wall | **357.7 µs** (`0.3577 ms`) comp<br>4.24 ms wall | 384.8 µs (`0.3848 ms`) comp<br>**3.96 ms** wall | **3,444 µs** (`3.44 ms`) | 344,009 series/s | 0.96× (`0.961×`) | **1.03×** | **9.3×** | `9.33e-15` / `1.08e-15` |
| **Christiano–Fitzgerald (`[18, 96]`)** | **5.66 ms** comp<br>11.12 ms wall | 5.73 ms comp<br>**9.83 ms** wall | 5.87 ms comp<br>9.92 ms wall | 329.57 ms | **22,611 series/s** | **1.01×** (`1.011×`) | **1.04×** | **58.2×** | `4.88e-15` / `6.02e-16` |

**Fair-C (`-O3 -mcpu=native`) Audit & Root-Cause Note (Why the Headline Ratio Moved `1.11× → 1.034×` Max / `0.973×` Geomean):**
- **No hidden C handicap found:** `baselines/c/tsfilter_c_simd.c` is genuinely 1-to-1 matched with `dist/tsfilter_arm64` — compiled with `clang -O3 -mcpu=native -Wall -Wextra -Werror -lm` (strict IEEE-754, zero `-ffast-math`), explicit `<arm_neon.h>` `float64x2_t` intrinsics, `restrict` on every parameter and scratch pointer, identical pair-packed memory layout, identical 1-accumulator recurrence structure (bit-identical `0.00e+00` on Hamilton), and identical `CNTVCT_EL0`/`CNTFRQ_EL0` compute timing.
- **Root cause of the prior `1.11×` headline:** The previous 15-trial Apple M5 run already showed `0.88×–1.02×` on 7 of 8 workloads (geomean `0.98×`); only the smallest workload (`q_hp`, ~29 µs total, of which ~25% is first-touch `MAP_ANON` zero-page fault latency inside the timed window) swung by 3.2 µs to `1.11×` (`28.7` vs `31.9 µs`) and was elevated as the repo's headline ratio. Re-verified live on **Apple M5 Max** across 25 interleaved trials, **all 8 workloads sit at `0.886×–1.034×`** (`q_hp` `1.034×`, `m_hp` `1.016×`, `m_cf` `1.011×`, `q_cf` `1.000×`, `q_bk` `0.978×`, `m_bk` `0.961×`, `m_ham` `0.913×`, `q_ham` `0.886×`), with an **8-workload geometric mean of `0.973×`** (matched NEON-C ties or edges raw ARM64 overall). Note further that if you drop the 1-to-1 single-accumulator lockstep and add explicit 4× `float64x2_t` FMA accumulators in strict IEEE-754 C, `m_cf` drops to `~1.89 ms` (`~3×` faster than the 1-accumulator ARM64 kernel while keeping `1.87e-14` parity).
- **Raw ARM64 NEON vs `statsmodels`/`numpy`:** Hand-emitted `tsfilter_arm64` delivers **`9.3×–169.4×`** compute speedups over `statsmodels` (`HP`, `BK`, `CF`) and **`1.5×–4.9×`** compute speedups over Apple Accelerate-backed `np.linalg.lstsq` (`Hamilton`). Including full macOS process launch (~3–4 ms), `tsfilter_arm64` beats in-process Python end-to-end on `HP` (`4.8×` monthly, `1.6×` quarterly) and `CF` (`29.6×` monthly, `11.4×` quarterly), while in-process Python finishes faster wall-to-wall on `q_ham` (`0.76` vs `3.14 ms`), `q_bk` (`1.02` vs `3.72 ms`), `m_ham` (`7.84` vs `9.20 ms`), and `m_bk` (`3.44` vs `4.40 ms`).
- **Raw ARM64 NEON vs Compiled C (`tsfilter_c_simd` & auto-vectorized `tsfilter_c`):** On compute latency, `tsfilter_arm64` is essentially tied with `tsfilter_c_simd` on `HP` and `CF` (`1.00×–1.03×`), trails slightly on `BK` (`0.96×–0.98×`), and loses cleanly on `Hamilton` where Clang loop unrolling and instruction scheduling give `tsfilter_c_simd` a **`9.6%–12.9%` compute advantage** (`0.89×–0.91×`). On **end-to-end wall-clock time**, `tsfilter_c_simd` beats `tsfilter_arm64` on **7 of 8** workloads (`q_ham`, `q_bk`, `q_cf`, `m_hp`, `m_ham`, `m_bk`, `m_cf`), and Portable C (`tsfilter_c`, auto-vectorized by `clang -O3 -mcpu=native`) also beats `tsfilter_arm64` on **7 of 8** workloads (`q_hp`, `q_ham`, `q_bk`, `q_cf`, `m_hp`, `m_bk`, `m_cf`).

---

## Raw ARM64 + 128-Bit NEON Disassembly (`otool -tvj dist/tsfilter_arm64`)

Binary footprint: **16,635 bytes total** (`6,608 B` text / `1,652` instructions, `440 B` rodata, **108 NEON `.2d`/`.16b` SIMD opcodes**, `0` external symbols, `0` illegal `.long` words, `0` `xzr`/`wzr` or non-stack `sp` operands):

| Address | Machine Word | Disassembly | Kernel Role |
|---|---|---|---|
| `0x10000169c` | `d4001001` | `svc #0x80` | Direct XNU `SYS_open` (`x16 = #0x5`) trap in `_open_mmap_ro` (alongside `SYS_lseek`/`SYS_mmap`/`SYS_write`/`SYS_munmap`/`SYS_exit`) |
| `0x100001458` | `d53be05c` | `mrs x28, CNTVCT_EL0` | Start of hardware-counter compute timing window |
| `0x100001494` | `d53be001` | `mrs x1, CNTFRQ_EL0` | Hardware counter frequency read for overflow-safe nanosecond scaling |
| `0x100001d50` | `4efdd400` | `fsub.2d v0, v0, v29` | 2-series concurrent exact linear pre-detrending inside HP kernel |
| `0x100001eb0` | `4ee6cc80` | `fmls.2d v0, v4, v6` | 2-series concurrent HP pentadiagonal back-substitution (`- l2[t] * tau[t+2]`) |
| `0x1000020c0` | `6ee1fa10` | `fsqrt.2d v16, v16` | 2-series concurrent column norm in Hamilton 2-pass MGS QR |
| `0x1000020f0` | `4e62cc20` | `fmla.2d v0, v1, v2` | 2-series concurrent inner product `Q[:, m]^T Q[:, j]` in Hamilton QR |
| `0x10000223c` | `6e60fc21` | `fdiv.2d v1, v1, v0` | 2-series reciprocal pivot scaling `1 / R[j, j]` after finiteness & rank guard |
| `0x100002598` | `6e71dca0` | `fmul.2d v0, v5, v17` | 2-series Baxter–King symmetric center-tap product `a[0] * y[t]` |
| `0x1000027d0` | `4ee2cc20` | `fmls.2d v0, v1, v2` | 2-series Christiano–Fitzgerald linear drift removal `y[t] - mu * t` |

---

## Primary-Source FRED Datasets (`data/manifest.json`)

All time series are downloaded from the Federal Reserve Bank of St. Louis (**FRED**), normalized to LF line endings, and SHA-256 pinned in [`data/manifest.json`](data/manifest.json). Specifically, `data/raw/` retains all **33 raw FRED CSVs** for the quarterly panel plus `USREC` (which includes 16 of the 128 monthly series), while the other 112 monthly-only state/national series are pinned via the derived monthly panel CSV ([`data/fred_panel_128_monthly.csv`](data/fred_panel_128_monthly.csv)) alongside their exact FRED IDs and transforms in `data/manifest.json`:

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

## Scope, Limitations & Econometric Caveats (Where We Lose)

1. **Hamilton (2018) Critique, Full-Sample OLS & Endpoint Sensitivity:** Implementing all four filters side by side does not imply methodological equivalence. As Hamilton (2018) demonstrated, applying the two-sided Hodrick–Prescott filter to an $I(1)$ random walk produces spurious cyclical dynamics unrelated to the underlying data-generating process, imposes a fixed smoothing parameter ($\lambda = 1600$) rarely justified by the signal-to-noise ratio, and creates severe **end-of-sample revision bias** (shared by asymmetric Christiano–Fitzgerald) as future observations arrive. Hamilton's regression uses only lagged regressors ($y_{t-h}, \dots, y_{t-h-p+1}$), avoiding two-sided filter weights at the cost of dropping $h + p - 1$ leading observations and exhibiting larger amplitude swings after abrupt structural breaks (visible in the 2022Q2 `+9.56` log-pp post-COVID rebound in Panel A). **Important real-time caveat:** this implementation estimates $\hat{\beta}$ via **full-sample OLS** over the entire sample, so the regression coefficients depend on future observations and historical cycles still revise as new data arrive; strictly zero-revision real-time cycles require recursive/expanding-window or rolling OLS. Baxter–King eliminates asymmetric endpoint distortion only by returning `NaN` for the first and last $K$ periods, making it unusable for real-time end-of-sample monitoring.
2. **Where Compiled C Beats Raw ARM64 (Compute & Wall-Clock):** On `Hamilton` (`q_ham`, `m_ham`), `clang -O3 -mcpu=native` over `<arm_neon.h>` (`baselines/c/tsfilter_c_simd.c`) runs **`9.6%–12.9%` faster** on compute than `dist/tsfilter_arm64` due to instruction scheduling and loop unrolling inside the 2-pass MGS dot/axpy loops (`137.8` vs `155.5 µs` quarterly, `4.66` vs `5.11 ms` monthly), and also edges ARM64 on `BK` (`0.96×–0.98×`) while tying `CF` and `HP` (`1.00×–1.03×`; 8-workload geomean `0.973×`). On **end-to-end wall-clock latency**, `tsfilter_c_simd` beats `dist/tsfilter_arm64` on **7 of 8** workloads and auto-vectorized Portable C (`tsfilter_c`) beats `dist/tsfilter_arm64` on **7 of 8** workloads.
3. **Process Launch Overhead & Python Wall-Clock Wins:** Invoking `dist/tsfilter_arm64` as a separate CLI process incurs ~3–4 ms of macOS spawn + `mmap` + file-write latency. Consequently, in-process Python finishes faster end-to-end on quarterly `BK` (`1.02` vs `3.72 ms`) and `Hamilton` (`0.76` vs `3.14 ms`) **as well as on 128×429 monthly `Hamilton`** (`7.84` vs `9.20 ms`) and **monthly `BK`** (`3.44` vs `4.40 ms`). The native CLI pays off wall-to-wall on `HP` and $O(T^2)$ `CF` panels (both quarterly and monthly).
4. **Complete Finite Series & Overflow Guards:** All four filters require balanced, gap-free, finite FP64 input series (`NaN` / `±Inf` inputs exit `14`; singular/constant Hamilton regressors, extreme-$\lambda$ HP pivot overflows, or extreme-input arithmetic overflows exit `16` consistently across ARM64 and both C ports). For ragged-edge or missing-observation state-space smoothing, see [`kalman-silicon`](https://github.com/deluair/kalman-silicon).
5. **Hardware Timers, Mach-O Loader & Platform Scope:** Native compute latency is measured via Apple Silicon `CNTVCT_EL0` scaled by each binary's own `CNTFRQ_EL0` (`24 MHz` / ~41.7 ns tick for `dist/tsfilter_arm64` under macOS 14.0 SDK `LC_BUILD_VERSION`; `1 GHz` / 1 ns tick for Clang C baselines under the host macOS SDK), using overflow-safe integer arithmetic; Python uses `time.perf_counter_ns()`. The binary declares `/usr/lib/libSystem.B.dylib` in `LC_LOAD_DYLIB` per macOS `dyld` convention while resolving zero external symbols (`nm -u` is empty), and targets macOS ARM64 (Apple Silicon M1–M5) exclusively.

---

## Reproducibility & Local 6-Gate Verification

```bash
# Run all 6 mandatory local verification gates ($0 CI spend):
#   1. Read-only LF + SHA-256 manifest verification across all FRED datasets
#   2. Build dist/tsfilter_arm64 + Portable C (-O3 -mcpu=native) + Fair NEON-C (-O3 -mcpu=native, strict IEEE-754)
#   3. Binary hygiene, codesign, nm -u, NEON opcodes, full reg-31 scan & privacy scan
#   4. Parity tests vs StataNow 19.5 SE receipt, statsmodels (all 32Q + all 128M), live 5-rep Fair-C timing & safety tests
#   5. Ruff static lint across silicon/, scripts/, tests/
#   6. Zero-spend local CI guard (0 hosted GitHub Actions workflows)
./scripts/verify.sh

# Live-refresh all 145 primary-source FRED series from St. Louis Fed (optional):
# (Adding --local rebuilds only the quarterly panel & USREC CSVs from the 33 retained data/raw/ files,
# keeping the pinned 128-series derived monthly panel intact.)
python3 scripts/fetch_fred_data.py

# Re-run interleaved 4-engine benchmarks and regenerate assets/tsfilter_benchmark.png:
uv run --with statsmodels --with numpy --with pandas --with matplotlib \
  python3 scripts/benchmark_and_plot.py

# Re-run live StataNow 19.5 SE oracle from the repository root (requires Stata):
stata-se -b do baselines/stata/verify_tsfilter.do
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (tsfilter-silicon, Live Apple M5 Max Fair-C Re-Audit):** **Parity (`0.973×` 8-workload geomean; `1.034×` max on `q_hp`, `1.016×` on `m_hp`, `0.886×–0.913×` on Hamilton) — Rust / C with explicit NEON intrinsics (`-O3 -mcpu=native`, strict IEEE-754) is strictly more pragmatic.** Against an honestly matched `<arm_neon.h>` C baseline with zero hidden handicap, raw ARM64 machine code ties NEON-C within `3.4%` on `HP`/`CF` (`27.6` vs `28.5 µs` quarterly HP; `174.9` vs `177.6 µs` monthly HP) and trails NEON-C on `BK` (`0.96×–0.98×`) and `Hamilton` (`0.89×–0.91×`), while NEON-C wins **7 of 8** workloads end-to-end wall-clock. Pure raw ARM64+NEON earns a `16,635 B` zero-import standalone binary, while Rust/C + NEON intrinsics matches or beats its throughput with compile-time memory safety, `x86_64`/Linux portability, and trivial multi-threading.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched Fair NEON-C / LLVM (`-O3 -mcpu=native`) | Portable C (`-O3 -mcpu=native`, auto-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Quarterly HP (`32×263`, max ratio)** | **`0.0276 ms`** (`1.00×`) | `0.0285 ms` (**`1.034×`**) | `0.0388 ms` (`1.41×`) | `4.672 ms` (`169.4×` vs `statsmodels`) |
| **Monthly HP (`128×429`)** | **`0.1749 ms`** (`1.00×`) | `0.1776 ms` (**`1.016×`**) | `0.2420 ms` (`1.38×`) | `21.584 ms` (`123.4×` vs `statsmodels`) |
| **All-8 Geomean (HP, Hamilton, BK, CF)** | `1.00×` | **`0.973×`** (`0.886×–1.034×`; LLVM wins Hamilton/BK) | `1.16×` (`0.97×–1.41×`) | `1.5×–169.4×` (`statsmodels` / `numpy`) |
| **Binary Footprint & Imports** | **`16,635 B`**, `108` `.2d`/`.16b` (`192` NEON/Q) ops, **`0` libc/libm imports** | `33,936 B` (`clang`/LLVM; same backend as `rustc`) | `33,928 B` (`clang`/LLVM; `libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT License — see [`LICENSE`](LICENSE).
