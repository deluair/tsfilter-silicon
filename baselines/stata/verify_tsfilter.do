/* StataNow 19.5 SE independent oracle for tsfilter-silicon.
 *
 * Runs native Stata `tsfilter hp`, `tsfilter bk`, `tsfilter cf` (both drift-removed
 * and driftless), and Hamilton (2018) OLS (`regress y L8.y L9.y L10.y L11.y`) in
 * full IEEE-754 double precision (`set type double`) on four primary-source FRED
 * quarterly series from `data/fred_macro_quarterly.csv` (1960Q1-2025Q3, T=263):
 *   - GDPC1    (log Real GDP)
 *   - INDPRO   (log Industrial Production)
 *   - UNRATE   (Unemployment Rate, %)
 *   - FEDFUNDS (Federal Funds Effective Rate, %)
 *
 * Run from the repository root:
 *   stata-se -b do baselines/stata/verify_tsfilter.do
 */

version 19.5
clear all
set more off
set type double

import delimited using "data/fred_macro_quarterly.csv", clear varnames(1)
gen long t = _n
tsset t

local vars "gdpc1 indpro unrate fedfunds"
local outvars "t date"

foreach v of local vars {
    tsfilter hp double `v'_hp_c = `v', smooth(1600) trend(double `v'_hp_t)
    tsfilter bk double `v'_bk_c = `v', minperiod(6) maxperiod(32) smaorder(12) trend(double `v'_bk_t)
    tsfilter cf double `v'_cfd_c = `v', minperiod(6) maxperiod(32) drift trend(double `v'_cfd_t)
    tsfilter cf double `v'_cfn_c = `v', minperiod(6) maxperiod(32) trend(double `v'_cfn_t)

    quietly regress `v' L8.`v' L9.`v' L10.`v' L11.`v'
    predict double `v'_ham_t if e(sample), xb
    predict double `v'_ham_c if e(sample), resid

    local vcols "`v'_hp_c `v'_hp_t `v'_bk_c `v'_bk_t `v'_cfd_c `v'_cfd_t `v'_cfn_c `v'_cfn_t `v'_ham_c `v'_ham_t"
    format `vcols' %24.16g
    local outvars "`outvars' `vcols'"
}

export delimited `outvars' using "baselines/stata/stata_tsfilter_oracle.csv", replace
display "STATA_VERSION=" c(stata_version)
display "STATA_OBS=" _N
