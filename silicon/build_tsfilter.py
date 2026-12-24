#!/usr/bin/env python3
"""Raw ARM64 + 128-bit NEON FP64 machine-code emitter for `dist/tsfilter_arm64`.

Zero compiler, zero assembler, zero linker, zero libc calls, zero libm calls.
Emits a standalone ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly
from Python implementing four canonical econometric time-series filters across
multi-series batches (processing 2 series concurrently in 128-bit NEON `v*.2d`):

  0. Hodrick-Prescott (1997) O(T) Pentadiagonal Band-LDL^T Solver
  1. Hamilton (2018) Regression Filter via 2-Pass Iterated MGS QR OLS
  2. Baxter-King (1999) Symmetric Fixed-Length Band-Pass Filter
  3. Christiano-Fitzgerald (2003) Asymmetric Full-Sample Random-Walk Band-Pass Filter

Usage:
  ./dist/tsfilter_arm64 <input.bin> <output.bin>
"""

from __future__ import annotations

import decimal
import math
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_MUNMAP,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

TSFILT_MAGIC = 0x3130544C49465354  # b"TSFILT01" little-endian

# Exit codes:
#   0  = success
#   1  = invalid CLI argument count (requires argc == 3)
#   2  = input open/lseek/size/mmap failure
#   4  = output open failure
#   5  = output write failure
#   6  = anonymous scratch/output mmap failure
#   10 = invalid TSFILT01 header magic
#   11 = unsupported filter_type (> 3)
#   12 = N or T out of bounds (1 <= N <= 65536, 4 <= T <= 65536)
#   13 = input file truncated (< 64 + N * T * 8 bytes)
#   14 = non-finite (NaN / Inf) input series value
#   15 = invalid filter parameters (lambda, p_low, p_high, K, h, p, drift, or T constraint)
#   16 = numerical singularity (non-positive HP pivot or rank-deficient Hamilton regressors)


def _cody_waite_pio2() -> tuple[float, float, float]:
    """Compute exact 3-part IEEE-754 Cody-Waite split of pi/2 with 24+ trailing zero bits in hi/mid."""
    ctx = decimal.localcontext()
    with ctx as c:
        c.prec = 80
        # Compute pi via Chudnovsky / Machin to 80 digits
        one = decimal.Decimal(1)
        def atan_recip(n: int) -> decimal.Decimal:
            inv = one / decimal.Decimal(n)
            inv2 = inv * inv
            term = inv
            total = term
            k = 1
            while term != 0:
                term = -term * inv2
                add = term / decimal.Decimal(2 * k + 1)
                if add == 0:
                    break
                total += add
                k += 1
            return total

        pi_dec = 4 * (4 * atan_recip(5) - atan_recip(239))
        pio2 = pi_dec / 2

        # Round hi to 29 significant bits (so k * hi is exact for |k| < 2^24)
        hi_f = float(pio2)
        import struct
        hi_bits = struct.unpack("<Q", struct.pack("<d", hi_f))[0]
        hi_bits &= ~((1 << 24) - 1)
        hi = struct.unpack("<d", struct.pack("<Q", hi_bits))[0]

        rem1 = pio2 - decimal.Decimal.from_float(hi)
        mid_f = float(rem1)
        mid_bits = struct.unpack("<Q", struct.pack("<d", mid_f))[0]
        mid_bits &= ~((1 << 24) - 1)
        mid = struct.unpack("<d", struct.pack("<Q", mid_bits))[0]

        rem2 = rem1 - decimal.Decimal.from_float(mid)
        lo = float(rem2)
        return hi, mid, lo


def emit_sin_f64_subroutine(asm: Arm64Asm, fn_label: str = "_sin_f64") -> None:
    """Emit zero-libm FP64 sin(d0) -> d0 via 3-term Cody-Waite reduction + degree-15/16 Taylor.

    Measured over |x| <= 1e6: <= 1.6e-16 max abs error (~2.1 ULP random, ~13.1 ULP near zeros).
    Preserves x0-x8, x19-x28, d8-d31, FP, LR. Clobbers x9, d0-d6.
    """
    pio2_hi, pio2_mid, pio2_lo = _cody_waite_pio2()
    asm.add_f64_const(f"{fn_label}_inv_pio2", 2.0 / math.pi)
    asm.add_f64_const(f"{fn_label}_pio2_hi", pio2_hi)
    asm.add_f64_const(f"{fn_label}_pio2_mid", pio2_mid)
    asm.add_f64_const(f"{fn_label}_pio2_lo", pio2_lo)
    asm.add_f64_const(f"{fn_label}_one", 1.0)

    # Sin odd coefficients on [-pi/4, pi/4]: c3..c15 = (-1)^m / (2m+1)!
    for m, name in [(1, "s3"), (2, "s5"), (3, "s7"), (4, "s9"), (5, "s11"), (6, "s13"), (7, "s15")]:
        val = ((-1) ** m) / math.factorial(2 * m + 1)
        asm.add_f64_const(f"{fn_label}_{name}", val)
    # Cos even coefficients on [-pi/4, pi/4]: c2..c16 = (-1)^m / (2m)!
    for m, name in [(1, "c2"), (2, "c4"), (3, "c6"), (4, "c8"), (5, "c10"), (6, "c12"), (7, "c14"), (8, "c16")]:
        val = ((-1) ** m) / math.factorial(2 * m)
        asm.add_f64_const(f"{fn_label}_{name}", val)

    cos_branch = f"{fn_label}_cos"
    sign_check = f"{fn_label}_sign"
    done_lbl = f"{fn_label}_done"

    asm.label(fn_label)
    # k = round_nearest_even(x * (2/pi))
    asm.ldr_d_lit(1, f"{fn_label}_inv_pio2")
    asm.fmul_d(1, 0, 1)
    asm.fcvtns_x_d(9, 1)  # x9 = k (signed quadrant index)
    asm.scvtf_d_x(1, 9)  # d1 = (double)k

    # 3-term Cody-Waite reduction: r = ((x - k*hi) - k*mid) - k*lo
    asm.ldr_d_lit(2, f"{fn_label}_pio2_hi")
    asm.fmsub_d(0, 1, 2, 0)
    asm.ldr_d_lit(2, f"{fn_label}_pio2_mid")
    asm.fmsub_d(0, 1, 2, 0)
    asm.ldr_d_lit(2, f"{fn_label}_pio2_lo")
    asm.fmsub_d(0, 1, 2, 0)

    # d2 = r^2
    asm.fmul_d(2, 0, 0)

    # Quadrant parity: odd -> cos(r), even -> sin(r)
    asm.tbnz(9, 0, cos_branch)

    # sin(r) = r + r * r^2 * (s3 + r^2*(s5 + ...))
    asm.ldr_d_lit(3, f"{fn_label}_s15")
    for name in ("s13", "s11", "s9", "s7", "s5", "s3"):
        asm.ldr_d_lit(4, f"{fn_label}_{name}")
        asm.fmadd_d(3, 3, 2, 4)
    asm.fmul_d(3, 3, 2)  # r^2 * P(r^2)
    asm.fmadd_d(0, 0, 3, 0)  # r + r * (r^2 * P(r^2))
    asm.b(sign_check)

    asm.label(cos_branch)
    # cos(r) = 1 + r^2 * (c2 + r^2*(c4 + ...))
    asm.ldr_d_lit(3, f"{fn_label}_c16")
    for name in ("c14", "c12", "c10", "c8", "c6", "c4", "c2"):
        asm.ldr_d_lit(4, f"{fn_label}_{name}")
        asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, f"{fn_label}_one")
    asm.fmadd_d(0, 3, 2, 4)

    asm.label(sign_check)
    # Quadrants 2 and 3 (bit 1 of k set) negate the result
    asm.tbz(9, 1, done_lbl)
    asm.fneg_d(0, 0)
    asm.label(done_lbl)
    asm.ret()


def emit_pack_pair_subroutine(asm: Arm64Asm, fn_label: str = "_pack_pair") -> None:
    """Pack two FP64 series y0[0..T-1], y1[0..T-1] into 128-bit NEON vector array dst[0..T-1].

    Input: x0 = y0_ptr, x1 = y1_ptr, x2 = dst_vec_ptr, x3 = T
    Clobbers: x0-x3, x9-x10.
    """
    loop = f"{fn_label}_loop"
    done = f"{fn_label}_done"
    asm.label(fn_label)
    asm.cbz(3, done)
    asm.label(loop)
    asm.ldr(9, 0, 0)
    asm.add_imm(0, 0, 8)
    asm.ldr(10, 1, 0)
    asm.add_imm(1, 1, 8)
    asm.stp_post(9, 10, 2, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", loop)
    asm.label(done)
    asm.ret()


def emit_unpack_pair_subroutine(asm: Arm64Asm, fn_label: str = "_unpack_pair") -> None:
    """Unpack 128-bit NEON vector array src[0..T-1] into dst0[0..T-1] and optionally dst1[0..T-1].

    Input: x0 = src_vec_ptr, x1 = dst0_ptr, x2 = dst1_ptr, x3 = T, x4 = has_second (0 or 1)
    Clobbers: x0-x3, x9-x10.
    """
    loop2 = f"{fn_label}_loop2"
    loop1 = f"{fn_label}_loop1"
    done = f"{fn_label}_done"
    asm.label(fn_label)
    asm.cbz(3, done)
    asm.cbz(4, loop1)

    asm.label(loop2)
    asm.ldp_post(9, 10, 0, 16)
    asm.str(9, 1, 0)
    asm.add_imm(1, 1, 8)
    asm.str(10, 2, 0)
    asm.add_imm(2, 2, 8)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", loop2)
    asm.ret()

    asm.label(loop1)
    asm.ldr(9, 0, 0)
    asm.add_imm(0, 0, 16)
    asm.str(9, 1, 0)
    asm.add_imm(1, 1, 8)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", loop1)
    asm.label(done)
    asm.ret()


def emit_hp_kernel(asm: Arm64Asm, fn_label: str = "_run_hp") -> None:
    """Emit Hodrick-Prescott O(T) Pentadiagonal Band-LDL^T kernel (2 series/step in NEON v*.2d).

    Inputs (callee-saved globals set by main):
      x19 = Y_base (N * T doubles)
      x20 = out_cycle_base (N * T doubles)
      x21 = out_trend_base (N * T doubles)
      x22 = scratch_base
      x23 = N
      x24 = T
      d16 = lambda (>= 0.0, finite)

    Scratchpad layout starting at x22:
      pack_y: T * 16 B   [0 .. 16*T)
      pack_c: T * 16 B   [16*T .. 32*T)  (also holds z during forward solve)
      pack_t: T * 16 B   [32*T .. 48*T)
      d_arr:  T * 8 B    [48*T .. 56*T)
      r_arr:  T * 8 B    [56*T .. 64*T)
      l1_arr: T * 8 B    [64*T .. 72*T)
      l2_arr: T * 8 B    [72*T .. 80*T)
    """
    asm.add_f64_const(f"{fn_label}_one", 1.0)
    asm.add_f64_const(f"{fn_label}_five", 5.0)
    asm.add_f64_const(f"{fn_label}_six", 6.0)
    asm.add_f64_const(f"{fn_label}_neg2", -2.0)
    asm.add_f64_const(f"{fn_label}_neg4", -4.0)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)

    pair_done = f"{fn_label}_pair_done"

    # Special-case exact HP identity lambda == 0.0 -> trend = y, cycle = 0.0 (zero detrending cancellation!)
    asm.fcmp_d_zero(16)
    asm.b_cond("ne", f"{fn_label}_lam_pos")
    asm.mul(3, 23, 24)  # N * T (>= 4)
    asm.mov(0, 19)  # Y_base
    asm.mov(1, 20)  # out_cycle_base
    asm.mov(2, 21)  # out_trend_base
    asm.movz(4, 0)  # IEEE-754 +0.0
    asm.label(f"{fn_label}_lam0_loop")
    asm.ldr(5, 0, 0)
    asm.add_imm(0, 0, 8)
    asm.str(4, 1, 0)
    asm.add_imm(1, 1, 8)
    asm.str(5, 2, 0)
    asm.add_imm(2, 2, 8)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", f"{fn_label}_lam0_loop")
    asm.b(pair_done)
    asm.label(f"{fn_label}_lam_pos")

    # Compute scratch pointers:
    # x25 = d_arr, x26 = r_arr, x27 = l1_arr, x28 = l2_arr
    # Also pack_y = x22, pack_c = x22 + 16*T, pack_t = x22 + 32*T
    asm.lsl_imm(9, 24, 4)  # x9 = 16*T
    asm.add(10, 9, 9, shift_lsl=1)  # x10 = 48*T
    asm.add(25, 22, 10)  # x25 = d_arr
    asm.lsl_imm(11, 24, 3)  # x11 = 8*T
    asm.add(26, 25, 11)  # x26 = r_arr
    asm.add(27, 26, 11)  # x27 = l1_arr
    asm.add(28, 27, 11)  # x28 = l2_arr

    # Precompute scalar constants in d8..d15 (caller-safe or saved? d8-d15 are callee-saved,
    # we don't call external functions; main doesn't hold live values in d8-d15 except d16=lam).
    # Keep d17=1+lam, d18=1+5*lam, d19=1+6*lam, d20=-2*lam, d21=-4*lam, d22=1.0
    asm.ldr_d_lit(22, f"{fn_label}_one")
    asm.fadd_d(17, 22, 16)  # 1 + lam
    asm.ldr_d_lit(0, f"{fn_label}_five")
    asm.fmadd_d(18, 0, 16, 22)  # 1 + 5*lam
    asm.ldr_d_lit(0, f"{fn_label}_six")
    asm.fmadd_d(19, 0, 16, 22)  # 1 + 6*lam
    asm.ldr_d_lit(0, f"{fn_label}_neg2")
    asm.fmul_d(20, 0, 16)  # -2*lam
    asm.ldr_d_lit(0, f"{fn_label}_neg4")
    asm.fmul_d(21, 0, 16)  # -4*lam

    # ---- Stage 1: One-time O(T) Pentadiagonal Band-LDL^T Factorization ----
    # t in x0 = 0 .. T-1; x1 = T-1, x2 = T-2, x3 = T-3
    asm.sub_imm(1, 24, 1)  # T-1
    asm.sub_imm(2, 24, 2)  # T-2
    asm.sub_imm(3, 24, 3)  # T-3
    asm.movz(0, 0)  # t = 0

    fac_loop = f"{fn_label}_fac_loop"
    a0_edge = f"{fn_label}_a0_edge"
    a0_sub1 = f"{fn_label}_a0_sub1"
    a0_done = f"{fn_label}_a0_done"
    no_tm1 = f"{fn_label}_no_tm1"
    no_tm2 = f"{fn_label}_no_tm2"
    piv_ok = f"{fn_label}_piv_ok"
    skip_l1 = f"{fn_label}_skip_l1"
    a1_edge = f"{fn_label}_a1_edge"
    a1_done = f"{fn_label}_a1_done"
    no_l1_sub = f"{fn_label}_no_l1_sub"
    skip_l2 = f"{fn_label}_skip_l2"

    asm.label(fac_loop)
    # Determine a0(t) in d0
    asm.cbz(0, a0_edge)
    asm.cmp(0, 1)
    asm.b_cond("eq", a0_edge)
    asm.cmp_imm(0, 1)
    asm.b_cond("eq", a0_sub1)
    asm.cmp(0, 2)
    asm.b_cond("eq", a0_sub1)
    asm.fmov_d(0, 19)  # 1 + 6*lam
    asm.b(a0_done)
    asm.label(a0_edge)
    asm.fmov_d(0, 17)  # 1 + lam
    asm.b(a0_done)
    asm.label(a0_sub1)
    asm.fmov_d(0, 18)  # 1 + 5*lam
    asm.label(a0_done)

    # If t >= 1: s0 -= d[t-1] * l1[t-1]^2
    asm.cbz(0, no_tm1)
    asm.sub_imm(4, 0, 1)
    asm.ldr_d_reg_lsl3(1, 25, 4)  # d[t-1]
    asm.ldr_d_reg_lsl3(2, 27, 4)  # l1[t-1]
    asm.fmul_d(3, 2, 2)  # l1[t-1]^2
    asm.fmsub_d(0, 1, 3, 0)  # s0 -= d[t-1] * l1[t-1]^2
    asm.label(no_tm1)

    # If t >= 2: s0 -= d[t-2] * l2[t-2]^2
    asm.cmp_imm(0, 2)
    asm.b_cond("lo", no_tm2)
    asm.sub_imm(4, 0, 2)
    asm.ldr_d_reg_lsl3(1, 25, 4)  # d[t-2]
    asm.ldr_d_reg_lsl3(2, 28, 4)  # l2[t-2]
    asm.fmul_d(3, 2, 2)
    asm.fmsub_d(0, 1, 3, 0)
    asm.label(no_tm2)

    # Singularity & overflow guard: d[t] must be > 0.0 and finite (rejects NaN, <=0, +Inf)
    asm.fmov_x_d(6, 0)
    asm.ubfx(6, 6, 52, 11)
    asm.cmp_imm(6, 2047)
    asm.b_cond("ne", f"{fn_label}_piv_fin")
    emit_exit(asm, 16)
    asm.label(f"{fn_label}_piv_fin")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", piv_ok)
    emit_exit(asm, 16)
    asm.label(piv_ok)

    # Store d[t] = s0, r[t] = 1.0 / s0
    asm.str_d_reg_lsl3(0, 25, 0)
    asm.fdiv_d(5, 22, 0)  # d5 = r[t] = 1.0 / d[t]
    asm.str_d_reg_lsl3(5, 26, 0)

    # If t <= T-2: compute l1[t]
    asm.cmp(0, 2)
    asm.b_cond("hi", skip_l1)
    asm.cbz(0, a1_edge)
    asm.cmp(0, 2)
    asm.b_cond("eq", a1_edge)
    asm.fmov_d(0, 21)  # -4*lam
    asm.b(a1_done)
    asm.label(a1_edge)
    asm.fmov_d(0, 20)  # -2*lam
    asm.label(a1_done)

    asm.cbz(0, no_l1_sub)
    asm.sub_imm(4, 0, 1)
    asm.ldr_d_reg_lsl3(1, 25, 4)  # d[t-1]
    asm.ldr_d_reg_lsl3(2, 27, 4)  # l1[t-1]
    asm.ldr_d_reg_lsl3(3, 28, 4)  # l2[t-1]
    asm.fmul_d(2, 2, 3)  # l1[t-1] * l2[t-1]
    asm.fmsub_d(0, 1, 2, 0)  # s1 -= d[t-1]*l1[t-1]*l2[t-1]
    asm.label(no_l1_sub)
    asm.fmul_d(0, 0, 5)  # l1[t] = s1 * r[t]
    asm.fmov_x_d(6, 0)
    asm.ubfx(6, 6, 52, 11)
    asm.cmp_imm(6, 2047)
    asm.b_cond("ne", f"{fn_label}_l1_fin")
    emit_exit(asm, 16)
    asm.label(f"{fn_label}_l1_fin")
    asm.str_d_reg_lsl3(0, 27, 0)
    asm.label(skip_l1)

    # If t <= T-3: l2[t] = lam * r[t]
    asm.cmp(0, 3)
    asm.b_cond("hi", skip_l2)
    asm.fmul_d(0, 16, 5)
    asm.fmov_x_d(6, 0)
    asm.ubfx(6, 6, 52, 11)
    asm.cmp_imm(6, 2047)
    asm.b_cond("ne", f"{fn_label}_l2_fin")
    emit_exit(asm, 16)
    asm.label(f"{fn_label}_l2_fin")
    asm.str_d_reg_lsl3(0, 28, 0)
    asm.label(skip_l2)

    asm.add_imm(0, 0, 1)
    asm.cmp(0, 24)
    asm.b_cond("lo", fac_loop)

    # ---- Stage 2: 2-Series Concurrent NEON Forward + Backward Solve ----
    # s = x12 = 0, 2, 4, ... < N
    # Save x12 on stack around calls? Even better: _pack_pair / _unpack_pair only clobber x0-x3, x9-x10!
    # So x12, x13, x14, x15 are preserved across _pack_pair / _unpack_pair!
    asm.movz(12, 0)  # s = 0
    asm.lsl_imm(13, 24, 3)  # x13 = stride_bytes = T * 8
    asm.lsl_imm(14, 24, 4)  # x14 = 16 * T
    asm.add(15, 22, 14)  # x15 = pack_c (= z buffer)
    # pack_t = x15 + x14 (computed into x25 since d_arr is no longer needed!)
    asm.add(25, 15, 14)  # x25 = pack_t

    pair_loop = f"{fn_label}_pair_loop"
    has_two = f"{fn_label}_has_two"
    pack_ready = f"{fn_label}_pack_ready"
    fwd_loop = f"{fn_label}_fwd_loop"
    bwd_loop = f"{fn_label}_bwd_loop"

    asm.label(pair_loop)
    asm.cmp(12, 23)
    asm.b_cond("hs", pair_done)

    # Compute y0_ptr = x19 + s*T*8; check if s+1 < N
    asm.mul(5, 12, 13)  # byte offset for series s
    asm.add(0, 19, 5)  # y0_ptr
    asm.add_imm(6, 12, 1)
    asm.cmp(6, 23)
    asm.b_cond("lo", has_two)
    asm.mov(1, 0)  # duplicate y0 for final odd series
    asm.movz(7, 0)  # has_second = 0 (kept in x7)
    asm.b(pack_ready)
    asm.label(has_two)
    asm.add(1, 0, 13)  # y1_ptr
    asm.movz(7, 1)  # has_second = 1
    asm.label(pack_ready)

    asm.mov(2, 22)  # pack_y
    asm.mov(3, 24)  # T
    asm.bl("_pack_pair")

    # Exact linear pre-detrending (since D_2 * (y0 + mu*t) == 0 identically):
    # v26 = y[0], v27 = mu = (y[T-1] - y[0]) / (T - 1), pack_y[t] <- y[t] - (y[0] + mu*t)
    asm.sub_imm(4, 24, 1)  # T - 1
    asm.lsl_imm(8, 4, 4)  # 16*(T - 1)
    asm.ldr_q(26, 22, 0)  # v26 = y[0]
    asm.add(0, 22, 8)
    asm.ldr_q(27, 0, 0)  # y[T-1]
    asm.fsub_2d(27, 27, 26)  # y[T-1] - y[0]
    asm.ucvtf_d_x(2, 4)  # (double)(T - 1)
    asm.fdiv_d(2, 22, 2)  # 1.0 / (T - 1)  (d22 == 1.0)
    asm.dup_2d_elem0(2, 2)
    asm.fmul_2d(27, 27, 2)  # v27 = mu
    asm.eor_v16b(28, 28, 28)  # v28 = t_vec = 0.0 (exact integer counter)
    asm.dup_2d_elem0(30, 22)  # v30 = [1.0, 1.0] (d22 == 1.0)
    asm.mov(0, 22)  # ptr_y
    asm.mov(1, 24)  # count = T
    det_loop = f"{fn_label}_det_loop"
    asm.label(det_loop)
    asm.ldr_q(0, 0, 0)
    asm.orr_v16b(29, 26, 26)
    asm.fmla_2d(29, 27, 28)  # ell(t) = y[0] + mu * t (exact t, single FMA)
    asm.fsub_2d(0, 0, 29)  # yd[t] = y[t] - ell(t)
    asm.str_q_post(0, 0, 16)
    asm.fadd_2d(28, 28, 30)  # t_vec += 1.0
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", det_loop)

    # Forward substitution L z = yd (z stored into x15 = pack_c)
    # t = 0: z[0] = y[0], v6 = z[0] (zm2)
    asm.ldr_q(6, 22, 0)
    asm.str_q(6, 15, 0)
    # t = 1: z[1] = y[1] - l1[0] * z[0], v7 = z[1] (zm1)
    asm.ldr_q(7, 22, 16)
    asm.ldr_d(2, 27, 0)  # l1[0]
    asm.dup_2d_elem0(2, 2)
    asm.fmls_2d(7, 2, 6)
    asm.str_q(7, 15, 16)

    # Loop t = 2 .. T-1 using pointer increments
    asm.add_imm(0, 22, 32)  # ptr_y = &pack_y[2]
    asm.add_imm(1, 15, 32)  # ptr_z = &z[2]
    asm.add_imm(2, 27, 8)  # ptr_l1 = &l1[1]
    asm.mov(3, 28)  # ptr_l2 = &l2[0]
    asm.sub_imm(4, 24, 2)  # count = T - 2

    asm.label(fwd_loop)
    asm.ldr_q_post(0, 0, 16)  # y[t]
    asm.ldr_d_post(2, 2, 8)  # l1[t-1]
    asm.ldr_d_post(3, 3, 8)  # l2[t-2]
    asm.dup_2d_elem0(2, 2)
    asm.dup_2d_elem0(3, 3)
    asm.fmls_2d(0, 2, 7)  # y[t] -= l1[t-1] * z[t-1]
    asm.fmls_2d(0, 3, 6)  # y[t] -= l2[t-2] * z[t-2]
    asm.str_q_post(0, 1, 16)  # z[t]
    asm.orr_v16b(6, 7, 7)  # zm2 = zm1
    asm.orr_v16b(7, 0, 0)  # zm1 = z[t]
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", fwd_loop)

    # Backward substitution L^T tau_d = r * z, fused with c = yd - tau_d and tau = tau_d + ell(t)
    # t = T-1: v28 = t_vec = (double)(T - 1), stepping v28 -= [1.0, 1.0] (exact integer!)
    asm.sub_imm(4, 24, 1)  # T-1
    asm.lsl_imm(8, 4, 4)  # 16*(T-1)
    asm.lsl_imm(9, 4, 3)  # 8*(T-1)
    asm.ucvtf_d_x(28, 4)
    asm.dup_2d_elem0(28, 28)  # v28 = (T - 1)
    # tau_d[T-1] = z[T-1] * r[T-1], keep in v6 (tp2)
    asm.add(0, 15, 8)  # &z[T-1]
    asm.ldr_q(6, 0, 0)
    asm.add(1, 26, 9)  # &r[T-1]
    asm.ldr_d(2, 1, 0)
    asm.dup_2d_elem0(2, 2)
    asm.fmul_2d(6, 6, 2)
    asm.add(2, 25, 8)  # &pack_t[T-1]
    asm.orr_v16b(29, 26, 26)
    asm.fmla_2d(29, 27, 28)  # ell(T-1)
    asm.fadd_2d(29, 6, 29)  # tau[T-1] = tau_d[T-1] + ell(T-1)
    asm.str_q(29, 2, 0)
    asm.add(3, 22, 8)  # &pack_y[T-1]
    asm.ldr_q(5, 3, 0)
    asm.fsub_2d(5, 5, 6)  # c[T-1] = yd[T-1] - tau_d[T-1]
    asm.str_q(5, 0, 0)  # overwrite z[T-1] with c[T-1] (pack_c == z!)
    asm.fsub_2d(28, 28, 30)  # t_vec = T - 2

    # t = T-2:
    asm.sub_imm(0, 0, 16)  # &z[T-2]
    asm.sub_imm(1, 1, 8)  # &r[T-2]
    asm.sub_imm(2, 2, 16)  # &pack_t[T-2]
    asm.sub_imm(3, 3, 16)  # &pack_y[T-2]
    asm.ldr_q(7, 0, 0)  # z[T-2]
    asm.ldr_d(10, 1, 0)  # r[T-2]
    asm.dup_2d_elem0(10, 10)
    asm.fmul_2d(7, 7, 10)
    asm.sub_imm(10, 9, 8)  # 8*(T-2)
    asm.add(11, 27, 10)  # &l1[T-2]
    asm.ldr_d(11, 11, 0)
    asm.dup_2d_elem0(11, 11)
    asm.fmls_2d(7, 11, 6)  # tau_d[T-2] = z[T-2]*r[T-2] - l1[T-2]*tau_d[T-1]
    asm.orr_v16b(29, 26, 26)
    asm.fmla_2d(29, 27, 28)  # ell(T-2)
    asm.fadd_2d(29, 7, 29)
    asm.str_q(29, 2, 0)
    asm.ldr_q(5, 3, 0)
    asm.fsub_2d(5, 5, 7)
    asm.str_q(5, 0, 0)
    asm.fsub_2d(28, 28, 30)  # t_vec = T - 3

    # Loop t = T-3 down to 0
    # x0 = &z[T-3], x1 = &r[T-3], x2 = &pack_t[T-3], x3 = &pack_y[T-3],
    # x8 = &l1[T-3], x9 = &l2[T-3], x4 = T-2 (count)
    asm.sub_imm(0, 0, 16)
    asm.sub_imm(1, 1, 8)
    asm.sub_imm(2, 2, 16)
    asm.sub_imm(3, 3, 16)
    asm.sub_imm(10, 10, 8)  # 8*(T-3)
    asm.add(8, 27, 10)  # &l1[T-3]
    asm.add(9, 28, 10)  # &l2[T-3]
    asm.sub_imm(4, 24, 2)  # count = T - 2

    asm.label(bwd_loop)
    asm.ldr_q(0, 0, 0)  # z[t]
    asm.ldr_d(2, 1, 0)  # r[t]
    asm.ldr_d(3, 8, 0)  # l1[t]
    asm.ldr_d(4, 9, 0)  # l2[t]
    asm.dup_2d_elem0(2, 2)
    asm.dup_2d_elem0(3, 3)
    asm.dup_2d_elem0(4, 4)
    asm.fmul_2d(0, 0, 2)  # z[t]*r[t]
    asm.fmls_2d(0, 3, 7)  # -= l1[t]*tau_d[t+1]
    asm.fmls_2d(0, 4, 6)  # -= l2[t]*tau_d[t+2]
    asm.orr_v16b(29, 26, 26)
    asm.fmla_2d(29, 27, 28)  # ell(t)
    asm.fadd_2d(29, 0, 29)  # tau[t] = tau_d[t] + ell(t)
    asm.str_q(29, 2, 0)  # tau[t]
    asm.ldr_q(5, 3, 0)  # yd[t]
    asm.fsub_2d(5, 5, 0)  # c[t] = yd[t] - tau_d[t]
    asm.str_q(5, 0, 0)  # store c[t] into pack_c[t]
    asm.fsub_2d(28, 28, 30)  # t_vec -= 1.0
    asm.orr_v16b(6, 7, 7)  # tp2 = tp1
    asm.orr_v16b(7, 0, 0)  # tp1 = tau_d[t]
    asm.sub_imm(0, 0, 16)
    asm.sub_imm(1, 1, 8)
    asm.sub_imm(2, 2, 16)
    asm.sub_imm(3, 3, 16)
    asm.sub_imm(8, 8, 8)
    asm.sub_imm(9, 9, 8)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", bwd_loop)

    # Unpack pack_c -> out_cycle, pack_t -> out_trend
    asm.mul(5, 12, 13)  # byte offset s*T*8
    asm.mov(0, 15)  # pack_c
    asm.add(1, 20, 5)  # out_cycle[s]
    asm.add(2, 1, 13)  # out_cycle[s+1]
    asm.mov(3, 24)
    asm.mov(4, 7)  # has_second
    asm.bl("_unpack_pair")

    asm.mul(5, 12, 13)
    asm.mov(0, 25)  # pack_t
    asm.add(1, 21, 5)  # out_trend[s]
    asm.add(2, 1, 13)  # out_trend[s+1]
    asm.mov(3, 24)
    asm.mov(4, 7)
    asm.bl("_unpack_pair")

    asm.add_imm(12, 12, 2)
    asm.b(pair_loop)

    asm.label(pair_done)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_hamilton_kernel(asm: Arm64Asm, fn_label: str = "_run_hamilton") -> None:
    """Emit Hamilton (2018) Regression Filter via 2-Pass Iterated MGS QR in 128-bit NEON.

    Inputs (set by main):
      x19 = Y_base, x20 = out_cycle_base, x21 = out_trend_base, x22 = scratch_base
      x23 = N, x24 = T, x25 = h, x26 = p

    Scratchpad layout starting at x22:
      pack_y: T * 16 B
      pack_c: T * 16 B
      pack_t: T * 16 B
      Q_mat:  k * T_eff * 16 B  (col-major: Q[col * T_eff + i] = 128-bit vector)
      R_mat:  k * k * 16 B      (row-major: R[row * k + col] = 128-bit vector)
      qty:    k * 16 B
      beta:   k * 16 B
    where k = p + 1, t0 = h + p - 1, T_eff = T - t0.
    """
    asm.add_f64x2_const(f"{fn_label}_ones", 1.0, 1.0)
    asm.add_u64_const(f"{fn_label}_nan_bits", 0x7FF8000000000000)
    asm.add_f64_const(f"{fn_label}_sing_tol", 1e-12)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    # Allocate 96-byte local frame for pointers & parameters
    # [SP+0]  = k (p+1)
    # [SP+8]  = t0 (h+p-1)
    # [SP+16] = T_eff (T - t0)
    # [SP+24] = pack_c
    # [SP+32] = pack_t
    # [SP+40] = Q_base
    # [SP+48] = R_base
    # [SP+56] = qty_base
    # [SP+64] = beta_base
    # [SP+72] = col_stride (T_eff * 16)
    # [SP+80] = r_row_stride (k * 16)
    # [SP+88] = has_second
    asm.sub_imm(SP, SP, 96)

    asm.add_imm(0, 26, 1)  # k = p + 1
    asm.str(0, SP, 0)
    asm.add(1, 25, 26)
    asm.sub_imm(1, 1, 1)  # t0 = h + p - 1
    asm.str(1, SP, 8)
    asm.sub(2, 24, 1)  # T_eff = T - t0
    asm.str(2, SP, 16)

    asm.lsl_imm(3, 24, 4)  # 16*T
    asm.add(4, 22, 3)  # pack_c
    asm.str(4, SP, 24)
    asm.add(5, 4, 3)  # pack_t
    asm.str(5, SP, 32)
    asm.add(6, 5, 3)  # Q_base
    asm.str(6, SP, 40)

    asm.lsl_imm(7, 2, 4)  # col_stride = T_eff * 16
    asm.str(7, SP, 72)
    asm.mul(8, 0, 7)  # k * T_eff * 16
    asm.add(9, 6, 8)  # R_base
    asm.str(9, SP, 48)

    asm.lsl_imm(10, 0, 4)  # r_row_stride = k * 16
    asm.str(10, SP, 80)
    asm.mul(11, 0, 10)  # k * k * 16
    asm.add(12, 9, 11)  # qty_base
    asm.str(12, SP, 56)
    asm.add(13, 12, 10)  # beta_base
    asm.str(13, SP, 64)

    # Outer pair loop: x27 = s (0, 2, ... < N), x28 = stride_bytes (T * 8)
    asm.movz(27, 0)
    asm.lsl_imm(28, 24, 3)

    pair_loop = f"{fn_label}_pair_loop"
    pair_done = f"{fn_label}_pair_done"
    has_two = f"{fn_label}_has_two"
    pack_ready = f"{fn_label}_pack_ready"
    nan_loop = f"{fn_label}_nan_loop"
    q0_loop = f"{fn_label}_q0_loop"
    qj_outer = f"{fn_label}_qj_outer"
    qj_inner = f"{fn_label}_qj_inner"
    zero_r_loop = f"{fn_label}_zero_r"
    mgs_j_loop = f"{fn_label}_mgs_j"
    norm0_loop = f"{fn_label}_norm0"
    pass_loop = f"{fn_label}_pass"
    mgs_m_loop = f"{fn_label}_mgs_m"
    mgs_m_done = f"{fn_label}_mgs_m_done"
    dot_loop = f"{fn_label}_dot"
    axpy_loop = f"{fn_label}_axpy"
    normf_loop = f"{fn_label}_normf"
    lane0_ok = f"{fn_label}_lane0_ok"
    lane1_ok = f"{fn_label}_lane1_ok"
    scale_loop = f"{fn_label}_scale"
    qty_j_loop = f"{fn_label}_qty_j"
    qty_i_loop = f"{fn_label}_qty_i"
    bs_j_loop = f"{fn_label}_bs_j"
    bs_m_loop = f"{fn_label}_bs_m"
    bs_m_done = f"{fn_label}_bs_m_done"
    fit_i_loop = f"{fn_label}_fit_i"
    fit_j_loop = f"{fn_label}_fit_j"

    asm.label(pair_loop)
    asm.cmp(27, 23)
    asm.b_cond("hs", pair_done)

    # Pack pair (s, min(s+1, N-1))
    asm.mul(5, 27, 28)
    asm.add(0, 19, 5)
    asm.add_imm(6, 27, 1)
    asm.cmp(6, 23)
    asm.b_cond("lo", has_two)
    asm.mov(1, 0)
    asm.movz(7, 0)
    asm.b(pack_ready)
    asm.label(has_two)
    asm.add(1, 0, 28)
    asm.movz(7, 1)
    asm.label(pack_ready)
    asm.str(7, SP, 88)
    asm.mov(2, 22)
    asm.mov(3, 24)
    asm.bl("_pack_pair")

    # Fill leading t0 entries of pack_c and pack_t with quiet NaN
    asm.ldr_d_lit(0, f"{fn_label}_nan_bits")
    asm.dup_2d_elem0(0, 0)
    asm.ldr(1, SP, 24)  # pack_c
    asm.ldr(2, SP, 32)  # pack_t
    asm.ldr(3, SP, 8)  # t0 (>= 1 since h>=1, p>=1)
    asm.label(nan_loop)
    asm.str_q_post(0, 1, 16)
    asm.str_q_post(0, 2, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", nan_loop)

    # Build Q[:, 0] = [1.0, 1.0]
    asm.ldr_q_lit(0, f"{fn_label}_ones")
    asm.ldr(1, SP, 40)  # Q_base
    asm.ldr(2, SP, 16)  # T_eff
    asm.label(q0_loop)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", q0_loop)

    # Build Q[:, j] for j = 1..p: Q[j, i] = pack_y[(p - j) + i]
    asm.movz(3, 1)  # j = 1
    asm.label(qj_outer)
    asm.sub(4, 26, 3)  # p - j
    asm.lsl_imm(4, 4, 4)  # (p - j) * 16
    asm.add(5, 22, 4)  # &pack_y[p - j]
    asm.ldr(2, SP, 16)  # T_eff
    asm.label(qj_inner)
    asm.ldr_q_post(0, 5, 16)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", qj_inner)
    asm.add_imm(3, 3, 1)
    asm.cmp(3, 26)
    asm.b_cond("ls", qj_outer)

    # Zero R_mat (k * k 128-bit vectors)
    asm.eor_v16b(0, 0, 0)
    asm.ldr(1, SP, 48)  # R_base
    asm.ldr(2, SP, 0)  # k
    asm.mul(2, 2, 2)  # k * k
    asm.label(zero_r_loop)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", zero_r_loop)

    # ---- 2-Pass Iterated Modified Gram-Schmidt QR ----
    # x4 = j (0..k-1)
    asm.movz(4, 0)
    asm.label(mgs_j_loop)
    asm.ldr(5, SP, 72)  # col_stride
    asm.ldr(6, SP, 40)  # Q_base
    asm.mul(7, 4, 5)
    asm.add(8, 6, 7)  # x8 = Q_j_ptr

    # Initial norm0_sq = sum_i Q[j, i]^2 in v16
    asm.eor_v16b(16, 16, 16)
    asm.mov(0, 8)
    asm.ldr(1, SP, 16)  # T_eff
    asm.label(norm0_loop)
    asm.ldr_q_post(2, 0, 16)
    asm.fmla_2d(16, 2, 2)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", norm0_loop)
    asm.fsqrt_2d(16, 16)  # v16 = initial column norm ||x_j||_2

    # Two orthogonalization passes: x9 = pass (0, 1)
    asm.movz(9, 0)
    asm.label(pass_loop)
    asm.cbz(4, mgs_m_done)  # if j == 0, no prior columns
    asm.movz(10, 0)  # m = 0

    asm.label(mgs_m_loop)
    asm.mul(11, 10, 5)
    asm.add(11, 6, 11)  # x11 = Q_m_ptr

    # dot = sum_i Q[m, i] * Q[j, i] in v0
    asm.eor_v16b(0, 0, 0)
    asm.mov(0, 11)  # ptr_m
    asm.mov(1, 8)  # ptr_j
    asm.ldr(2, SP, 16)  # T_eff
    asm.label(dot_loop)
    asm.ldr_q_post(1, 0, 16)
    asm.ldr_q_post(2, 1, 16)
    asm.fmla_2d(0, 1, 2)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", dot_loop)

    # R[m, j] += dot
    asm.ldr(12, SP, 80)  # r_row_stride = k * 16
    asm.ldr(13, SP, 48)  # R_base
    asm.mul(14, 10, 12)
    asm.add(13, 13, 14)
    asm.lsl_imm(14, 4, 4)  # j * 16
    asm.add(13, 13, 14)  # &R[m, j]
    asm.ldr_q(3, 13, 0)
    asm.fadd_2d(3, 3, 0)
    asm.str_q(3, 13, 0)

    # Q[j, i] -= dot * Q[m, i]
    asm.mov(0, 11)
    asm.mov(1, 8)
    asm.ldr(2, SP, 16)
    asm.label(axpy_loop)
    asm.ldr_q_post(1, 0, 16)
    asm.ldr_q(2, 1, 0)
    asm.fmls_2d(2, 0, 1)
    asm.str_q_post(2, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", axpy_loop)

    asm.add_imm(10, 10, 1)
    asm.cmp(10, 4)
    asm.b_cond("lo", mgs_m_loop)

    asm.label(mgs_m_done)
    asm.add_imm(9, 9, 1)
    asm.cmp_imm(9, 2)
    asm.b_cond("lo", pass_loop)

    # Final norm r_jj = sqrt(sum_i Q[j, i]^2) in v0
    asm.eor_v16b(0, 0, 0)
    asm.mov(0, 8)
    asm.ldr(1, SP, 16)
    asm.label(normf_loop)
    asm.ldr_q_post(2, 0, 16)
    asm.fmla_2d(0, 2, 2)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", normf_loop)
    asm.fsqrt_2d(0, 0)  # v0 = [r_jj_0, r_jj_1]

    # Singularity & overflow check on BOTH lanes: finite r_jj > tol * norm0 AND r_jj > 0
    asm.ldr_d_lit(3, f"{fn_label}_sing_tol")
    asm.dup_2d_elem0(3, 3)
    asm.fmul_2d(4, 16, 3)  # v4 = tol * norm0
    # Lane 0: d0 must be finite, > 0, and > d4
    asm.fmov_x_d(14, 0)
    asm.ubfx(14, 14, 52, 11)
    asm.cmp_imm(14, 2047)
    asm.b_cond("ne", f"{fn_label}_l0_fin")
    emit_exit(asm, 16)
    asm.label(f"{fn_label}_l0_fin")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", f"{fn_label}_l0_pos")
    emit_exit(asm, 16)
    asm.label(f"{fn_label}_l0_pos")
    asm.fcmp_d(0, 4)
    asm.b_cond("gt", lane0_ok)
    emit_exit(asm, 16)
    asm.label(lane0_ok)
    # Lane 1: extract via umov_x_d1 + fmov_d_x
    asm.umov_x_d1(14, 0)
    asm.fmov_d_x(5, 14)
    asm.ubfx(14, 14, 52, 11)
    asm.cmp_imm(14, 2047)
    asm.b_cond("ne", f"{fn_label}_l1_fin")
    emit_exit(asm, 16)
    asm.label(f"{fn_label}_l1_fin")
    asm.umov_x_d1(15, 4)
    asm.fmov_d_x(6, 15)
    asm.fcmp_d_zero(5)
    asm.b_cond("gt", f"{fn_label}_l1_pos")
    emit_exit(asm, 16)
    asm.label(f"{fn_label}_l1_pos")
    asm.fcmp_d(5, 6)
    asm.b_cond("gt", lane1_ok)
    emit_exit(asm, 16)
    asm.label(lane1_ok)

    # Store R[j, j] = v0
    asm.ldr(12, SP, 80)  # k * 16
    asm.ldr(13, SP, 48)  # R_base
    asm.mul(14, 4, 12)
    asm.add(13, 13, 14)
    asm.lsl_imm(14, 4, 4)
    asm.add(13, 13, 14)
    asm.str_q(0, 13, 0)

    # Normalize Q[j, i] *= (1.0 / r_jj)
    asm.ldr_q_lit(1, f"{fn_label}_ones")
    asm.fdiv_2d(1, 1, 0)  # v1 = 1 / r_jj
    asm.mov(0, 8)
    asm.ldr(2, SP, 16)
    asm.label(scale_loop)
    asm.ldr_q(2, 0, 0)
    asm.fmul_2d(2, 2, 1)
    asm.str_q_post(2, 0, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", scale_loop)

    asm.add_imm(4, 4, 1)
    asm.ldr(15, SP, 0)  # k
    asm.cmp(4, 15)
    asm.b_cond("lo", mgs_j_loop)

    # ---- Project y_dep = pack_y[t0 .. T-1] onto Q: qty[j] = sum_i Q[j, i] * y_dep[i] ----
    asm.ldr(5, SP, 8)  # t0
    asm.lsl_imm(5, 5, 4)  # t0 * 16
    asm.add(6, 22, 5)  # x6 = y_dep_ptr
    asm.ldr(7, SP, 40)  # Q_base
    asm.ldr(8, SP, 56)  # qty_base
    asm.ldr(9, SP, 0)  # k
    asm.movz(4, 0)  # j = 0

    asm.label(qty_j_loop)
    asm.eor_v16b(0, 0, 0)
    asm.mov(0, 6)  # y_dep_ptr
    asm.ldr(2, SP, 16)  # T_eff
    asm.label(qty_i_loop)
    asm.ldr_q_post(1, 7, 16)  # Q[j, i] (advances x7 across columns sequentially!)
    asm.ldr_q_post(2, 0, 16)  # y_dep[i]
    asm.fmla_2d(0, 1, 2)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", qty_i_loop)
    asm.str_q_post(0, 8, 16)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 9)
    asm.b_cond("lo", qty_j_loop)

    # ---- Back-substitution R * beta = qty ----
    # j = k-1 down to 0
    asm.ldr(9, SP, 0)  # k
    asm.sub_imm(4, 9, 1)  # j = k - 1
    asm.ldr(10, SP, 80)  # k * 16
    asm.ldr(11, SP, 48)  # R_base
    asm.ldr(12, SP, 56)  # qty_base
    asm.ldr(13, SP, 64)  # beta_base

    asm.label(bs_j_loop)
    asm.lsl_imm(0, 4, 4)  # j * 16
    asm.add(1, 12, 0)
    asm.ldr_q(0, 1, 0)  # acc = qty[j]
    asm.mul(2, 4, 10)
    asm.add(2, 11, 2)  # &R[j, 0]

    asm.add_imm(5, 4, 1)  # m = j + 1
    asm.cmp(5, 9)
    asm.b_cond("hs", bs_m_done)
    asm.label(bs_m_loop)
    asm.lsl_imm(3, 5, 4)
    asm.add(6, 2, 3)  # &R[j, m]
    asm.add(7, 13, 3)  # &beta[m]
    asm.ldr_q(1, 6, 0)
    asm.ldr_q(2, 7, 0)
    asm.fmls_2d(0, 1, 2)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 9)
    asm.b_cond("lo", bs_m_loop)

    asm.label(bs_m_done)
    asm.add(6, 2, 0)  # &R[j, j]
    asm.ldr_q(1, 6, 0)
    asm.fdiv_2d(0, 0, 1)  # beta[j] = acc / R[j, j]
    asm.add(7, 13, 0)
    asm.str_q(0, 7, 0)

    asm.cbz(4, f"{fn_label}_bs_done")
    asm.sub_imm(4, 4, 1)
    asm.b(bs_j_loop)
    asm.label(f"{fn_label}_bs_done")

    # ---- Fitted trend & cycle for i = 0 .. T_eff - 1 ----
    # tau[t0 + i] = beta[0] + sum_{j=1..p} beta[j] * pack_y[(p - j) + i]
    # c[t0 + i]   = pack_y[t0 + i] - tau[t0 + i]
    asm.ldr(5, SP, 8)  # t0
    asm.lsl_imm(5, 5, 4)  # t0 * 16
    asm.add(0, 22, 5)  # y_dep_ptr = &pack_y[t0]
    asm.ldr(1, SP, 24)
    asm.add(1, 1, 5)  # c_out_ptr = &pack_c[t0]
    asm.ldr(2, SP, 32)
    asm.add(2, 2, 5)  # t_out_ptr = &pack_t[t0]
    asm.ldr(3, SP, 16)  # T_eff
    asm.ldr(13, SP, 64)  # beta_base
    asm.ldr_q(16, 13, 0)  # v16 = beta[0]
    asm.movz(4, 0)  # i = 0

    asm.label(fit_i_loop)
    asm.orr_v16b(0, 16, 16)  # acc = beta[0]
    # Inner loop j = 1..p: pack_y[(p - j) + i] * beta[j]
    asm.movz(6, 1)  # j = 1
    asm.label(fit_j_loop)
    asm.sub(7, 26, 6)  # p - j
    asm.add(7, 7, 4)  # (p - j) + i
    asm.lsl_imm(7, 7, 4)
    asm.add(8, 22, 7)
    asm.ldr_q(1, 8, 0)  # pack_y[(p - j) + i]
    asm.lsl_imm(9, 6, 4)
    asm.add(10, 13, 9)
    asm.ldr_q(2, 10, 0)  # beta[j]
    asm.fmla_2d(0, 1, 2)
    asm.add_imm(6, 6, 1)
    asm.cmp(6, 26)
    asm.b_cond("ls", fit_j_loop)

    asm.str_q_post(0, 2, 16)  # pack_t[t0 + i] = tau
    asm.ldr_q_post(3, 0, 16)  # pack_y[t0 + i]
    asm.fsub_2d(3, 3, 0)  # c = y - tau
    asm.str_q_post(3, 1, 16)  # pack_c[t0 + i] = c

    asm.add_imm(4, 4, 1)
    asm.cmp(4, 3)
    asm.b_cond("lo", fit_i_loop)

    # Unpack pack_c and pack_t
    asm.mul(5, 27, 28)
    asm.ldr(0, SP, 24)  # pack_c
    asm.add(1, 20, 5)
    asm.add(2, 1, 28)
    asm.mov(3, 24)
    asm.ldr(4, SP, 88)
    asm.bl("_unpack_pair")

    asm.mul(5, 27, 28)
    asm.ldr(0, SP, 32)  # pack_t
    asm.add(1, 21, 5)
    asm.add(2, 1, 28)
    asm.mov(3, 24)
    asm.ldr(4, SP, 88)
    asm.bl("_unpack_pair")

    asm.add_imm(27, 27, 2)
    asm.b(pair_loop)

    asm.label(pair_done)
    asm.add_imm(SP, SP, 96)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_bk_kernel(asm: Arm64Asm, fn_label: str = "_run_bk") -> None:
    """Emit Baxter-King (1999) Symmetric Fixed-Length Band-Pass Filter in 128-bit NEON.

    Inputs (set by main):
      x19 = Y_base, x20 = out_cycle_base, x21 = out_trend_base, x22 = scratch_base
      x23 = N, x24 = T, x25 = K
      d16 = p_low, d17 = p_high

    Scratchpad layout starting at x22:
      pack_y: T * 16 B
      pack_c: T * 16 B
      pack_t: T * 16 B
      a_arr:  (K + 1) * 8 B
    """
    asm.add_f64_const(f"{fn_label}_pi", math.pi)
    asm.add_f64_const(f"{fn_label}_2pi", 2.0 * math.pi)
    asm.add_f64_const(f"{fn_label}_two", 2.0)
    asm.add_u64_const(f"{fn_label}_nan_bits", 0x7FF8000000000000)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)

    pair_done = f"{fn_label}_pair_done"

    # Special-case exact HP identity lambda == 0.0 -> trend = y, cycle = 0.0 (zero detrending cancellation!)
    asm.fcmp_d_zero(16)
    asm.b_cond("ne", f"{fn_label}_lam_pos")
    asm.mul(3, 23, 24)  # N * T (>= 4)
    asm.mov(0, 19)  # Y_base
    asm.mov(1, 20)  # out_cycle_base
    asm.mov(2, 21)  # out_trend_base
    asm.movz(4, 0)  # IEEE-754 +0.0
    asm.label(f"{fn_label}_lam0_loop")
    asm.ldr(5, 0, 0)
    asm.add_imm(0, 0, 8)
    asm.str(4, 1, 0)
    asm.add_imm(1, 1, 8)
    asm.str(5, 2, 0)
    asm.add_imm(2, 2, 8)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", f"{fn_label}_lam0_loop")
    asm.b(pair_done)
    asm.label(f"{fn_label}_lam_pos")

    # Pointers:
    # pack_y = x22, pack_c = x26, pack_t = x27, a_arr = x28
    asm.lsl_imm(0, 24, 4)  # 16*T
    asm.add(26, 22, 0)  # pack_c
    asm.add(27, 26, 0)  # pack_t
    asm.add(28, 27, 0)  # a_arr

    # ---- Stage 1: Compute BK weights a[0..K] once using in-binary _sin_f64 ----
    # d18 = pi, d19 = w1 = 2*pi / p_high, d20 = w2 = 2*pi / p_low
    asm.ldr_d_lit(18, f"{fn_label}_pi")
    asm.ldr_d_lit(0, f"{fn_label}_2pi")
    asm.fdiv_d(19, 0, 17)  # w1 = 2*pi / p_high
    asm.fdiv_d(20, 0, 16)  # w2 = 2*pi / p_low

    # b[0] = (w2 - w1) / pi; sum_b (d21) = b[0]
    asm.fsub_d(0, 20, 19)
    asm.fdiv_d(21, 0, 18)
    asm.str_d(21, 28, 0)  # a_arr[0] = b[0]

    # For j = 1..K: b[j] = (sin(w2*j) - sin(w1*j)) / (pi*j), sum_b += 2*b[j]
    # Use x12 = j (preserved across _sin_f64!)
    asm.movz(12, 1)
    asm.ldr_d_lit(22, f"{fn_label}_two")
    w_loop = f"{fn_label}_w_loop"
    asm.label(w_loop)
    asm.ucvtf_d_x(23, 12)  # d23 = (double)j
    asm.fmul_d(0, 20, 23)  # w2 * j
    asm.bl("_sin_f64")
    asm.fmov_d(24, 0)  # d24 = sin(w2 * j)
    asm.fmul_d(0, 19, 23)  # w1 * j
    asm.bl("_sin_f64")
    asm.fsub_d(24, 24, 0)  # sin(w2*j) - sin(w1*j)
    asm.fmul_d(1, 18, 23)  # pi * j
    asm.fdiv_d(24, 24, 1)  # b[j]
    asm.str_d_reg_lsl3(24, 28, 12)
    asm.fmadd_d(21, 22, 24, 21)  # sum_b += 2 * b[j]
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 25)
    asm.b_cond("ls", w_loop)

    # theta = sum_b / (2*K + 1)
    asm.lsl_imm(0, 25, 1)
    asm.add_imm(0, 0, 1)
    asm.ucvtf_d_x(1, 0)
    asm.fdiv_d(21, 21, 1)  # d21 = theta

    # a[j] = b[j] - theta for j = 0..K
    asm.movz(0, 0)
    adj_loop = f"{fn_label}_adj_loop"
    asm.label(adj_loop)
    asm.ldr_d_reg_lsl3(1, 28, 0)
    asm.fsub_d(1, 1, 21)
    asm.str_d_reg_lsl3(1, 28, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 25)
    asm.b_cond("ls", adj_loop)

    # ---- Stage 2: 2-Series Concurrent NEON Symmetric Convolution ----
    # x12 = s (0, 2, ... < N), x13 = T * 8
    asm.movz(12, 0)
    asm.lsl_imm(13, 24, 3)

    pair_loop = f"{fn_label}_pair_loop"
    pair_done = f"{fn_label}_pair_done"
    has_two = f"{fn_label}_has_two"
    pack_ready = f"{fn_label}_pack_ready"
    nan_pre = f"{fn_label}_nan_pre"
    nan_post = f"{fn_label}_nan_post"
    t_loop = f"{fn_label}_t_loop"
    j_loop = f"{fn_label}_j_loop"

    asm.label(pair_loop)
    asm.cmp(12, 23)
    asm.b_cond("hs", pair_done)

    asm.mul(5, 12, 13)
    asm.add(0, 19, 5)
    asm.add_imm(6, 12, 1)
    asm.cmp(6, 23)
    asm.b_cond("lo", has_two)
    asm.mov(1, 0)
    asm.movz(7, 0)
    asm.b(pack_ready)
    asm.label(has_two)
    asm.add(1, 0, 13)
    asm.movz(7, 1)
    asm.label(pack_ready)

    asm.mov(2, 22)
    asm.mov(3, 24)
    asm.bl("_pack_pair")

    # Fill leading K and trailing K with quiet NaN
    asm.ldr_d_lit(16, f"{fn_label}_nan_bits")
    asm.dup_2d_elem0(16, 16)
    asm.mov(0, 26)  # pack_c[0]
    asm.mov(1, 27)  # pack_t[0]
    asm.mov(2, 25)  # K
    asm.label(nan_pre)
    asm.str_q_post(16, 0, 16)
    asm.str_q_post(16, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", nan_pre)

    # Trailing K starting at T - K
    asm.sub(3, 24, 25)  # T - K
    asm.lsl_imm(3, 3, 4)
    asm.add(0, 26, 3)
    asm.add(1, 27, 3)
    asm.mov(2, 25)
    asm.label(nan_post)
    asm.str_q_post(16, 0, 16)
    asm.str_q_post(16, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", nan_post)

    # Interior t = K .. T - K - 1
    asm.ldr_d(17, 28, 0)  # a[0]
    asm.dup_2d_elem0(17, 17)
    asm.lsl_imm(0, 25, 4)  # K * 16
    asm.add(1, 22, 0)  # ptr_y = &pack_y[K]
    asm.add(2, 26, 0)  # ptr_c = &pack_c[K]
    asm.add(3, 27, 0)  # ptr_t = &pack_t[K]
    asm.sub(4, 24, 25)
    asm.sub(4, 4, 25)  # count = T - 2*K

    asm.label(t_loop)
    asm.ldr_q(5, 1, 0)  # y[t]
    asm.fmul_2d(0, 5, 17)  # acc = a[0] * y[t]
    # Inner symmetric sum j = 1..K: acc += a[j] * (y[t - j] + y[t + j])
    asm.sub_imm(8, 1, 16)  # ptr_left  = &y[t - 1]
    asm.add_imm(9, 1, 16)  # ptr_right = &y[t + 1]
    asm.add_imm(10, 28, 8)  # ptr_a     = &a[1]
    asm.mov(11, 25)  # j_rem = K
    asm.label(j_loop)
    asm.ldr_q(1, 8, 0)  # y[t - j]
    asm.ldr_q_post(2, 9, 16)  # y[t + j]
    asm.sub_imm(8, 8, 16)
    asm.fadd_2d(1, 1, 2)  # y[t-j] + y[t+j]
    asm.ldr_d_post(3, 10, 8)  # a[j]
    asm.dup_2d_elem0(3, 3)
    asm.fmla_2d(0, 1, 3)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", j_loop)

    asm.str_q_post(0, 2, 16)  # pack_c[t] = acc
    asm.fsub_2d(5, 5, 0)  # tau[t] = y[t] - c[t]
    asm.str_q_post(5, 3, 16)
    asm.add_imm(1, 1, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", t_loop)

    # Unpack pack_c and pack_t
    asm.mul(5, 12, 13)
    asm.mov(0, 26)
    asm.add(1, 20, 5)
    asm.add(2, 1, 13)
    asm.mov(3, 24)
    asm.mov(4, 7)
    asm.bl("_unpack_pair")

    asm.mul(5, 12, 13)
    asm.mov(0, 27)
    asm.add(1, 21, 5)
    asm.add(2, 1, 13)
    asm.mov(3, 24)
    asm.mov(4, 7)
    asm.bl("_unpack_pair")

    asm.add_imm(12, 12, 2)
    asm.b(pair_loop)

    asm.label(pair_done)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_cf_kernel(asm: Arm64Asm, fn_label: str = "_run_cf") -> None:
    """Emit Christiano-Fitzgerald (2003) Asymmetric Full-Sample Band-Pass Filter in NEON.

    Inputs (set by main):
      x19 = Y_base, x20 = out_cycle_base, x21 = out_trend_base, x22 = scratch_base
      x23 = N, x24 = T, x25 = drift (0 or 1)
      d16 = p_low, d17 = p_high

    Scratchpad layout starting at x22:
      pack_y: T * 16 B
      pack_c: T * 16 B
      pack_t: T * 16 B  (also holds drift-adjusted x[0..T-1] during convolution!)
      B_arr:  T * 8 B
      Bt_arr: T * 8 B
    """
    asm.add_f64_const(f"{fn_label}_pi", math.pi)
    asm.add_f64_const(f"{fn_label}_2pi", 2.0 * math.pi)
    asm.add_f64_const(f"{fn_label}_half", 0.5)
    asm.add_f64_const(f"{fn_label}_neg_half", -0.5)
    asm.add_f64_const(f"{fn_label}_one", 1.0)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)

    pair_done = f"{fn_label}_pair_done"

    # Special-case exact HP identity lambda == 0.0 -> trend = y, cycle = 0.0 (zero detrending cancellation!)
    asm.fcmp_d_zero(16)
    asm.b_cond("ne", f"{fn_label}_lam_pos")
    asm.mul(3, 23, 24)  # N * T (>= 4)
    asm.mov(0, 19)  # Y_base
    asm.mov(1, 20)  # out_cycle_base
    asm.mov(2, 21)  # out_trend_base
    asm.movz(4, 0)  # IEEE-754 +0.0
    asm.label(f"{fn_label}_lam0_loop")
    asm.ldr(5, 0, 0)
    asm.add_imm(0, 0, 8)
    asm.str(4, 1, 0)
    asm.add_imm(1, 1, 8)
    asm.str(5, 2, 0)
    asm.add_imm(2, 2, 8)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", f"{fn_label}_lam0_loop")
    asm.b(pair_done)
    asm.label(f"{fn_label}_lam_pos")
    asm.sub_imm(SP, SP, 32)
    # [SP+0]  = B_arr
    # [SP+8]  = Bt_arr
    # [SP+16] = x_ptr (pack_y if drift==0 else pack_t)
    # [SP+24] = has_second

    asm.lsl_imm(0, 24, 4)  # 16*T
    asm.add(26, 22, 0)  # pack_c
    asm.add(27, 26, 0)  # pack_t
    asm.add(28, 27, 0)  # B_arr
    asm.str(28, SP, 0)
    asm.lsl_imm(1, 24, 3)  # 8*T
    asm.add(2, 28, 1)  # Bt_arr
    asm.str(2, SP, 8)

    # ---- Stage 1: Compute ideal B[0..T-1] and asymmetric endpoint weights Bt[1..T-1] ----
    asm.ldr_d_lit(18, f"{fn_label}_pi")
    asm.ldr_d_lit(0, f"{fn_label}_2pi")
    asm.fdiv_d(19, 0, 17)  # w1 = 2*pi / p_high
    asm.fdiv_d(20, 0, 16)  # w2 = 2*pi / p_low

    # B[0] = (w2 - w1) / pi
    asm.fsub_d(0, 20, 19)
    asm.fdiv_d(21, 0, 18)
    asm.str_d(21, 28, 0)

    # B[j] = (sin(w2*j) - sin(w1*j)) / (pi*j) for j = 1..T-1
    asm.movz(12, 1)
    b_loop = f"{fn_label}_b_loop"
    asm.label(b_loop)
    asm.ucvtf_d_x(22, 12)
    asm.fmul_d(0, 20, 22)
    asm.bl("_sin_f64")
    asm.fmov_d(23, 0)
    asm.fmul_d(0, 19, 22)
    asm.bl("_sin_f64")
    asm.fsub_d(23, 23, 0)
    asm.fmul_d(1, 18, 22)
    asm.fdiv_d(23, 23, 1)
    asm.str_d_reg_lsl3(23, 28, 12)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 24)
    asm.b_cond("lo", b_loop)

    # Bt[k] = -0.5*B[0] - sum_{j=1}^{k-1} B[j] for k = 1..T-1
    asm.ldr(2, SP, 8)  # Bt_arr
    asm.ldr_d_lit(0, f"{fn_label}_neg_half")
    asm.fmul_d(1, 0, 21)  # acc = -0.5 * B[0]
    asm.movz(0, 1)
    bt_loop = f"{fn_label}_bt_loop"
    asm.label(bt_loop)
    asm.str_d_reg_lsl3(1, 2, 0)
    asm.ldr_d_reg_lsl3(3, 28, 0)  # B[k]
    asm.fsub_d(1, 1, 3)  # acc -= B[k]
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 24)
    asm.b_cond("lo", bt_loop)

    # Preload 0.5*B[0] in v17 (2D broadcast) and B[0] in v18 (2D broadcast)
    # and Bt[T-1] in v19 (2D broadcast)
    asm.ldr_d_lit(0, f"{fn_label}_half")
    asm.fmul_d(17, 0, 21)
    asm.dup_2d_elem0(17, 17)  # v17 = 0.5 * B[0]
    asm.dup_2d_elem0(18, 21)  # v18 = B[0]
    asm.sub_imm(3, 24, 1)  # T - 1
    asm.ldr_d_reg_lsl3(19, 2, 3)  # Bt[T-1]
    asm.dup_2d_elem0(19, 19)  # v19 = Bt[T-1]

    # ---- Stage 2: 2-Series Concurrent NEON Asymmetric Full-Sample Filter ----
    # x12 = s (0, 2, ... < N), x13 = T * 8
    asm.movz(12, 0)
    asm.lsl_imm(13, 24, 3)

    pair_loop = f"{fn_label}_pair_loop"
    pair_done = f"{fn_label}_pair_done"
    has_two = f"{fn_label}_has_two"
    pack_ready = f"{fn_label}_pack_ready"
    no_drift = f"{fn_label}_no_drift"
    drift_loop = f"{fn_label}_drift_loop"
    x_ready = f"{fn_label}_x_ready"
    t0_loop = f"{fn_label}_t0_loop"
    t_int_loop = f"{fn_label}_t_int"
    pair_d_loop = f"{fn_label}_pair_d"
    pair_d_done = f"{fn_label}_pair_d_done"
    left_d_loop = f"{fn_label}_left_d"
    left_d_done = f"{fn_label}_left_d_done"
    right_d_loop = f"{fn_label}_right_d"
    right_d_done = f"{fn_label}_right_d_done"
    tn_loop = f"{fn_label}_tn_loop"
    trend_loop = f"{fn_label}_trend_loop"

    asm.label(pair_loop)
    asm.cmp(12, 23)
    asm.b_cond("hs", pair_done)

    asm.mul(5, 12, 13)
    asm.add(0, 19, 5)
    asm.add_imm(6, 12, 1)
    asm.cmp(6, 23)
    asm.b_cond("lo", has_two)
    asm.mov(1, 0)
    asm.movz(7, 0)
    asm.b(pack_ready)
    asm.label(has_two)
    asm.add(1, 0, 13)
    asm.movz(7, 1)
    asm.label(pack_ready)
    asm.str(7, SP, 24)

    asm.mov(2, 22)
    asm.mov(3, 24)
    asm.bl("_pack_pair")

    # Optional linear drift removal: x[t] = y[t] - t * (y[T-1] - y[0]) / (T - 1)
    asm.cbz(25, no_drift)
    asm.sub_imm(0, 24, 1)
    asm.lsl_imm(1, 0, 4)
    asm.ldr_q(0, 22, 0)  # y[0]
    asm.add(2, 22, 1)
    asm.ldr_q(1, 2, 0)  # y[T-1]
    asm.fsub_2d(1, 1, 0)  # y[T-1] - y[0]
    asm.ucvtf_d_x(2, 0)  # (double)(T - 1)
    asm.ldr_d_lit(3, f"{fn_label}_one")
    asm.fdiv_d(2, 3, 2)
    asm.dup_2d_elem0(2, 2)
    asm.fmul_2d(1, 1, 2)  # v1 = mu = (y[T-1] - y[0]) / (T - 1)
    asm.eor_v16b(2, 2, 2)  # v2 = t_vec = 0.0
    asm.dup_2d_elem0(3, 3)  # v3 = [1.0, 1.0]
    asm.mov(4, 22)  # src = pack_y
    asm.mov(5, 27)  # dst = pack_t (temporary x buffer)
    asm.mov(6, 24)  # count = T
    asm.label(drift_loop)
    asm.ldr_q_post(0, 4, 16)
    asm.fmls_2d(0, 1, 2)  # y[t] - mu * t
    asm.str_q_post(0, 5, 16)
    asm.fadd_2d(2, 2, 3)  # t += 1.0
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", drift_loop)
    asm.str(27, SP, 16)  # x_ptr = pack_t
    asm.b(x_ready)

    asm.label(no_drift)
    asm.str(22, SP, 16)  # x_ptr = pack_y
    asm.label(x_ready)

    # Load x_ptr (x14), x[0] (v20), x[T-1] (v21), Bt_arr (x15)
    asm.ldr(14, SP, 16)
    asm.ldr(15, SP, 8)
    asm.ldr_q(20, 14, 0)  # v20 = x[0]
    asm.sub_imm(0, 24, 1)
    asm.lsl_imm(0, 0, 4)
    asm.add(1, 14, 0)
    asm.ldr_q(21, 1, 0)  # v21 = x[T-1]

    # --- Endpoint t = 0 ---
    # c[0] = 0.5*B[0]*x[0] + Bt[T-1]*x[T-1] + sum_{k=1..T-2} B[k]*x[k]
    asm.fmul_2d(0, 17, 20)
    asm.fmla_2d(0, 19, 21)
    asm.add_imm(2, 28, 8)  # &B[1]
    asm.add_imm(3, 14, 16)  # &x[1]
    asm.sub_imm(4, 24, 2)  # T - 2
    asm.label(t0_loop)
    asm.ldr_d_post(1, 2, 8)
    asm.dup_2d_elem0(1, 1)
    asm.ldr_q_post(2, 3, 16)
    asm.fmla_2d(0, 1, 2)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", t0_loop)
    asm.str_q(0, 26, 0)  # pack_c[0]

    # --- Interior t = 1 .. T-2 ---
    # x4 = t (1 .. T-2), x5 = T - 1
    asm.movz(4, 1)
    asm.sub_imm(5, 24, 1)  # T - 1
    asm.label(t_int_loop)
    # acc = Bt[t]*x[0] + Bt[T-1-t]*x[T-1] + B[0]*x[t]
    asm.ldr_d_reg_lsl3(1, 15, 4)  # Bt[t]
    asm.dup_2d_elem0(1, 1)
    asm.fmul_2d(0, 1, 20)  # Bt[t] * x[0]

    asm.sub(6, 5, 4)  # f = T - 1 - t
    asm.ldr_d_reg_lsl3(2, 15, 6)  # Bt[T-1-t]
    asm.dup_2d_elem0(2, 2)
    asm.fmla_2d(0, 2, 21)  # += Bt[T-1-t] * x[T-1]

    asm.lsl_imm(7, 4, 4)  # t * 16
    asm.add(8, 14, 7)  # x8 = &x[t]
    asm.ldr_q(3, 8, 0)  # x[t]
    asm.fmla_2d(0, 18, 3)  # += B[0] * x[t]

    # n_left = t - 1 (x9), n_right = T - 2 - t = f - 1 (x10)
    asm.sub_imm(9, 4, 1)
    asm.sub_imm(10, 6, 1)
    # m = min(n_left, n_right) in x11
    asm.cmp(9, 10)
    asm.csel(11, 9, 10, "lo")

    # Paired symmetric loop d = 1..m
    asm.add_imm(0, 28, 8)  # ptr_B = &B[1]
    asm.sub_imm(1, 8, 16)  # ptr_L = &x[t - 1]
    asm.add_imm(2, 8, 16)  # ptr_R = &x[t + 1]
    asm.cbz(11, pair_d_done)
    asm.mov(3, 11)  # rem = m
    asm.label(pair_d_loop)
    asm.ldr_q(1, 1, 0)
    asm.ldr_q_post(2, 2, 16)
    asm.sub_imm(1, 1, 16)
    asm.fadd_2d(1, 1, 2)  # x[t-d] + x[t+d]
    asm.ldr_d_post(3, 0, 8)  # B[d]
    asm.dup_2d_elem0(3, 3)
    asm.fmla_2d(0, 1, 3)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", pair_d_loop)
    asm.label(pair_d_done)

    # Left tail: if n_left > m, count = n_left - m
    asm.subs(3, 9, 11)
    asm.b_cond("eq", left_d_done)
    asm.label(left_d_loop)
    asm.ldr_q(1, 1, 0)
    asm.sub_imm(1, 1, 16)
    asm.ldr_d_post(3, 0, 8)
    asm.dup_2d_elem0(3, 3)
    asm.fmla_2d(0, 1, 3)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", left_d_loop)
    asm.label(left_d_done)

    # Right tail: if n_right > m, count = n_right - m
    asm.subs(3, 10, 11)
    asm.b_cond("eq", right_d_done)
    asm.label(right_d_loop)
    asm.ldr_q_post(2, 2, 16)
    asm.ldr_d_post(3, 0, 8)
    asm.dup_2d_elem0(3, 3)
    asm.fmla_2d(0, 2, 3)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", right_d_loop)
    asm.label(right_d_done)

    # Store pack_c[t]
    asm.add(8, 26, 7)
    asm.str_q(0, 8, 0)

    asm.add_imm(4, 4, 1)
    asm.cmp(4, 5)  # t < T - 1
    asm.b_cond("lo", t_int_loop)

    # --- Endpoint t = T - 1 ---
    # c[T-1] = Bt[T-1]*x[0] + 0.5*B[0]*x[T-1] + sum_{k=1..T-2} B[T-1-k]*x[k]
    asm.fmul_2d(0, 19, 20)
    asm.fmla_2d(0, 17, 21)
    asm.sub_imm(4, 24, 2)  # T - 2
    asm.lsl_imm(0, 4, 3)  # 8*(T - 2)
    asm.add(2, 28, 0)  # &B[T - 2] (walks backwards to B[1])
    asm.add_imm(3, 14, 16)  # &x[1] (walks forwards to x[T-2])
    asm.label(tn_loop)
    asm.ldr_d(1, 2, 0)
    asm.sub_imm(2, 2, 8)
    asm.dup_2d_elem0(1, 1)
    asm.ldr_q_post(2, 3, 16)
    asm.fmla_2d(0, 1, 2)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", tn_loop)
    asm.lsl_imm(0, 5, 4)  # 16*(T - 1)
    asm.add(1, 26, 0)
    asm.str_q(0, 1, 0)  # pack_c[T - 1]

    # Compute trend pack_t[t] = pack_y[t] - pack_c[t] for t = 0..T-1
    asm.mov(0, 22)  # pack_y
    asm.mov(1, 26)  # pack_c
    asm.mov(2, 27)  # pack_t
    asm.mov(3, 24)  # T
    asm.label(trend_loop)
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.fsub_2d(0, 0, 1)
    asm.str_q_post(0, 2, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", trend_loop)

    # Unpack pack_c and pack_t
    asm.mul(5, 12, 13)
    asm.mov(0, 26)
    asm.add(1, 20, 5)
    asm.add(2, 1, 13)
    asm.mov(3, 24)
    asm.ldr(4, SP, 24)
    asm.bl("_unpack_pair")

    asm.mul(5, 12, 13)
    asm.mov(0, 27)
    asm.add(1, 21, 5)
    asm.add(2, 1, 13)
    asm.mov(3, 24)
    asm.ldr(4, SP, 24)
    asm.bl("_unpack_pair")

    asm.add_imm(12, 12, 2)
    asm.b(pair_loop)

    asm.label(pair_done)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_tsfilter_binary(out_path: pathlib.Path | None = None) -> dict:
    """Assemble and emit signed standalone `dist/tsfilter_arm64`."""
    asm = Arm64Asm()
    asm.add_f64_const("_const_two", 2.0)

    # ---- Entry Point: _main(argc=x0, argv=x1) ----
    asm.label("_main")
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, 1)
    asm.label("_argc_ok")

    # Save argv[1] (in_path) in x27, argv[2] (out_path) in x28
    asm.ldr(27, 1, 8)
    asm.ldr(28, 1, 16)

    # Open + lseek + mmap input file (min_size = 64 bytes)
    asm.mov(0, 27)
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")
    # x0 = in_ptr, x1 = file_size
    asm.mov(25, 0)  # x25 = in_ptr (kept temporarily until header parsed)
    asm.mov(26, 1)  # x26 = file_size

    # Validate magic == TSFILT01
    asm.ldr(2, 25, 0)
    asm.mov_imm64(3, TSFILT_MAGIC)
    asm.cmp(2, 3)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 10)
    asm.label("_magic_ok")

    # Validate filter_type <= 3
    asm.ldr(19, 25, 8)  # x19 = filter_type (temporarily; later moved to stack)
    asm.cmp_imm(19, 3)
    asm.b_cond("ls", "_ftype_ok")
    emit_exit(asm, 11)
    asm.label("_ftype_ok")

    # Validate 1 <= N <= 65536 and 4 <= T <= 65536
    asm.ldr(23, 25, 16)  # x23 = N
    asm.ldr(24, 25, 24)  # x24 = T
    asm.cbnz(23, "_n_pos")
    emit_exit(asm, 12)
    asm.label("_n_pos")
    asm.mov_imm64(2, 65536)
    asm.cmp(23, 2)
    asm.b_cond("ls", "_n_ok")
    emit_exit(asm, 12)
    asm.label("_n_ok")
    asm.cmp_imm(24, 4)
    asm.b_cond("hs", "_t_ge4")
    emit_exit(asm, 12)
    asm.label("_t_ge4")
    asm.cmp(24, 2)
    asm.b_cond("ls", "_t_ok")
    emit_exit(asm, 12)
    asm.label("_t_ok")

    # Overflow-checked full payload bounds: file_size >= 64 + N * T * 8
    # (N <= 65536 and T <= 65536 => N*T*8 <= 34.36 GiB, zero uint64 overflow)
    asm.mul(2, 23, 24)  # N * T
    asm.lsl_imm(3, 2, 3)  # N * T * 8
    asm.add_imm(4, 3, 64)  # expected_bytes
    asm.cmp(26, 4)
    asm.b_cond("hs", "_size_ok")
    emit_exit(asm, 13)
    asm.label("_size_ok")

    # Scan all N * T input FP64 values for NaN / Inf (exponent == 0x7FF)
    asm.add_imm(5, 25, 64)  # Y_base
    asm.mov(6, 2)  # count = N * T
    asm.label("_fin_scan")
    asm.ldr(7, 5, 0)
    asm.add_imm(5, 5, 8)
    asm.ubfx(8, 7, 52, 11)
    asm.cmp_imm(8, 2047)
    asm.b_cond("ne", "_fin_next")
    emit_exit(asm, 14)
    asm.label("_fin_next")
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_fin_scan")

    # Save main locals on 112-byte stack frame:
    # [SP+0]  = filter_type
    # [SP+8]  = in_ptr
    # [SP+16] = file_size
    # [SP+24] = out_buf
    # [SP+32] = out_total_bytes
    # [SP+40] = scratch_bytes
    # [SP+48] = valid_obs_per_series
    # [SP+56] = param_u0
    # [SP+64] = param_u1
    # [SP+72] = out_path (x28)
    # [SP+80] = compute_ns
    # [SP+88] = cntfrq_hz
    # [SP+96] = valid_start_per_series
    asm.sub_imm(SP, SP, 112)
    asm.str(19, SP, 0)  # filter_type
    asm.str(25, SP, 8)  # in_ptr
    asm.str(26, SP, 16)  # file_size
    asm.str(28, SP, 72)  # out_path

    # Load header params: d16 = param_f0, d17 = param_f1, x9 = param_u0, x10 = param_u1
    asm.ldr_d(16, 25, 32)
    asm.ldr_d(17, 25, 40)
    asm.ldr(9, 25, 48)
    asm.ldr(10, 25, 56)
    asm.str(9, SP, 56)
    asm.str(10, SP, 64)

    # Validate filter-specific parameters + compute valid_obs & scratch_bytes
    asm.cbz(19, "_val_hp")
    asm.cmp_imm(19, 1)
    asm.b_cond("eq", "_val_ham")
    asm.cmp_imm(19, 2)
    asm.b_cond("eq", "_val_bk")
    asm.b("_val_cf")

    # --- Validate HP (0): finite lambda >= 0.0 ---
    asm.label("_val_hp")
    asm.fmov_x_d(0, 16)
    asm.ubfx(1, 0, 52, 11)
    asm.cmp_imm(1, 2047)
    asm.b_cond("ne", "_hp_lam_fin")
    emit_exit(asm, 15)
    asm.label("_hp_lam_fin")
    asm.fcmp_d_zero(16)
    asm.b_cond("ge", "_hp_lam_ok")
    emit_exit(asm, 15)
    asm.label("_hp_lam_ok")
    asm.movz(0, 0)
    asm.str(0, SP, 96)  # valid_start = 0
    asm.str(24, SP, 48)  # valid_obs = T
    # scratch_bytes = 80 * T + 4096
    asm.movz(0, 80)
    asm.mul(0, 0, 24)
    asm.add_imm(0, 0, 4095)
    asm.add_imm(0, 0, 1)
    asm.str(0, SP, 40)
    asm.b("_alloc_mem")

    # --- Validate Hamilton (1): h >= 1, 1 <= p <= 64, T >= h + 2*p (implies T > h + p) ---
    asm.label("_val_ham")
    asm.cbnz(9, "_ham_h_ok")
    emit_exit(asm, 15)
    asm.label("_ham_h_ok")
    asm.cbnz(10, "_ham_p_pos")
    emit_exit(asm, 15)
    asm.label("_ham_p_pos")
    asm.cmp_imm(10, 64)
    asm.b_cond("ls", "_ham_p_ok")
    emit_exit(asm, 15)
    asm.label("_ham_p_ok")
    # Guard h against overflow: h < T
    asm.cmp(9, 24)
    asm.b_cond("lo", "_ham_h_lt_t")
    emit_exit(asm, 15)
    asm.label("_ham_h_lt_t")
    # Check T >= h + 2*p
    asm.add(0, 9, 10, shift_lsl=1)  # h + 2*p
    asm.cmp(24, 0)
    asm.b_cond("hs", "_ham_t_ok")
    emit_exit(asm, 15)
    asm.label("_ham_t_ok")
    # valid_obs = T - h - p + 1
    asm.add(0, 9, 10)
    asm.sub_imm(0, 0, 1)  # t0 = h + p - 1
    asm.str(0, SP, 96)  # valid_start = t0
    asm.sub(1, 24, 0)  # T_eff
    asm.str(1, SP, 48)
    # scratch_bytes = 48*T + (p+1)*T_eff*16 + (p+1)*(p+3)*16 + 4096
    asm.add_imm(2, 10, 1)  # k = p + 1
    asm.mul(3, 2, 1)  # k * T_eff
    asm.lsl_imm(3, 3, 4)  # k * T_eff * 16
    asm.add_imm(4, 2, 2)  # k + 2
    asm.mul(4, 2, 4)  # k * (k + 2)
    asm.lsl_imm(4, 4, 4)  # * 16
    asm.movz(5, 48)
    asm.mul(5, 5, 24)  # 48 * T
    asm.add(0, 5, 3)
    asm.add(0, 0, 4)
    asm.add_imm(0, 0, 4095)
    asm.add_imm(0, 0, 1)
    asm.str(0, SP, 40)
    asm.b("_alloc_mem")

    # --- Validate BK (2): finite 2.0 <= p_low < p_high, K >= 1, T >= 2*K + 1 ---
    asm.label("_val_bk")
    asm.fmov_x_d(0, 16)
    asm.ubfx(1, 0, 52, 11)
    asm.cmp_imm(1, 2047)
    asm.b_cond("ne", "_bk_pl_fin")
    emit_exit(asm, 15)
    asm.label("_bk_pl_fin")
    asm.fmov_x_d(0, 17)
    asm.ubfx(1, 0, 52, 11)
    asm.cmp_imm(1, 2047)
    asm.b_cond("ne", "_bk_ph_fin")
    emit_exit(asm, 15)
    asm.label("_bk_ph_fin")
    asm.ldr_d_lit(0, "_const_two")
    asm.fcmp_d(16, 0)
    asm.b_cond("ge", "_bk_pl_ge2")
    emit_exit(asm, 15)
    asm.label("_bk_pl_ge2")
    asm.fcmp_d(17, 16)
    asm.b_cond("gt", "_bk_ph_gt_pl")
    emit_exit(asm, 15)
    asm.label("_bk_ph_gt_pl")
    asm.cbnz(9, "_bk_k_pos")
    emit_exit(asm, 15)
    asm.label("_bk_k_pos")
    # Guard K against overflow: K < T, then 2*K + 1 <= T
    asm.cmp(9, 24)
    asm.b_cond("lo", "_bk_k_lt_t")
    emit_exit(asm, 15)
    asm.label("_bk_k_lt_t")
    asm.lsl_imm(0, 9, 1)
    asm.add_imm(1, 0, 1)  # 2*K + 1
    asm.cmp(24, 1)
    asm.b_cond("hs", "_bk_t_ok")
    emit_exit(asm, 15)
    asm.label("_bk_t_ok")
    asm.str(9, SP, 96)  # valid_start = K
    asm.sub(1, 24, 0)  # valid_obs = T - 2*K
    asm.str(1, SP, 48)
    # scratch_bytes = 64*T + 4096
    asm.lsl_imm(0, 24, 6)
    asm.add_imm(0, 0, 4095)
    asm.add_imm(0, 0, 1)
    asm.str(0, SP, 40)
    asm.b("_alloc_mem")

    # --- Validate CF (3): finite 2.0 <= p_low < p_high, drift in {0, 1} ---
    asm.label("_val_cf")
    asm.fmov_x_d(0, 16)
    asm.ubfx(1, 0, 52, 11)
    asm.cmp_imm(1, 2047)
    asm.b_cond("ne", "_cf_pl_fin")
    emit_exit(asm, 15)
    asm.label("_cf_pl_fin")
    asm.fmov_x_d(0, 17)
    asm.ubfx(1, 0, 52, 11)
    asm.cmp_imm(1, 2047)
    asm.b_cond("ne", "_cf_ph_fin")
    emit_exit(asm, 15)
    asm.label("_cf_ph_fin")
    asm.ldr_d_lit(0, "_const_two")
    asm.fcmp_d(16, 0)
    asm.b_cond("ge", "_cf_pl_ge2")
    emit_exit(asm, 15)
    asm.label("_cf_pl_ge2")
    asm.fcmp_d(17, 16)
    asm.b_cond("gt", "_cf_ph_gt_pl")
    emit_exit(asm, 15)
    asm.label("_cf_ph_gt_pl")
    asm.cmp_imm(9, 1)
    asm.b_cond("ls", "_cf_drift_ok")
    emit_exit(asm, 15)
    asm.label("_cf_drift_ok")
    asm.movz(0, 0)
    asm.str(0, SP, 96)  # valid_start = 0
    asm.str(24, SP, 48)  # valid_obs = T
    # scratch_bytes = 64*T + 4096
    asm.lsl_imm(0, 24, 6)
    asm.add_imm(0, 0, 4095)
    asm.add_imm(0, 0, 1)
    asm.str(0, SP, 40)

    # ---- Pre-allocate output buffer & scratchpad via SYS_mmap(MAP_ANON) ----
    asm.label("_alloc_mem")
    # out_total_bytes = 48 + 2 * N * T * 8 = 48 + N * T * 16
    asm.mul(0, 23, 24)
    asm.lsl_imm(1, 0, 4)  # N * T * 16
    asm.add_imm(1, 1, 48)
    asm.str(1, SP, 32)
    emit_mmap_anon(asm, 1, 20, err_code=6)  # x20 = out_buf
    asm.str(20, SP, 24)

    asm.ldr(1, SP, 40)  # scratch_bytes
    emit_mmap_anon(asm, 1, 22, err_code=6)  # x22 = scratch_base

    # Set up kernel pointer registers:
    # x19 = Y_base, x20 = out_cycle_base, x21 = out_trend_base, x22 = scratch_base
    asm.ldr(0, SP, 8)  # in_ptr
    asm.add_imm(19, 0, 64)  # Y_base
    asm.add_imm(20, 20, 48)  # out_cycle_base
    asm.mul(1, 23, 24)
    asm.lsl_imm(1, 1, 3)  # N * T * 8
    asm.add(21, 20, 1)  # out_trend_base

    # Reload filter params before timing window
    asm.ldr_d(16, 0, 32)
    asm.ldr_d(17, 0, 40)
    asm.ldr(25, SP, 56)  # param_u0
    asm.ldr(26, SP, 64)  # param_u1
    asm.ldr(27, SP, 0)  # filter_type

    # ---- Hardware Cycle-Accurate Compute Timer (CNTVCT_EL0) ----
    asm.mrs_cntvct_el0(28)  # t0 in x28 (preserved by all kernels via callee-save!)

    asm.cbz(27, "_call_hp")
    asm.cmp_imm(27, 1)
    asm.b_cond("eq", "_call_ham")
    asm.cmp_imm(27, 2)
    asm.b_cond("eq", "_call_bk")
    asm.bl("_run_cf")
    asm.b("_after_compute")

    asm.label("_call_hp")
    asm.bl("_run_hp")
    asm.b("_after_compute")

    asm.label("_call_ham")
    asm.bl("_run_hamilton")
    asm.b("_after_compute")

    asm.label("_call_bk")
    asm.bl("_run_bk")

    asm.label("_after_compute")
    asm.mrs_cntvct_el0(0)  # t1
    asm.sub(0, 0, 28)  # x0 = dt_ticks
    asm.mrs_cntfrq_el0(1)  # x1 = freq_hz
    asm.str(1, SP, 88)  # save cntfrq_hz for stdout
    asm.mov_imm64(2, 1_000_000_000)
    # Overflow-safe ns conversion: (dt / freq) * 1e9 + ((dt % freq) * 1e9) / freq
    asm.udiv(3, 0, 1)  # x3 = q = dt / freq
    asm.msub(4, 3, 1, 0)  # x4 = r = dt - q * freq
    asm.mul(3, 3, 2)  # x3 = q * 1e9
    asm.mul(4, 4, 2)  # x4 = r * 1e9
    asm.udiv(4, 4, 1)  # x4 = (r * 1e9) / freq
    asm.add(0, 3, 4)  # x0 = compute_ns
    asm.str(0, SP, 80)

    # Guard all valid output cycle & trend entries against unexpected NaN / Inf -> exit 16
    asm.ldr(1, SP, 96)  # valid_start
    asm.lsl_imm(1, 1, 3)  # valid_start * 8
    asm.lsl_imm(2, 24, 3)  # T * 8
    asm.ldr(3, SP, 48)  # valid_obs (>= 1)
    asm.add(4, 20, 1)  # row_c = out_cycle + valid_start * 8
    asm.add(5, 21, 1)  # row_t = out_trend + valid_start * 8
    asm.mov(6, 23)  # s_rem = N (>= 1)
    asm.label("_out_fin_s")
    asm.mov(7, 4)
    asm.mov(8, 5)
    asm.mov(9, 3)
    asm.label("_out_fin_k")
    asm.ldr(10, 7, 0)
    asm.add_imm(7, 7, 8)
    asm.ubfx(11, 10, 52, 11)
    asm.cmp_imm(11, 2047)
    asm.b_cond("ne", "_out_fin_c_ok")
    emit_exit(asm, 16)
    asm.label("_out_fin_c_ok")
    asm.ldr(10, 8, 0)
    asm.add_imm(8, 8, 8)
    asm.ubfx(11, 10, 52, 11)
    asm.cmp_imm(11, 2047)
    asm.b_cond("ne", "_out_fin_t_ok")
    emit_exit(asm, 16)
    asm.label("_out_fin_t_ok")
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_out_fin_k")
    asm.add(4, 4, 2)
    asm.add(5, 5, 2)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_out_fin_s")

    # Populate 48-byte output header
    asm.ldr(0, SP, 80)  # reload compute_ns
    asm.ldr(2, SP, 24)  # out_buf
    asm.mov_imm64(3, TSFILT_MAGIC)
    asm.str(3, 2, 0)
    asm.ldr(4, SP, 0)  # filter_type
    asm.str(4, 2, 8)
    asm.str(23, 2, 16)  # N
    asm.str(24, 2, 24)  # T
    asm.str(0, 2, 32)  # compute_ns
    asm.ldr(5, SP, 48)  # valid_obs
    asm.str(5, 2, 40)

    # Write output file
    asm.ldr(0, SP, 72)  # out_path
    asm.mov(1, 2)  # out_buf
    asm.ldr(2, SP, 32)  # out_total_bytes
    asm.bl("_write_file")

    # Print concise 1-line summary to stdout (zero libc; NaN/Inf-guarded _print_f64!)
    emit_write_literal(asm, "_s_hdr", b"TSFILT01 filter=")
    asm.ldr(0, SP, 0)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_n", b" N=")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_t", b" T=")
    asm.mov(0, 24)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_ns", b" compute_ns=")
    asm.ldr(0, SP, 80)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_frq", b" cntfrq_hz=")
    asm.ldr(0, SP, 88)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_mid", b" c0_mid=")
    asm.lsr_imm(1, 24, 1)  # T // 2
    asm.ldr_d_reg_lsl3(0, 20, 1)  # out_cycle[0, T // 2]
    asm.bl("_print_f64")
    emit_write_literal(asm, "_s_nl", b"\n")

    # Cleanly unmap scratch, output, and input mappings
    asm.mov(0, 22)
    asm.ldr(1, SP, 40)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    asm.ldr(0, SP, 24)
    asm.ldr(1, SP, 32)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    asm.ldr(0, SP, 8)
    asm.ldr(1, SP, 16)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 112)
    emit_exit(asm, 0)

    # ---- Subroutines ----
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_sin_f64_subroutine(asm)
    emit_pack_pair_subroutine(asm)
    emit_unpack_pair_subroutine(asm)
    emit_hp_kernel(asm)
    emit_hamilton_kernel(asm)
    emit_bk_kernel(asm)
    emit_cf_kernel(asm)

    raw_bytes, code_len = asm.assemble()
    target = out_path or (REPO_ROOT / "dist" / "tsfilter_arm64")
    return emit_macho_arm64(raw_bytes, code_len, target, identifier="tsfilter_arm64")


def main() -> None:
    info = build_tsfilter_binary()
    print(
        f"BUILT {info['binary']}: {info['total_bytes']} B total "
        f"({info['code_bytes']} B text / {info['instruction_count']} insns, "
        f"{info['rodata_bytes']} B rodata), sha256={info['sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
