/* Matched 2-series NEON-intrinsics (<arm_neon.h>) C baseline for tsfilter-silicon.
 *
 * Processes 2 time series concurrently in 128-bit `float64x2_t` registers with `restrict`
 * pointers, identical pair-packed scratchpad layout, identical algorithms, and identical
 * CNTVCT_EL0 compute timer as `dist/tsfilter_arm64` — isolating compiler scheduling &
 * register allocation from hand-encoded raw ARM64 machine code.
 */

#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define TSFILT_MAGIC 0x3130544C49465354ULL

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline void pack_pair(
    const double *restrict y0,
    const double *restrict y1,
    float64x2_t *restrict dst,
    uint64_t T
) {
    for (uint64_t t = 0; t < T; ++t) {
        double pair[2] = {y0[t], y1[t]};
        dst[t] = vld1q_f64(pair);
    }
}

static inline void unpack_pair(
    const float64x2_t *restrict src,
    double *restrict d0,
    double *restrict d1,
    uint64_t T,
    int has_second
) {
    if (has_second) {
        for (uint64_t t = 0; t < T; ++t) {
            d0[t] = vgetq_lane_f64(src[t], 0);
            d1[t] = vgetq_lane_f64(src[t], 1);
        }
    } else {
        for (uint64_t t = 0; t < T; ++t) {
            d0[t] = vgetq_lane_f64(src[t], 0);
        }
    }
}

static int run_hp_simd(
    const double *restrict Y,
    double *restrict out_c,
    double *restrict out_t,
    uint8_t *restrict scratch,
    uint64_t N,
    uint64_t T,
    double lam
) {
    if (lam == 0.0) {
        for (uint64_t i = 0; i < N * T; ++i) {
            out_c[i] = 0.0;
            out_t[i] = Y[i];
        }
        return 0;
    }

    float64x2_t *restrict pack_y = (float64x2_t *)scratch;
    float64x2_t *restrict pack_c = pack_y + T;
    float64x2_t *restrict pack_t = pack_c + T;
    double *restrict d_arr = (double *)(pack_t + T);
    double *restrict r_arr = d_arr + T;
    double *restrict l1_arr = r_arr + T;
    double *restrict l2_arr = l1_arr + T;

    /* One-time O(T) Pentadiagonal Band-LDL^T factorization */
    for (uint64_t t = 0; t < T; ++t) {
        double a0 = 1.0 + ((t == 0 || t == T - 1) ? lam : ((t == 1 || t == T - 2) ? 5.0 * lam : 6.0 * lam));
        double s0 = a0;
        if (t >= 1) s0 -= d_arr[t - 1] * l1_arr[t - 1] * l1_arr[t - 1];
        if (t >= 2) s0 -= d_arr[t - 2] * l2_arr[t - 2] * l2_arr[t - 2];
        if (!(s0 > 0.0) || !isfinite(s0)) return 16;
        d_arr[t] = s0;
        r_arr[t] = 1.0 / s0;
        if (t <= T - 2) {
            double a1 = (t == 0 || t == T - 2) ? (-2.0 * lam) : (-4.0 * lam);
            double s1 = a1 - ((t >= 1) ? (d_arr[t - 1] * l1_arr[t - 1] * l2_arr[t - 1]) : 0.0);
            l1_arr[t] = s1 * r_arr[t];
            if (!isfinite(l1_arr[t])) return 16;
        }
        if (t <= T - 3) {
            l2_arr[t] = lam * r_arr[t];
            if (!isfinite(l2_arr[t])) return 16;
        }
    }

    const float64x2_t v_inv_tm1 = vdupq_n_f64(1.0 / (double)(T - 1));
    const float64x2_t v_one = vdupq_n_f64(1.0);

    for (uint64_t s = 0; s < N; s += 2) {
        const int has2 = (s + 1 < N);
        const double *y0 = Y + s * T;
        const double *y1 = has2 ? (Y + (s + 1) * T) : y0;
        pack_pair(y0, y1, pack_y, T);

        /* Exact linear pre-detrending in 128-bit NEON (exact integer t, single FMA) */
        const float64x2_t vy0 = pack_y[0];
        const float64x2_t vmu = vmulq_f64(vsubq_f64(pack_y[T - 1], vy0), v_inv_tm1);
        float64x2_t vt = vdupq_n_f64(0.0);
        for (uint64_t t = 0; t < T; ++t) {
            pack_y[t] = vsubq_f64(pack_y[t], vfmaq_f64(vy0, vmu, vt));
            vt = vaddq_f64(vt, v_one);
        }

        /* Forward solve L z = yd */
        float64x2_t zm2 = pack_y[0];
        pack_c[0] = zm2;
        float64x2_t zm1 = vfmsq_f64(pack_y[1], vdupq_n_f64(l1_arr[0]), zm2);
        pack_c[1] = zm1;
        for (uint64_t t = 2; t < T; ++t) {
            float64x2_t zt = vfmsq_f64(pack_y[t], vdupq_n_f64(l1_arr[t - 1]), zm1);
            zt = vfmsq_f64(zt, vdupq_n_f64(l2_arr[t - 2]), zm2);
            pack_c[t] = zt;
            zm2 = zm1;
            zm1 = zt;
        }

        /* Backward solve L^T tau_d = r * z, fused with c = yd - tau_d, tau = tau_d + ell(t) */
        float64x2_t vt_b = vdupq_n_f64((double)(T - 1));
        float64x2_t tp2 = vmulq_f64(pack_c[T - 1], vdupq_n_f64(r_arr[T - 1]));
        pack_t[T - 1] = vaddq_f64(tp2, vfmaq_f64(vy0, vmu, vt_b));
        pack_c[T - 1] = vsubq_f64(pack_y[T - 1], tp2);
        vt_b = vsubq_f64(vt_b, v_one);

        float64x2_t tp1 = vfmsq_f64(
            vmulq_f64(pack_c[T - 2], vdupq_n_f64(r_arr[T - 2])),
            vdupq_n_f64(l1_arr[T - 2]),
            tp2
        );
        pack_t[T - 2] = vaddq_f64(tp1, vfmaq_f64(vy0, vmu, vt_b));
        pack_c[T - 2] = vsubq_f64(pack_y[T - 2], tp1);
        vt_b = vsubq_f64(vt_b, v_one);

        for (uint64_t t = T - 2; t-- > 0;) {
            float64x2_t td = vmulq_f64(pack_c[t], vdupq_n_f64(r_arr[t]));
            td = vfmsq_f64(td, vdupq_n_f64(l1_arr[t]), tp1);
            td = vfmsq_f64(td, vdupq_n_f64(l2_arr[t]), tp2);
            pack_t[t] = vaddq_f64(td, vfmaq_f64(vy0, vmu, vt_b));
            pack_c[t] = vsubq_f64(pack_y[t], td);
            vt_b = vsubq_f64(vt_b, v_one);
            tp2 = tp1;
            tp1 = td;
        }

        unpack_pair(pack_c, out_c + s * T, has2 ? (out_c + (s + 1) * T) : NULL, T, has2);
        unpack_pair(pack_t, out_t + s * T, has2 ? (out_t + (s + 1) * T) : NULL, T, has2);
    }
    return 0;
}

static int run_hamilton_simd(
    const double *restrict Y,
    double *restrict out_c,
    double *restrict out_t,
    uint8_t *restrict scratch,
    uint64_t N,
    uint64_t T,
    uint64_t h,
    uint64_t p
) {
    const uint64_t k = p + 1;
    const uint64_t t0 = h + p - 1;
    const uint64_t T_eff = T - t0;

    float64x2_t *restrict pack_y = (float64x2_t *)scratch;
    float64x2_t *restrict pack_c = pack_y + T;
    float64x2_t *restrict pack_t = pack_c + T;
    float64x2_t *restrict Q = pack_t + T;
    float64x2_t *restrict R = Q + k * T_eff;
    float64x2_t *restrict qty = R + k * k;
    float64x2_t *restrict beta = qty + k;

    const float64x2_t v_nan = vdupq_n_f64(NAN);
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const float64x2_t v_zero = vdupq_n_f64(0.0);
    const float64x2_t v_tol = vdupq_n_f64(1e-12);

    for (uint64_t s = 0; s < N; s += 2) {
        const int has2 = (s + 1 < N);
        const double *y0 = Y + s * T;
        const double *y1 = has2 ? (Y + (s + 1) * T) : y0;
        pack_pair(y0, y1, pack_y, T);

        for (uint64_t t = 0; t < t0; ++t) {
            pack_c[t] = v_nan;
            pack_t[t] = v_nan;
        }

        for (uint64_t i = 0; i < T_eff; ++i) Q[i] = v_one;
        for (uint64_t j = 1; j <= p; ++j) {
            float64x2_t *restrict qj = Q + j * T_eff;
            const float64x2_t *restrict src = pack_y + (p - j);
            for (uint64_t i = 0; i < T_eff; ++i) qj[i] = src[i];
        }
        for (uint64_t i = 0; i < k * k; ++i) R[i] = v_zero;

        /* 2-Pass Iterated MGS QR in 128-bit NEON */
        for (uint64_t j = 0; j < k; ++j) {
            float64x2_t *restrict qj = Q + j * T_eff;
            float64x2_t n0_sq = v_zero;
            for (uint64_t i = 0; i < T_eff; ++i) n0_sq = vfmaq_f64(n0_sq, qj[i], qj[i]);
            float64x2_t norm0 = vsqrtq_f64(n0_sq);

            for (int pass = 0; pass < 2; ++pass) {
                for (uint64_t m = 0; m < j; ++m) {
                    const float64x2_t *restrict qm = Q + m * T_eff;
                    float64x2_t dot = v_zero;
                    for (uint64_t i = 0; i < T_eff; ++i) dot = vfmaq_f64(dot, qm[i], qj[i]);
                    R[m * k + j] = vaddq_f64(R[m * k + j], dot);
                    for (uint64_t i = 0; i < T_eff; ++i) qj[i] = vfmsq_f64(qj[i], dot, qm[i]);
                }
            }

            float64x2_t nf_sq = v_zero;
            for (uint64_t i = 0; i < T_eff; ++i) nf_sq = vfmaq_f64(nf_sq, qj[i], qj[i]);
            float64x2_t r_jj = vsqrtq_f64(nf_sq);
            float64x2_t thresh = vmulq_f64(norm0, v_tol);
            double r0 = vgetq_lane_f64(r_jj, 0), r1 = vgetq_lane_f64(r_jj, 1);
            double th0 = vgetq_lane_f64(thresh, 0), th1 = vgetq_lane_f64(thresh, 1);
            if (!(r0 > 0.0) || !(r0 > th0) || !isfinite(r0)) return 16;
            if (!(r1 > 0.0) || !(r1 > th1) || !isfinite(r1)) return 16;

            R[j * k + j] = r_jj;
            float64x2_t inv_r = vdivq_f64(v_one, r_jj);
            for (uint64_t i = 0; i < T_eff; ++i) qj[i] = vmulq_f64(qj[i], inv_r);
        }

        const float64x2_t *restrict y_dep = pack_y + t0;
        for (uint64_t j = 0; j < k; ++j) {
            const float64x2_t *restrict qj = Q + j * T_eff;
            float64x2_t acc = v_zero;
            for (uint64_t i = 0; i < T_eff; ++i) acc = vfmaq_f64(acc, qj[i], y_dep[i]);
            qty[j] = acc;
        }

        for (uint64_t j = k; j-- > 0;) {
            float64x2_t acc = qty[j];
            for (uint64_t m = j + 1; m < k; ++m) acc = vfmsq_f64(acc, R[j * k + m], beta[m]);
            beta[j] = vdivq_f64(acc, R[j * k + j]);
        }

        const float64x2_t b0 = beta[0];
        for (uint64_t i = 0; i < T_eff; ++i) {
            float64x2_t fit = b0;
            for (uint64_t j = 1; j <= p; ++j) fit = vfmaq_f64(fit, pack_y[(p - j) + i], beta[j]);
            pack_t[t0 + i] = fit;
            pack_c[t0 + i] = vsubq_f64(pack_y[t0 + i], fit);
        }

        unpack_pair(pack_c, out_c + s * T, has2 ? (out_c + (s + 1) * T) : NULL, T, has2);
        unpack_pair(pack_t, out_t + s * T, has2 ? (out_t + (s + 1) * T) : NULL, T, has2);
    }
    return 0;
}

static int run_bk_simd(
    const double *restrict Y,
    double *restrict out_c,
    double *restrict out_t,
    uint8_t *restrict scratch,
    uint64_t N,
    uint64_t T,
    double p_low,
    double p_high,
    uint64_t K
) {
    float64x2_t *restrict pack_y = (float64x2_t *)scratch;
    float64x2_t *restrict pack_c = pack_y + T;
    float64x2_t *restrict pack_t = pack_c + T;
    double *restrict a = (double *)(pack_t + T);

    const double pi = 3.141592653589793238462643383279502884;
    const double w1 = (2.0 * pi) / p_high;
    const double w2 = (2.0 * pi) / p_low;

    a[0] = (w2 - w1) / pi;
    double sum_b = a[0];
    for (uint64_t j = 1; j <= K; ++j) {
        double dj = (double)j;
        double bj = (sin(w2 * dj) - sin(w1 * dj)) / (pi * dj);
        a[j] = bj;
        sum_b += 2.0 * bj;
    }
    const double theta = sum_b / (double)(2 * K + 1);
    for (uint64_t j = 0; j <= K; ++j) a[j] -= theta;

    const float64x2_t v_nan = vdupq_n_f64(NAN);
    const float64x2_t va0 = vdupq_n_f64(a[0]);

    for (uint64_t s = 0; s < N; s += 2) {
        const int has2 = (s + 1 < N);
        const double *y0 = Y + s * T;
        const double *y1 = has2 ? (Y + (s + 1) * T) : y0;
        pack_pair(y0, y1, pack_y, T);

        for (uint64_t t = 0; t < K; ++t) {
            pack_c[t] = v_nan;
            pack_t[t] = v_nan;
            pack_c[T - 1 - t] = v_nan;
            pack_t[T - 1 - t] = v_nan;
        }

        for (uint64_t t = K; t < T - K; ++t) {
            float64x2_t yt = pack_y[t];
            float64x2_t acc = vmulq_f64(yt, va0);
            for (uint64_t j = 1; j <= K; ++j) {
                float64x2_t pair_sum = vaddq_f64(pack_y[t - j], pack_y[t + j]);
                acc = vfmaq_f64(acc, pair_sum, vdupq_n_f64(a[j]));
            }
            pack_c[t] = acc;
            pack_t[t] = vsubq_f64(yt, acc);
        }

        unpack_pair(pack_c, out_c + s * T, has2 ? (out_c + (s + 1) * T) : NULL, T, has2);
        unpack_pair(pack_t, out_t + s * T, has2 ? (out_t + (s + 1) * T) : NULL, T, has2);
    }
    return 0;
}

static int run_cf_simd(
    const double *restrict Y,
    double *restrict out_c,
    double *restrict out_t,
    uint8_t *restrict scratch,
    uint64_t N,
    uint64_t T,
    double p_low,
    double p_high,
    uint64_t drift
) {
    float64x2_t *restrict pack_y = (float64x2_t *)scratch;
    float64x2_t *restrict pack_c = pack_y + T;
    float64x2_t *restrict pack_t = pack_c + T;
    float64x2_t *restrict pack_x = pack_t + T;
    double *restrict B = (double *)(pack_x + T);
    double *restrict Bt = B + T;

    const double pi = 3.141592653589793238462643383279502884;
    const double w1 = (2.0 * pi) / p_high;
    const double w2 = (2.0 * pi) / p_low;

    B[0] = (w2 - w1) / pi;
    for (uint64_t j = 1; j < T; ++j) {
        double dj = (double)j;
        B[j] = (sin(w2 * dj) - sin(w1 * dj)) / (pi * dj);
    }
    double acc_bt = -0.5 * B[0];
    Bt[0] = 0.0;
    for (uint64_t k = 1; k < T; ++k) {
        Bt[k] = acc_bt;
        acc_bt -= B[k];
    }

    const float64x2_t v_half_B0 = vdupq_n_f64(0.5 * B[0]);
    const float64x2_t v_B0 = vdupq_n_f64(B[0]);
    const float64x2_t v_Bt_end = vdupq_n_f64(Bt[T - 1]);
    const float64x2_t v_inv_tm1 = vdupq_n_f64(1.0 / (double)(T - 1));
    const float64x2_t v_one = vdupq_n_f64(1.0);

    for (uint64_t s = 0; s < N; s += 2) {
        const int has2 = (s + 1 < N);
        const double *y0 = Y + s * T;
        const double *y1 = has2 ? (Y + (s + 1) * T) : y0;
        pack_pair(y0, y1, pack_y, T);

        const float64x2_t *x = pack_y;
        if (drift) {
            float64x2_t vmu = vmulq_f64(vsubq_f64(pack_y[T - 1], pack_y[0]), v_inv_tm1);
            float64x2_t vt = vdupq_n_f64(0.0);
            for (uint64_t t = 0; t < T; ++t) {
                pack_x[t] = vfmsq_f64(pack_y[t], vmu, vt);
                vt = vaddq_f64(vt, v_one);
            }
            x = pack_x;
        }

        const float64x2_t x0 = x[0];
        const float64x2_t xn = x[T - 1];

        /* t = 0 */
        float64x2_t s0 = vfmaq_f64(vmulq_f64(v_half_B0, x0), v_Bt_end, xn);
        for (uint64_t k = 1; k < T - 1; ++k) s0 = vfmaq_f64(s0, vdupq_n_f64(B[k]), x[k]);
        pack_c[0] = s0;

        /* Interior t = 1 .. T - 2 */
        for (uint64_t t = 1; t < T - 1; ++t) {
            uint64_t f = T - 1 - t;
            float64x2_t acc = vmulq_f64(vdupq_n_f64(Bt[t]), x0);
            acc = vfmaq_f64(acc, vdupq_n_f64(Bt[f]), xn);
            acc = vfmaq_f64(acc, v_B0, x[t]);
            uint64_t n_left = t - 1;
            uint64_t n_right = f - 1;
            uint64_t m = (n_left < n_right) ? n_left : n_right;
            for (uint64_t d = 1; d <= m; ++d) {
                float64x2_t psum = vaddq_f64(x[t - d], x[t + d]);
                acc = vfmaq_f64(acc, psum, vdupq_n_f64(B[d]));
            }
            for (uint64_t d = m + 1; d <= n_left; ++d) {
                acc = vfmaq_f64(acc, x[t - d], vdupq_n_f64(B[d]));
            }
            for (uint64_t d = m + 1; d <= n_right; ++d) {
                acc = vfmaq_f64(acc, x[t + d], vdupq_n_f64(B[d]));
            }
            pack_c[t] = acc;
        }

        /* t = T - 1 */
        float64x2_t sn = vfmaq_f64(vmulq_f64(v_Bt_end, x0), v_half_B0, xn);
        for (uint64_t k = 1; k < T - 1; ++k) sn = vfmaq_f64(sn, vdupq_n_f64(B[T - 1 - k]), x[k]);
        pack_c[T - 1] = sn;

        for (uint64_t t = 0; t < T; ++t) pack_t[t] = vsubq_f64(pack_y[t], pack_c[t]);

        unpack_pair(pack_c, out_c + s * T, has2 ? (out_c + (s + 1) * T) : NULL, T, has2);
        unpack_pair(pack_t, out_t + s * T, has2 ? (out_t + (s + 1) * T) : NULL, T, has2);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        return 2;
    }
    size_t file_size = (size_t)st.st_size;
    void *in_map = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (in_map == MAP_FAILED) return 2;

    const uint64_t *hdr_u = (const uint64_t *)in_map;
    const double *hdr_f = (const double *)in_map;
    uint64_t magic = hdr_u[0];
    uint64_t ftype = hdr_u[1];
    uint64_t N = hdr_u[2];
    uint64_t T = hdr_u[3];
    double pf0 = hdr_f[4];
    double pf1 = hdr_f[5];
    uint64_t pu0 = hdr_u[6];
    uint64_t pu1 = hdr_u[7];

    if (magic != TSFILT_MAGIC) return 10;
    if (ftype > 3) return 11;
    if (N < 1 || N > 65536 || T < 4 || T > 65536) return 12;
    uint64_t expected_bytes = 64ULL + N * T * 8ULL;
    if (file_size < expected_bytes) return 13;

    const double *Y = (const double *)((const uint8_t *)in_map + 64);
    for (uint64_t i = 0; i < N * T; ++i) {
        if (!isfinite(Y[i])) return 14;
    }

    uint64_t valid_start = 0;
    uint64_t valid_obs = T;
    size_t scratch_bytes = 0;
    if (ftype == 0) {
        if (!isfinite(pf0) || pf0 < 0.0) return 15;
        valid_start = 0;
        valid_obs = T;
        scratch_bytes = (size_t)(80ULL * T + 4096ULL);
    } else if (ftype == 1) {
        if (pu0 < 1 || pu1 < 1 || pu1 > 64 || pu0 >= T || T < pu0 + 2 * pu1) return 15;
        uint64_t t0 = pu0 + pu1 - 1;
        uint64_t T_eff = T - t0;
        uint64_t k = pu1 + 1;
        valid_start = t0;
        valid_obs = T_eff;
        scratch_bytes = (size_t)(48ULL * T + k * T_eff * 16ULL + k * (k + 2ULL) * 16ULL + 4096ULL);
    } else if (ftype == 2) {
        if (!isfinite(pf0) || !isfinite(pf1) || pf0 < 2.0 || !(pf1 > pf0) || pu0 < 1 || pu0 >= T || T < 2 * pu0 + 1)
            return 15;
        valid_start = pu0;
        valid_obs = T - 2 * pu0;
        scratch_bytes = (size_t)(64ULL * T + 4096ULL);
    } else {
        if (!isfinite(pf0) || !isfinite(pf1) || pf0 < 2.0 || !(pf1 > pf0) || pu0 > 1) return 15;
        valid_start = 0;
        valid_obs = T;
        scratch_bytes = (size_t)(80ULL * T + 4096ULL);
    }

    size_t out_bytes = (size_t)(48ULL + 2ULL * N * T * 8ULL);
    void *out_buf = mmap(NULL, out_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) return 6;
    void *scratch = mmap(NULL, scratch_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) return 6;

    double *out_c = (double *)((uint8_t *)out_buf + 48);
    double *out_t = out_c + N * T;

    uint64_t t0 = read_cntvct();
    int rc = 0;
    if (ftype == 0) {
        rc = run_hp_simd(Y, out_c, out_t, (uint8_t *)scratch, N, T, pf0);
    } else if (ftype == 1) {
        rc = run_hamilton_simd(Y, out_c, out_t, (uint8_t *)scratch, N, T, pu0, pu1);
    } else if (ftype == 2) {
        rc = run_bk_simd(Y, out_c, out_t, (uint8_t *)scratch, N, T, pf0, pf1, pu0);
    } else {
        rc = run_cf_simd(Y, out_c, out_t, (uint8_t *)scratch, N, T, pf0, pf1, pu0);
    }
    uint64_t t1 = read_cntvct();
    if (rc != 0) return rc;

    for (uint64_t s = 0; s < N; ++s) {
        const double *cs = out_c + s * T + valid_start;
        const double *ts = out_t + s * T + valid_start;
        for (uint64_t k = 0; k < valid_obs; ++k) {
            if (!isfinite(cs[k]) || !isfinite(ts[k])) return 16;
        }
    }

    uint64_t dt = t1 - t0;
    uint64_t freq = read_cntfrq();
    uint64_t compute_ns = (dt / freq) * 1000000000ULL + ((dt % freq) * 1000000000ULL) / freq;

    uint64_t *ohdr = (uint64_t *)out_buf;
    ohdr[0] = TSFILT_MAGIC;
    ohdr[1] = ftype;
    ohdr[2] = N;
    ohdr[3] = T;
    ohdr[4] = compute_ns;
    ohdr[5] = valid_obs;

    int ofd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) return 4;
    size_t rem = out_bytes;
    const uint8_t *wp = (const uint8_t *)out_buf;
    while (rem > 0) {
        ssize_t n = write(ofd, wp, rem);
        if (n <= 0) {
            close(ofd);
            return 5;
        }
        wp += (size_t)n;
        rem -= (size_t)n;
    }
    close(ofd);

    printf(
        "TSFILT01 filter=%llu N=%llu T=%llu compute_ns=%llu cntfrq_hz=%llu c0_mid=%.9f\n",
        (unsigned long long)ftype,
        (unsigned long long)N,
        (unsigned long long)T,
        (unsigned long long)compute_ns,
        (unsigned long long)freq,
        out_c[T / 2]
    );

    munmap(scratch, scratch_bytes);
    munmap(out_buf, out_bytes);
    munmap(in_map, file_size);
    return 0;
}
