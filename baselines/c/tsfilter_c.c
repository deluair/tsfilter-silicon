/* Portable IEEE-754 C99 baseline (clang -O3 -mcpu=native, auto-vectorized) for tsfilter-silicon ("TSFILT01" wire format).
 *
 * Implements identical algorithms, parameter validation, pre-allocated memory layout,
 * and Apple Silicon CNTVCT_EL0 compute timer as dist/tsfilter_arm64:
 *   0 = Hodrick-Prescott (1997) O(T) Pentadiagonal Band-LDL^T (with exact linear pre-detrending)
 *   1 = Hamilton (2018) Regression Filter (2-pass Iterated MGS QR OLS)
 *   2 = Baxter-King (1999) Symmetric Fixed-Length Band-Pass Filter
 *   3 = Christiano-Fitzgerald (2003) Asymmetric Full-Sample Random-Walk Band-Pass Filter
 */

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

static int run_hp(
    const double *Y,
    double *out_c,
    double *out_t,
    double *scratch,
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

    double *d_arr = scratch;
    double *r_arr = d_arr + T;
    double *l1_arr = r_arr + T;
    double *l2_arr = l1_arr + T;
    double *yd = l2_arr + T;
    double *z = yd + T;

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

    const double inv_tm1 = 1.0 / (double)(T - 1);
    for (uint64_t s = 0; s < N; ++s) {
        const double *y = Y + s * T;
        double *c = out_c + s * T;
        double *tau = out_t + s * T;

        /* Exact linear pre-detrending: D_2 * (y0 + mu * t) == 0 identically */
        const double y0 = y[0];
        const double mu = (y[T - 1] - y0) * inv_tm1;
        for (uint64_t t = 0; t < T; ++t) {
            yd[t] = y[t] - (y0 + (double)t * mu);
        }

        /* Forward solve L z = yd */
        z[0] = yd[0];
        z[1] = yd[1] - l1_arr[0] * z[0];
        for (uint64_t t = 2; t < T; ++t) {
            z[t] = yd[t] - l1_arr[t - 1] * z[t - 1] - l2_arr[t - 2] * z[t - 2];
        }

        /* Backward solve L^T tau_d = r * z, fused with c = yd - tau_d, tau = tau_d + ell(t) */
        double tp2 = r_arr[T - 1] * z[T - 1];
        tau[T - 1] = tp2 + (y0 + (double)(T - 1) * mu);
        c[T - 1] = yd[T - 1] - tp2;

        double tp1 = r_arr[T - 2] * z[T - 2] - l1_arr[T - 2] * tp2;
        tau[T - 2] = tp1 + (y0 + (double)(T - 2) * mu);
        c[T - 2] = yd[T - 2] - tp1;

        for (uint64_t t = T - 2; t-- > 0;) {
            double td = r_arr[t] * z[t] - l1_arr[t] * tp1 - l2_arr[t] * tp2;
            tau[t] = td + (y0 + (double)t * mu);
            c[t] = yd[t] - td;
            tp2 = tp1;
            tp1 = td;
        }
    }
    return 0;
}

static int run_hamilton(
    const double *Y,
    double *out_c,
    double *out_t,
    double *scratch,
    uint64_t N,
    uint64_t T,
    uint64_t h,
    uint64_t p
) {
    const uint64_t k = p + 1;
    const uint64_t t0 = h + p - 1;
    const uint64_t T_eff = T - t0;

    double *Q = scratch;
    double *R = Q + k * T_eff;
    double *qty = R + k * k;
    double *beta = qty + k;

    for (uint64_t s = 0; s < N; ++s) {
        const double *y = Y + s * T;
        double *c = out_c + s * T;
        double *tau = out_t + s * T;

        for (uint64_t t = 0; t < t0; ++t) {
            c[t] = NAN;
            tau[t] = NAN;
        }

        /* Build Q[:, 0] = 1, Q[:, j] = y[(p - j) + i] */
        for (uint64_t i = 0; i < T_eff; ++i) Q[i] = 1.0;
        for (uint64_t j = 1; j <= p; ++j) {
            double *qj = Q + j * T_eff;
            const double *src = y + (p - j);
            for (uint64_t i = 0; i < T_eff; ++i) qj[i] = src[i];
        }
        memset(R, 0, (size_t)(k * k) * sizeof(double));

        /* 2-Pass Iterated Modified Gram-Schmidt QR */
        for (uint64_t j = 0; j < k; ++j) {
            double *qj = Q + j * T_eff;
            double n0_sq = 0.0;
            for (uint64_t i = 0; i < T_eff; ++i) n0_sq += qj[i] * qj[i];
            double norm0 = sqrt(n0_sq);

            for (int pass = 0; pass < 2; ++pass) {
                for (uint64_t m = 0; m < j; ++m) {
                    const double *qm = Q + m * T_eff;
                    double dot = 0.0;
                    for (uint64_t i = 0; i < T_eff; ++i) dot += qm[i] * qj[i];
                    R[m * k + j] += dot;
                    for (uint64_t i = 0; i < T_eff; ++i) qj[i] -= dot * qm[i];
                }
            }

            double nf_sq = 0.0;
            for (uint64_t i = 0; i < T_eff; ++i) nf_sq += qj[i] * qj[i];
            double r_jj = sqrt(nf_sq);
            if (!(r_jj > 0.0) || !(r_jj > 1e-12 * norm0) || !isfinite(r_jj)) return 16;
            R[j * k + j] = r_jj;
            double inv_r = 1.0 / r_jj;
            for (uint64_t i = 0; i < T_eff; ++i) qj[i] *= inv_r;
        }

        /* Project y_dep onto Q */
        const double *y_dep = y + t0;
        for (uint64_t j = 0; j < k; ++j) {
            const double *qj = Q + j * T_eff;
            double acc = 0.0;
            for (uint64_t i = 0; i < T_eff; ++i) acc += qj[i] * y_dep[i];
            qty[j] = acc;
        }

        /* Back-substitution R * beta = qty */
        for (uint64_t j = k; j-- > 0;) {
            double acc = qty[j];
            for (uint64_t m = j + 1; m < k; ++m) acc -= R[j * k + m] * beta[m];
            beta[j] = acc / R[j * k + j];
        }

        /* Fitted trend and cycle */
        for (uint64_t i = 0; i < T_eff; ++i) {
            double fit = beta[0];
            for (uint64_t j = 1; j <= p; ++j) fit += beta[j] * y[(p - j) + i];
            tau[t0 + i] = fit;
            c[t0 + i] = y[t0 + i] - fit;
        }
    }
    return 0;
}

static int run_bk(
    const double *Y,
    double *out_c,
    double *out_t,
    double *scratch,
    uint64_t N,
    uint64_t T,
    double p_low,
    double p_high,
    uint64_t K
) {
    double *a = scratch;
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

    for (uint64_t s = 0; s < N; ++s) {
        const double *y = Y + s * T;
        double *c = out_c + s * T;
        double *tau = out_t + s * T;

        for (uint64_t t = 0; t < K; ++t) {
            c[t] = NAN;
            tau[t] = NAN;
            c[T - 1 - t] = NAN;
            tau[T - 1 - t] = NAN;
        }
        for (uint64_t t = K; t < T - K; ++t) {
            double acc = a[0] * y[t];
            for (uint64_t j = 1; j <= K; ++j) {
                acc += a[j] * (y[t - j] + y[t + j]);
            }
            c[t] = acc;
            tau[t] = y[t] - acc;
        }
    }
    return 0;
}

static int run_cf(
    const double *Y,
    double *out_c,
    double *out_t,
    double *scratch,
    uint64_t N,
    uint64_t T,
    double p_low,
    double p_high,
    uint64_t drift
) {
    double *B = scratch;
    double *Bt = B + T;
    double *x_buf = Bt + T;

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

    const double half_B0 = 0.5 * B[0];
    const double Bt_end = Bt[T - 1];
    const double inv_tm1 = 1.0 / (double)(T - 1);

    for (uint64_t s = 0; s < N; ++s) {
        const double *y = Y + s * T;
        double *c = out_c + s * T;
        double *tau = out_t + s * T;
        const double *x = y;

        if (drift) {
            const double mu = (y[T - 1] - y[0]) * inv_tm1;
            for (uint64_t t = 0; t < T; ++t) x_buf[t] = y[t] - (double)t * mu;
            x = x_buf;
        }

        /* t = 0 */
        double s0 = half_B0 * x[0] + Bt_end * x[T - 1];
        for (uint64_t k = 1; k < T - 1; ++k) s0 += B[k] * x[k];
        c[0] = s0;

        /* Interior t = 1 .. T - 2 */
        for (uint64_t t = 1; t < T - 1; ++t) {
            uint64_t f = T - 1 - t;
            double acc = Bt[t] * x[0] + Bt[f] * x[T - 1] + B[0] * x[t];
            uint64_t n_left = t - 1;
            uint64_t n_right = f - 1;
            uint64_t m = (n_left < n_right) ? n_left : n_right;
            for (uint64_t d = 1; d <= m; ++d) acc += B[d] * (x[t - d] + x[t + d]);
            for (uint64_t d = m + 1; d <= n_left; ++d) acc += B[d] * x[t - d];
            for (uint64_t d = m + 1; d <= n_right; ++d) acc += B[d] * x[t + d];
            c[t] = acc;
        }

        /* t = T - 1 */
        double sn = Bt_end * x[0] + half_B0 * x[T - 1];
        for (uint64_t k = 1; k < T - 1; ++k) sn += B[T - 1 - k] * x[k];
        c[T - 1] = sn;

        for (uint64_t t = 0; t < T; ++t) tau[t] = y[t] - c[t];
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
    size_t scratch_doubles = 0;
    if (ftype == 0) {
        if (!isfinite(pf0) || pf0 < 0.0) return 15;
        valid_start = 0;
        valid_obs = T;
        scratch_doubles = (size_t)(6 * T + 16);
    } else if (ftype == 1) {
        if (pu0 < 1 || pu1 < 1 || pu1 > 64 || pu0 >= T || T < pu0 + 2 * pu1) return 15;
        uint64_t t0 = pu0 + pu1 - 1;
        uint64_t T_eff = T - t0;
        uint64_t k = pu1 + 1;
        valid_start = t0;
        valid_obs = T_eff;
        scratch_doubles = (size_t)(k * T_eff + k * k + 2 * k + 16);
    } else if (ftype == 2) {
        if (!isfinite(pf0) || !isfinite(pf1) || pf0 < 2.0 || !(pf1 > pf0) || pu0 < 1 || pu0 >= T || T < 2 * pu0 + 1)
            return 15;
        valid_start = pu0;
        valid_obs = T - 2 * pu0;
        scratch_doubles = (size_t)(pu0 + 16);
    } else {
        if (!isfinite(pf0) || !isfinite(pf1) || pf0 < 2.0 || !(pf1 > pf0) || pu0 > 1) return 15;
        valid_start = 0;
        valid_obs = T;
        scratch_doubles = (size_t)(3 * T + 16);
    }

    size_t out_bytes = (size_t)(48ULL + 2ULL * N * T * 8ULL);
    void *out_buf = mmap(NULL, out_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) return 6;
    size_t scratch_bytes = scratch_doubles * sizeof(double) + 4096;
    void *scratch = mmap(NULL, scratch_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) return 6;

    double *out_c = (double *)((uint8_t *)out_buf + 48);
    double *out_t = out_c + N * T;

    uint64_t t0 = read_cntvct();
    int rc = 0;
    if (ftype == 0) {
        rc = run_hp(Y, out_c, out_t, (double *)scratch, N, T, pf0);
    } else if (ftype == 1) {
        rc = run_hamilton(Y, out_c, out_t, (double *)scratch, N, T, pu0, pu1);
    } else if (ftype == 2) {
        rc = run_bk(Y, out_c, out_t, (double *)scratch, N, T, pf0, pf1, pu0);
    } else {
        rc = run_cf(Y, out_c, out_t, (double *)scratch, N, T, pf0, pf1, pu0);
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
