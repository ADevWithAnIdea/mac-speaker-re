#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double F_S3 = -0x1.55554526896fcp-3;
static const double F_S5 =  0x1.11073afcc5e7dp-7;
static const double F_S7 = -0x1.9943e0dfb6049p-13;
static const double F_C2 = -0x1.ffffffcb821fcp-2;
static const double F_C4 =  0x1.55553c786501dp-5;
static const double F_C6 = -0x1.6c07f15ea2eebp-10;
static const double F_C8 =  0x1.99169ef92cbb4p-16;

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;

static const double L_S3 = -0x1.55553c1e9b3cap-3;
static const double L_S5 =  0x1.110c755fcd6a1p-7;
static const double L_S7 = -0x1.9f085097a111ep-13;
static const double L_S9 =  0x1.5869c5bb8f2cdp-19;
static const double PI_D =  0x1.921fb54442d18p+1;

static inline double eval_S7(double r) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), r);
}
static inline double eval_C8(double r) {
    double r2 = r * r;
    return fma(r2, fma(r2, fma(r2, fma(r2, F_C8, F_C6), F_C4), F_C2), 1.0);
}
static inline double eval_S9(double t) {
    double t2 = t * t;
    return fma(t * t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t);
}

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;

    /* 1. Inspect ALL fast-path sinf diffs in [0, 120.0f] */
    int fs_s = 0, fs_c = 0;
    printf("=== Fast-path sinf diffs [0, 120] ===\n");
    for (uint32_t u = 0x3f490fdcu; u <= 0x42f00000u; u++) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        double res = (q & 1) ? eval_C8(r) : eval_S7(r);
        if (q & 2) res = -res;
        float a = p_sinf(x);
        if (f2u((float)res) != f2u(a)) {
            if (q & 1) fs_c++; else fs_s++;
            double mid = 0.5 * ((double)a + (double)(float)res);
            printf("  u=%08x q=%lld(%s) r=%+.12f res-mid=%+.3e\n",
                   u, (long long)q, (q&1)?"C":"S", r, res - mid);
        }
    }
    printf("Total fast-path sinf diffs: S-branch=%d, C-branch=%d\n", fs_s, fs_c);

    /* 2. Inspect fast-path cosf diffs across [pi/4, 2^26) */
    int fc_s = 0, fc_c = 0, fc_exp[27] = {0};
    printf("\n=== Fast-path cosf diffs sample [pi/4, 2^26) ===\n");
    for (uint32_t u = 0x3f490fdcu; u < 0x4c800000u; u++) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        double res = (q & 1) ? eval_S7(r) : eval_C8(r);
        if ((q + 1) & 2) res = -res;
        float a = p_cosf(x);
        if (f2u((float)res) != f2u(a)) {
            int e = (int)(u >> 23) - 127;
            if (e >= 0 && e < 27) fc_exp[e]++;
            if (q & 1) fc_s++; else fc_c++;
            if (fc_s + fc_c <= 20) {
                double mid = 0.5 * ((double)a + (double)(float)res);
                printf("  u=%08x e=%2d q=%lld(%s) r=%+.12f res-mid=%+.3e\n",
                       u, e, (long long)q, (q&1)?"S":"C", r, res - mid);
            }
        }
    }
    printf("Total fast-path cosf diffs: S-branch=%d, C-branch=%d\n", fc_s, fc_c);
    printf("By exp: ");
    for (int e = 0; e < 26; e++) if (fc_exp[e]) printf("e%d:%d ", e, fc_exp[e]);
    printf("\n");

    /* 3. Inspect large-path sinf diffs in exp=32..35 in detail */
    printf("\n=== Large-path sinf diffs in exp=32..33 ===\n");
    int ld = 0;
    for (uint32_t u = 0x4f800000u; u < 0x50800000u; u++) {
        float x = u2f(u);
        int e = (int)(u >> 23) - 127;
        int idx = (e - 23) >> 1;
        double dx = (double)x;
        double q_hi = dx * INVPI_HI[idx];
        double q = rint(q_hi);
        double frac = fma(dx, INVPI_LO[idx], q_hi - q);
        double t = frac * PI_D;
        if (((int64_t)q) & 1) t = -t;
        double res = eval_S9(t);
        float a = p_sinf(x);
        if (f2u((float)res) != f2u(a)) {
            ld++;
            double mid = 0.5 * ((double)a + (double)(float)res);
            if (ld <= 20)
                printf("  u=%08x e=%d t=%+.12f res-mid=%+.3e (apple=%08x mine=%08x)\n",
                       u, e, t, res - mid, f2u(a), f2u((float)res));
        }
    }
    printf("Total large-path sinf diffs in exp=32..33 (16.77M): %d\n", ld);
    return 0;
}
