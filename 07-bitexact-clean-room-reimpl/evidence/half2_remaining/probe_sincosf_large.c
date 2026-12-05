#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double S3 = -0x1.55554526896fcp-3;
static const double S5 =  0x1.11073afcc5e7dp-7;
static const double S7 = -0x1.9943e0dfb6049p-13;

static const double C2 = -0x1.ffffffcb821fcp-2;
static const double C4 =  0x1.55553c786501dp-5;
static const double C6 = -0x1.6c07f15ea2eebp-10;
static const double C8 =  0x1.99169ef92cbb4p-16;

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;

static inline double eval_S(double r) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, S7, S5), S3), r);
}
static inline double eval_C(double r) {
    double r2 = r * r;
    return fma(r2, fma(r2, fma(r2, fma(r2, C8, C6), C4), C2), 1.0);
}

static inline float my_sinf_cw2(float x) {
    double dx = (double)x;
    double qd = rint(dx * INV_PIO2);
    int64_t q = (int64_t)qd;
    double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
    double res = (q & 1) ? eval_C(r) : eval_S(r);
    if (q & 2) res = -res;
    return (float)res;
}
static inline float my_cosf_cw2(float x) {
    double dx = (double)x;
    double qd = rint(dx * INV_PIO2);
    int64_t q = (int64_t)qd;
    double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
    double res = (q & 1) ? eval_S(r) : eval_C(r);
    if ((q + 1) & 2) res = -res;
    return (float)res;
}

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;
    double (*volatile p_sin)(double) = sin;
    double (*volatile p_cos)(double) = cos;

    /* 1. Find exact transition in exp=6 [64, 128) for sinf */
    uint32_t first_sin_diff = 0, last_sin_ok = 0;
    int diffs_exp6 = 0;
    for (uint32_t u = 0x42800000u; u < 0x43000000u; u++) {
        float x = u2f(u);
        float a = p_sinf(x);
        float m = my_sinf_cw2(x);
        if (f2u(a) != f2u(m)) {
            if (!first_sin_diff) first_sin_diff = u;
            diffs_exp6++;
            if (diffs_exp6 <= 10) {
                float d = (float)p_sin((double)x);
                printf("sin exp=6 diff u=%08x x=%.8g: apple=%08x (%.9g) cw2=%08x d64=%08x diff_vs_d64=%d\n",
                       u, x, f2u(a), a, f2u(m), f2u(d), (int)(f2u(a)-f2u(d)));
            }
        } else {
            last_sin_ok = u;
        }
    }
    printf("sin exp=6: first_diff=%08x (%.9g), total_diffs=%d\n",
           first_sin_diff, u2f(first_sin_diff), diffs_exp6);

    /* 2. Check sinf in exp=7 [128, 256) vs d64 and vs cw2 */
    int sin_e7_cw2 = 0, sin_e7_d64 = 0, sin_e7_max_err = 0;
    for (uint32_t u = 0x43000000u; u < 0x43020000u; u++) {
        float x = u2f(u);
        float a = p_sinf(x);
        float m = my_sinf_cw2(x);
        float d = (float)p_sin((double)x);
        if (f2u(a) != f2u(m)) sin_e7_cw2++;
        if (f2u(a) != f2u(d)) {
            sin_e7_d64++;
            if (sin_e7_d64 <= 10) {
                printf("sin exp=7 vs d64 u=%08x x=%.9g: apple=%08x d64=%08x (err=%d)\n",
                       u, x, f2u(a), f2u(d), (int)(f2u(a)-f2u(d)));
            }
        }
        int err = abs((int)(f2u(a) - f2u(d)));
        if (err > sin_e7_max_err) sin_e7_max_err = err;
    }
    printf("sin exp=7 (131072): vs cw2=%d, vs d64=%d (max_ulp=%d)\n", sin_e7_cw2, sin_e7_d64, sin_e7_max_err);

    /* 3. Check cosf around exp=25,26,27 */
    for (int e = 24; e <= 28; e++) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int c_cw2 = 0, c_d64 = 0, s_cw2 = 0, s_d64 = 0;
        uint32_t first_c = 0;
        for (uint32_t k = 0; k < 100000; k++) {
            uint32_t u = base + k * 83;
            float x = u2f(u);
            float ca = p_cosf(x), cm = my_cosf_cw2(x), cd = (float)p_cos((double)x);
            float sa = p_sinf(x), sm = my_sinf_cw2(x), sd = (float)p_sin((double)x);
            if (f2u(ca) != f2u(cm)) { c_cw2++; if (!first_c) first_c = u; }
            if (f2u(ca) != f2u(cd)) c_d64++;
            if (f2u(sa) != f2u(sm)) s_cw2++;
            if (f2u(sa) != f2u(sd)) s_d64++;
        }
        printf("exp=%2d: sin(cw2=%5d d64=%5d) cos(cw2=%5d d64=%5d first_c=%08x)\n",
               e, s_cw2, s_d64, c_cw2, c_d64, first_c);
    }

    /* 4. Print the 3 sinf & 5 cosf diffs in [pi/4, 2*pi] */
    printf("\n--- [pi/4, 2*pi] diffs ---\n");
    int sd = 0, cd = 0;
    for (uint32_t u = 0x3f490fdcu; u <= 0x40c90fdbu; u++) {
        float x = u2f(u);
        float sa = p_sinf(x), sm = my_sinf_cw2(x);
        if (f2u(sa) != f2u(sm)) {
            sd++;
            double dx = (double)x;
            double qd = rint(dx * INV_PIO2);
            double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
            printf("sin diff #%d: u=%08x q=%.0f r=%.17g apple=%08x cw2=%08x d64=%08x\n",
                   sd, u, qd, r, f2u(sa), f2u(sm), f2u((float)p_sin(dx)));
        }
        float ca = p_cosf(x), cm = my_cosf_cw2(x);
        if (f2u(ca) != f2u(cm)) {
            cd++;
            double dx = (double)x;
            double qd = rint(dx * INV_PIO2);
            double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
            printf("cos diff #%d: u=%08x q=%.0f r=%.17g apple=%08x cw2=%08x d64=%08x\n",
                   cd, u, qd, r, f2u(ca), f2u(cm), f2u((float)p_cos(dx)));
        }
    }
    return 0;
}
