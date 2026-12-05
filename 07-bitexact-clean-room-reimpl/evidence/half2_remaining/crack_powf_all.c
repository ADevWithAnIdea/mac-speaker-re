#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct { double a[5]; double b; } Ineq;

static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[5][5];
    memset(P, 0, sizeof(P));
    for (int i = 0; i < d; i++) P[i][i] = rad[i] * rad[i];
    for (int it = 0; it < max_iter; it++) {
        int worst = -1;
        double max_viol = 0.0;
        for (int k = 0; k < n_ineq; k++) {
            double s = 0.0;
            for (int i = 0; i < d; i++) s += ineqs[k].a[i] * x[i];
            double v = s - ineqs[k].b;
            if (v > max_viol) { max_viol = v; worst = k; }
        }
        if (worst < 0) return it;
        const double *a = ineqs[worst].a;
        double Pa[5] = {0};
        double aPa = 0.0;
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) Pa[i] += P[i][j] * a[j];
            aPa += a[i] * Pa[i];
        }
        if (aPa <= 0.0) return -1;
        double sq = sqrt(aPa);
        double alpha = max_viol / sq;
        if (alpha >= 1.0) return -1;
        double step = (1.0 + d * alpha) / (d + 1.0);
        for (int i = 0; i < d; i++) x[i] -= step * Pa[i] / sq;
        double c1 = (double)(d * d) / (double)(d * d - 1) * (1.0 - alpha * alpha);
        double c2 = 2.0 * (1.0 + d * alpha) / ((d + 1.0) * (1.0 + alpha));
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                P[i][j] = c1 * (P[i][j] - c2 * Pa[i] * Pa[j] / aPa);
    }
    return -2;
}

static uint64_t rng_s = 0xfeedfacecafebeefULL;
static inline uint32_t xorshift32(void) {
    uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

int main(void) {
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_log2)(double) = log2;

    /* 0. Check special fast-path y values on [1, 2) */
    int d_m1 = 0, d_p1 = 0, d_2 = 0, d_m2 = 0, d_h = 0, d_x1 = 0;
    for (uint32_t u = 0x3f800000u; u < 0x40000000u; u += 101) {
        float x = u2f(u);
        if (f2u(p_powf(x,  1.0f)) != u) d_p1++;
        if (f2u(p_powf(x, -1.0f)) != f2u(1.0f / x)) d_m1++;
        if (f2u(p_powf(x,  2.0f)) != f2u(x * x)) d_2++;
        if (f2u(p_powf(x, -2.0f)) != f2u(1.0f / (x * x))) d_m2++;
        if (f2u(p_powf(x,  0.5f)) != f2u(sqrtf(x))) d_h++;
        if (f2u(p_powf(1.0f, x))  != 0x3f800000u) d_x1++;
    }
    printf("Special y checks: y=1:%d y=-1:%d y=2:%d y=-2:%d y=0.5:%d x=1:%d\n",
           d_p1, d_m1, d_2, d_m2, d_h, d_x1);

    double EXP2_T[128], INVC[128], LOG2_T[128];
    for (int j = 0; j < 128; j++) {
        EXP2_T[j] = p_exp2((double)j / 128.0);
        double c = 1.0 + (double)j / 128.0;
        INVC[j] = 1.0 / c;
        LOG2_T[j] = p_log2(c);
    }

    /* 1. Tighten E1, E2 using ALL diffs + tight points on y in [0.5, 1.0) and [-1, -0.5) */
    double E1 = 0x1.62e4453e23d98p-1, E2 = 0x1.ebfbdf095d509p-3;
    int cap = 200000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    for (uint32_t u = 0x3f000000u; u < 0x3f800000u && n + 4 <= cap; u++) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            double dy = (double)y, kd = rint(dy * 128.0);
            int64_t k = (int64_t)kd;
            double r = dy - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double v = scale * fma(r, fma(r, E2, E1), 1.0);
            float a = p_powf(2.0f, y);
            int diff = (f2u((float)v) != f2u(a));
            if (diff || ((u & 0x3ff) == 0)) {
                double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) / scale - 1.0;
                double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) / scale - 1.0;
                double cur = fma(r, fma(r, E2, E1), 0.0);
                if (diff || cur < lo + 5e-11 || cur > hi - 5e-11) {
                    ineqs[n++] = (Ineq){{ r, r*r, 0, 0, 0 }, hi};
                    ineqs[n++] = (Ineq){{ -r, -r*r, 0, 0, 0 }, -lo};
                }
            }
        }
    }
    double e2v[5] = { E1, E2, 0, 0, 0 }, re2[5] = { 1e-8, 1e-6, 0, 0, 0 };
    int ite = solve_ellipsoid(2, e2v, re2, ineqs, n, 30000);
    printf("Tightened E1,E2 (n=%d, it=%d): E1=%a E2=%a\n", n, ite, e2v[0], e2v[1]);
    if (ite >= 0) { E1 = e2v[0]; E2 = e2v[1]; }

    /* Verify powf(2.0f, y) across ALL [-149, 128] (including subnormal outputs!) */
    int d_p2_norm = 0, d_p2_sub = 0;
    for (uint32_t u = 0x38000000u; u < 0x43160000u; u += 17) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            if (y >= 128.0f || y < -150.0f) continue;
            double dy = (double)y, kd = rint(dy * 128.0);
            int64_t k = (int64_t)kd;
            double r = dy - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double v = scale * fma(r, fma(r, E2, E1), 1.0);
            float a = p_powf(2.0f, y);
            if (f2u((float)v) != f2u(a)) {
                if (y < -126.0f) {
                    d_p2_sub++;
                    if (d_p2_sub <= 5) printf("  sub diff y=%.6f a=%08x m=%08x\n", y, f2u(a), f2u((float)v));
                } else {
                    d_p2_norm++;
                    if (d_p2_norm <= 5) printf("  norm diff y=%.6f a=%08x m=%08x\n", y, f2u(a), f2u((float)v));
                }
            }
        }
    }
    printf("Verify powf(2, y) [-150, 128) (~10M): norm_diffs=%d, sub_diffs=%d\n", d_p2_norm, d_p2_sub);

    /* 2. Tighten L1..L4 on ALL x in [1, 2) using y = 128.0f AND y = 64.0f (covers ALL j=0..127!) */
    double L1 = 0x1.71547652ac33ep+0, L2 = -0x1.7154764382e71p-1;
    double L3 = 0x1.ec7211f002bfap-2, L4 = -0x1.71cff14385101p-2;
    n = 0;
    for (uint32_t u = 0x3f800000u; u < 0x40000000u && n + 2 <= cap; u++) {
        float x = u2f(u);
        uint32_t mant = u & 0x7fffffu;
        int j = (int)((mant + 0x8000u) >> 16), e = 0;
        double m = (double)x;
        if (j == 128) { j = 0; e = 1; m *= 0.5; }
        double r = fma(m, INVC[j], -1.0);
        double poly = r * fma(r, fma(r, fma(r, L4, L3), L2), L1);
        double l2x = (double)e + (LOG2_T[j] + poly);
        double y = (u < 0x3fc00000u) ? 128.0 : 100.0;
        double t = y * l2x;
        double kd = rint(t * 128.0); int64_t k = (int64_t)kd;
        double re = t - kd * (1.0 / 128.0);
        double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
        double v = scale * fma(re, fma(re, E2, E1), 1.0);
        float a = p_powf(x, (float)y);
        int diff = (f2u((float)v) != f2u(a));
        if (diff || ((u & 0x7f) == 0)) {
            double hi_a = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
            double lo_a = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
            double deriv = scale * (E1 + 2.0 * E2 * re);
            double t_hi = t + (hi_a - v) / deriv;
            double t_lo = t + (lo_a - v) / deriv;
            double p_hi = t_hi / y - (double)e - LOG2_T[j];
            double p_lo = t_lo / y - (double)e - LOG2_T[j];
            if (diff || poly < p_lo + 1e-11 || poly > p_hi - 1e-11) {
                double r2 = r*r, r3 = r2*r, r4 = r2*r2;
                ineqs[n++] = (Ineq){{ r, r2, r3, r4, 0 }, p_hi};
                ineqs[n++] = (Ineq){{ -r, -r2, -r3, -r4, 0 }, -p_lo};
            }
        }
    }
    double lv[5] = { L1, L2, L3, L4, 0 }, rlv[5] = { 1e-7, 1e-5, 1e-3, 1e-1, 0 };
    int itl = solve_ellipsoid(4, lv, rlv, ineqs, n, 60000);
    printf("\nTightened L1..L4 (n=%d, it=%d):\n  L1=%a\n  L2=%a\n  L3=%a\n  L4=%a\n",
           n, itl, lv[0], lv[1], lv[2], lv[3]);
    if (itl >= 0) { L1 = lv[0]; L2 = lv[1]; L3 = lv[2]; L4 = lv[3]; }

    /* 3. Stress test on 2,000,000 random positive (x, y) + ALL powf(10.0f, y) in [-45, 39]! */
    int d_rand = 0, d_10 = 0;
    for (int i = 0; i < 2000000; i++) {
        uint32_t ux = ((1u + (xorshift32() % 253u)) << 23) | (xorshift32() & 0x7fffffu);
        float x = u2f(ux);
        double lx_approx = p_log2((double)x);
        double ymax = 125.0 / (fabs(lx_approx) + 0.05);
        if (ymax > 1000.0) ymax = 1000.0;
        float y = (float)((((double)xorshift32() / 4294967296.0) * 2.0 - 1.0) * ymax);
        if (y == 0.0f || y == 1.0f) continue;

        uint32_t mant = ux & 0x7fffffu;
        int j = (int)((mant + 0x8000u) >> 16);
        int e = (int)(ux >> 23) - 127;
        double m = (double)u2f(0x3f800000u | mant);
        if (j == 128) { j = 0; e += 1; m *= 0.5; }
        double r = fma(m, INVC[j], -1.0);
        double poly = r * fma(r, fma(r, fma(r, L4, L3), L2), L1);
        double l2x = (double)e + (LOG2_T[j] + poly);
        double t = (double)y * l2x;
        double kd = rint(t * 128.0); int64_t k = (int64_t)kd;
        double re = t - kd * (1.0 / 128.0);
        double v = ldexp(EXP2_T[k & 127], (int)(k >> 7)) * fma(re, fma(re, E2, E1), 1.0);
        float a = p_powf(x, y);
        if (f2u((float)v) != f2u(a)) {
            d_rand++;
            if (d_rand <= 10)
                printf("  rand diff: x=%.9g (%08x) y=%.9g (%08x) a=%08x m=%08x t=%.6f\n",
                       x, ux, y, f2u(y), f2u(a), f2u((float)v), t);
        }
    }
    /* powf(10.0f, y) across y in [-45, 38.5] */
    uint32_t u10 = f2u(10.0f);
    uint32_t m10 = u10 & 0x7fffffu;
    int j10 = (int)((m10 + 0x8000u) >> 16), e10 = (int)(u10 >> 23) - 127;
    double r10 = fma((double)u2f(0x3f800000u | m10), INVC[j10], -1.0);
    double l2_10 = (double)e10 + (LOG2_T[j10] + r10 * fma(r10, fma(r10, fma(r10, L4, L3), L2), L1));
    for (uint32_t u = 0x35000000u; u < 0x421a0000u; u += 13) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            if (y == 1.0f || y < -45.0f || y > 38.5f) continue;
            double t = (double)y * l2_10;
            double kd = rint(t * 128.0); int64_t k = (int64_t)kd;
            double re = t - kd * (1.0 / 128.0);
            double v = ldexp(EXP2_T[k & 127], (int)(k >> 7)) * fma(re, fma(re, E2, E1), 1.0);
            if (f2u((float)v) != f2u(p_powf(10.0f, y))) d_10++;
        }
    }
    printf("STRESS: 2M random (x,y) diffs = %d / 2000000, powf(10, y) [-45,38.5] diffs = %d\n", d_rand, d_10);
    return 0;
}
