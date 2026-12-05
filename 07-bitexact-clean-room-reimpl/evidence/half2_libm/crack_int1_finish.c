#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static inline float eval_horner(float x, const float c[5]) {
    float x2 = x * x;
    float p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), c[1]), c[0]);
    return fmaf(x, x2 * p, x);
}

int main(void) {
    float cur[5] = { u2f(0xbeaaaaa6), u2f(0x3e088701), u2f(0xbd5cb05b), u2f(0x3cadd2f6), u2f(0xbbd62487) };
    uint32_t u_lo = f2u(0.125f), u_hi = f2u(0.50f);

    // Collect ALL 307 misses + 50k stride points
    size_t cap = 100000;
    uint32_t *pts_u = malloc(cap * sizeof(uint32_t));
    uint32_t *pts_y = malloc(cap * sizeof(uint32_t));
    size_t npts = 0;
    for (uint32_t u = u_lo; u < u_hi; u++) {
        float x = u2f(u);
        uint32_t yr = f2u(tanhf(x));
        if ((u % 337) == 0 || f2u(eval_horner(x, cur)) != yr) {
            if (npts < cap) { pts_u[npts] = u; pts_y[npts] = yr; npts++; }
        }
    }
    printf("Test set: %zu points (includes all 307 misses)\n", npts);

    // Compute exact binned means for c4 projection
    const int NB = 60;
    double xs[60], ys[60];
    for (int i = 0; i < NB; i++) {
        double x0 = 0.125 + (0.375 * i) / NB, x1 = 0.125 + (0.375 * (i + 1)) / NB;
        uint32_t ua = f2u((float)x0), ub = f2u((float)x1);
        double sx = 0, se = 0; uint64_t cnt = 0;
        for (uint32_t u = ua; u < ub; u++) {
            float x = u2f(u);
            sx += (double)x;
            se += (double)tanhf(x) - tanh((double)x);
            cnt++;
        }
        xs[i] = sx / cnt;
        ys[i] = tanh(xs[i]) + se / cnt;
    }

    uint64_t best_m = 999999;
    float best_c[5] = {0};
    double c0 = (double)u2f(0xbeaaaaa6u);
    for (uint32_t uc1 = 0x3e088700u; uc1 <= 0x3e088702u; uc1++) {
        double c1 = (double)u2f(uc1);
        for (uint32_t uc2 = 0xbd5cb050u; uc2 <= 0xbd5cb068u; uc2++) {
            double c2 = (double)u2f(uc2);
            // Compute conditional LS c3
            double a00=0, a01=0, a11=0, b0=0, b1=0;
            for (int i = 0; i < NB; i++) {
                double x = xs[i], u = x*x, x3 = x*u;
                double y = ys[i] - x - x3 * (c0 + u * (c1 + u * c2));
                double p0 = x3 * u*u*u, p1 = p0 * u;
                a00 += p0*p0; a01 += p0*p1; a11 += p1*p1;
                b0 += p0*y; b1 += p1*y;
            }
            double c3_est = (a11*b0 - a01*b1) / (a00*a11 - a01*a01);
            uint32_t uc3_b = f2u((float)c3_est);
            for (int d3 = -40; d3 <= 40; d3++) {
                double c3 = (double)u2f(uc3_b + d3);
                double num = 0, den = 0;
                for (int i = 0; i < NB; i++) {
                    double x = xs[i], u = x*x, x3 = x*u;
                    double y = ys[i] - x - x3 * (c0 + u * (c1 + u * (c2 + u * c3)));
                    double p = x3 * u*u*u*u;
                    num += p*y; den += p*p;
                }
                uint32_t uc4_b = f2u((float)(num / den));
                for (int d4 = -12; d4 <= 12; d4++) {
                    float cf[5] = {(float)c0, (float)c1, (float)c2, (float)c3, u2f(uc4_b + d4)};
                    uint64_t m = 0;
                    for (size_t i = 0; i < npts; i++) {
                        if (f2u(eval_horner(u2f(pts_u[i]), cf)) != pts_y[i]) {
                            m++;
                            if (m >= best_m) break;
                        }
                    }
                    if (m < best_m) {
                        best_m = m;
                        for (int k = 0; k < 5; k++) best_c[k] = cf[k];
                        printf("  NEW BEST m=%llu: [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
                               best_m, f2u(cf[0]), f2u(cf[1]), f2u(cf[2]), f2u(cf[3]), f2u(cf[4]));
                        if (best_m == 0) {
                            uint64_t ex = 0;
                            for (uint32_t u = u_lo; u < u_hi; u++) {
                                if (f2u(eval_horner(u2f(u), cf)) != f2u(tanhf(u2f(u)))) { ex++; break; }
                            }
                            if (ex == 0) { printf("EXHAUSTIVE 0 / 16,777,216 HIT!\n"); goto done; }
                        }
                    }
                }
            }
        }
    }
done:
    {
        uint64_t ex = 0;
        for (uint32_t u = u_lo; u < u_hi; u++) {
            if (f2u(eval_horner(u2f(u), best_c)) != f2u(tanhf(u2f(u)))) ex++;
        }
        printf("EXHAUSTIVE [0.125, 0.50): misses = %llu / %u\n", ex, u_hi - u_lo);
        for (int k = 0; k < 5; k++) printf("  c[%d] = %.9g (0x%08x)\n", k, best_c[k], f2u(best_c[k]));
    }
    free(pts_u); free(pts_y);
    return 0;
}
