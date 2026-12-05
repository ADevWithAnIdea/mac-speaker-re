#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static inline float eval_p0(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}
static inline float eval_p15(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r2, fmaf(r, c[5], c[4]), fmaf(r, c[3], c[2])), c[1]), c[0]);
    return fmaf(r2, p, r);
}
static inline float eval_pA(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r2, c[5], fmaf(r, c[4], c[3])), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));

    // Exact binned means on [-0.346, +0.346] for clean 1D projection!
    const int NB = 140;
    double xs[140], ys[140];
    int nbins = 0;
    for (int i = 0; i < NB; i++) {
        double xa = -0.346 + 0.692 * i / NB;
        double xb = -0.346 + 0.692 * (i + 1) / NB;
        if (fabs(xa) < 0.005 || fabs(xb) < 0.005) continue;
        uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
        if (xa < 0) { uint32_t t = ua; ua = ub; ub = t; }
        double se = 0, sx = 0; uint64_t cnt = 0;
        for (uint32_t u = ua; u < ub; u += CHUNK) {
            int k = (ub - u < (uint32_t)CHUNK) ? (int)(ub - u) : CHUNK;
            for (int j = 0; j < k; j++) in[j] = u2f(u + j);
            vvexpm1f(ym, in, &k);
            for (int j = 0; j < k; j++) {
                se += (double)ym[j] - expm1((double)in[j]);
                sx += (double)in[j];
                cnt++;
            }
        }
        xs[nbins] = sx / cnt;
        ys[nbins] = expm1(xs[nbins]) + se / cnt;
        nbins++;
    }

    // Collect ALL current misses on [-0.34657359, +0.34657359] (|r| >= 0.01) + 40k random points
    float init_c[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9be), u2f(0x3c08892d), u2f(0x3ab745ad), u2f(0x395045f3) };
    size_t cap = 200000;
    uint32_t *pts_u = malloc(cap * sizeof(uint32_t));
    uint32_t *pts_y = malloc(cap * sizeof(uint32_t));
    size_t npts = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? f2u(0.01f) : f2u(-0.01f);
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        for (uint32_t u = a; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                if (f2u(eval_p0(in[i], init_c)) != f2u(ym[i]) || ((u + i) % 1009 == 0)) {
                    if (npts < cap) { pts_u[npts] = u + i; pts_y[npts] = f2u(ym[i]); npts++; }
                }
            }
        }
    }
    printf("Test set: %zu points\n", npts);

    // Decoupled search! First sweep ODD (c3, c5, c7) while holding even (c4, c6) at initial LS,
    // then sweep EVEN (c4, c6), then repeat 2 rounds!
    for (int mode = 0; mode < 3; mode++) {
        float bc[6];
        for (int k = 0; k < 6; k++) bc[k] = init_c[k];
        uint64_t best_m = npts + 1;

        for (int round = 0; round < 3; round++) {
            // 1. Optimize ODD (u3 in {0x3e2aaaaa, 0x3e2aaaab}, u5 in [-60..+60] around 0x3c088900, project u7 and search +-80!)
            for (uint32_t u3 = 0x3e2aaaa9u; u3 <= 0x3e2aaaabu; u3++) {
                double c3 = (double)u2f(u3);
                double c4 = (double)bc[2], c6 = (double)bc[4];
                // Compute LS c5 for this c3
                double a00=0,a01=0,a11=0,b0=0,b1=0;
                for (int i = 0; i < nbins; i++) {
                    double u = xs[i], u2 = u*u, y = ys[i] - u - u2*(0.5 + u*(c3 + u*(c4 + u*u*c6)));
                    double v0 = u2*u2*u, v1 = v0*u2;
                    a00+=v0*v0; a01+=v0*v1; a11+=v1*v1; b0+=v0*y; b1+=v1*y;
                }
                double c5_ls = (a11*b0 - a01*b1) / (a00*a11 - a01*a01);
                uint32_t u5_ls = f2u((float)c5_ls);
                for (int d5 = -60; d5 <= 60; d5++) {
                    double c5 = (double)u2f(u5_ls + d5);
                    double num=0, den=0;
                    for (int i = 0; i < nbins; i++) {
                        double u = xs[i], u2 = u*u, y = ys[i] - u - u2*(0.5 + u*(c3 + u*(c4 + u*(c5 + u*c6))));
                        double v = u2*u2*u2*u;
                        num += v*y; den += v*v;
                    }
                    uint32_t u7_ls = f2u((float)(num / den));
                    for (int d7 = -20; d7 <= 20; d7++) {
                        float tc[6] = {0.5f, (float)c3, bc[2], (float)c5, bc[4], u2f(u7_ls + d7)};
                        uint64_t m = 0;
                        for (size_t i = 0; i < npts; i++) {
                            float x = u2f(pts_u[i]);
                            float y = (mode==0)?eval_p0(x,tc):(mode==1)?eval_p15(x,tc):eval_pA(x,tc);
                            if (f2u(y) != pts_y[i]) { m++; if (m >= best_m) break; }
                        }
                        if (m < best_m) {
                            best_m = m;
                            for (int k = 0; k < 6; k++) bc[k] = tc[k];
                        }
                    }
                }
            }
            // 2. Optimize EVEN (u4 in [-10..+10] around 0x3d2aa9c0, project u6 and search +-30!)
            {
                double c3 = (double)bc[1], c5 = (double)bc[3], c7 = (double)bc[5];
                for (int d4 = -10; d4 <= 10; d4++) {
                    double c4 = (double)u2f(0x3d2aa9c0u + d4);
                    double num=0, den=0;
                    for (int i = 0; i < nbins; i++) {
                        double u = xs[i], u2 = u*u, y = ys[i] - u - u2*(0.5 + u*(c3 + u*(c4 + u*(c5 + u*u*c7))));
                        double v = u2*u2*u2;
                        num += v*y; den += v*v;
                    }
                    uint32_t u6_ls = f2u((float)(num / den));
                    for (int d6 = -30; d6 <= 30; d6++) {
                        float tc[6] = {0.5f, bc[1], (float)c4, bc[3], u2f(u6_ls + d6), bc[5]};
                        uint64_t m = 0;
                        for (size_t i = 0; i < npts; i++) {
                            float x = u2f(pts_u[i]);
                            float y = (mode==0)?eval_p0(x,tc):(mode==1)?eval_p15(x,tc):eval_pA(x,tc);
                            if (f2u(y) != pts_y[i]) { m++; if (m >= best_m) break; }
                        }
                        if (m < best_m) {
                            best_m = m;
                            for (int k = 0; k < 6; k++) bc[k] = tc[k];
                        }
                    }
                }
            }
            printf("  mode %d round %d: best_m = %llu / %zu | [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
                   mode, round, best_m, npts, f2u(bc[0]), f2u(bc[1]), f2u(bc[2]), f2u(bc[3]), f2u(bc[4]), f2u(bc[5]));
            if (best_m == 0) break;
        }
    }

    free(in); free(ym); free(pts_u); free(pts_y);
    return 0;
}
