#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// PART 1: Crack tanhf on [0, 0.125)!
static void crack_tanhf_small(void) {
    printf("=== PART 1: CRACKING TANHF ON [0, 0.125) ===\n");
    // Collect near-midpoint / differing points in [0.001, 0.125)
    // Wait: we can sample ~500k points or collect ALL diffs + near-midpoints!
    // Let's collect ALL points where tanhf(x) != (float)tanh(x) PLUS 200k near-midpoints (every 100th).
    uint32_t u_lo = f2u(0.001f);
    uint32_t u_hi = f2u(0.125f); // exclusive
    size_t cap = 4000000;
    uint32_t *pts_u = malloc(cap * sizeof(uint32_t));
    uint32_t *pts_y = malloc(cap * sizeof(uint32_t));
    size_t npts = 0;

    // Sample stride 10 across [0.001, 0.125) for near-midpoints within 0.15 ULP
    for (uint32_t u = u_lo; u < u_hi; u += 7) {
        float x = u2f(u);
        double ref = tanh((double)x);
        float rf = (float)ref;
        uint32_t urf = f2u(rf);
        int eb = (int)((urf >> 23) & 0xff);
        double ulp = ldexp(1.0, eb - 127 - 23);
        double d = fabs(ref - (double)rf);
        if (d > 0.34 * ulp) {
            if (npts < cap) {
                pts_u[npts] = u;
                pts_y[npts] = f2u(tanhf(x));
                npts++;
            }
        }
    }
    printf("Collected %zu near-midpoint points on [0.001, 0.125)\n", npts);

    // First fit in double: x + x^3 * (c3 + c5 * x^2)
    double c3 = -1.0/3.0, c5 = 2.0/15.0;
    uint64_t best = npts + 1;
    double step3 = 1e-4, step5 = 1e-2;
    for (int iter = 0; iter < 100; iter++) {
        int imp = 0;
        for (int dir = -1; dir <= 1; dir += 2) {
            double t3 = c3 + dir * step3;
            uint64_t m = 0;
            for (size_t i = 0; i < npts; i++) {
                double x = (double)u2f(pts_u[i]);
                double x2 = x * x;
                double y = x + (x * x2) * (t3 + c5 * x2);
                if (f2u((float)y) != pts_y[i]) m++;
            }
            if (m < best) { best = m; c3 = t3; imp = 1; }
        }
        for (int dir = -1; dir <= 1; dir += 2) {
            double t5 = c5 + dir * step5;
            uint64_t m = 0;
            for (size_t i = 0; i < npts; i++) {
                double x = (double)u2f(pts_u[i]);
                double x2 = x * x;
                double y = x + (x * x2) * (c3 + t5 * x2);
                if (f2u((float)y) != pts_y[i]) m++;
            }
            if (m < best) { best = m; c5 = t5; imp = 1; }
        }
        if (!imp) { step3 *= 0.5; step5 *= 0.5; }
        if (step3 < 1e-12 && step5 < 1e-10) break;
    }
    printf("Double deg-5 fit: misses = %llu / %zu\n", best, npts);
    printf("  c3 = %.12g (float: %.9g = 0x%08x)\n", c3, (float)c3, f2u((float)c3));
    printf("  c5 = %.12g (float: %.9g = 0x%08x)\n", c5, (float)c5, f2u((float)c5));

    // Now test float32 variants around (float)c3, (float)c5!
    float fc3 = (float)c3, fc5 = (float)c5;
    for (int mode = 0; mode < 4; mode++) {
        uint64_t m = 0;
        for (size_t i = 0; i < npts; i++) {
            float x = u2f(pts_u[i]);
            float x2 = x * x;
            float x3 = x * x2;
            float y;
            if (mode == 0) y = fmaf(x3, fmaf(fc5, x2, fc3), x);
            else if (mode == 1) y = fmaf(x, x2 * fmaf(fc5, x2, fc3), x);
            else if (mode == 2) y = x + x3 * (fc3 + fc5 * x2);
            else y = fmaf(x2, fc5, fc3) * x3 + x;
            if (f2u(y) != pts_y[i]) m++;
        }
        printf("  f32 mode %d initial misses = %llu / %zu\n", mode, m, npts);
    }

    // Refine fc3, fc5 in float32 ULPs for mode 0 (fmaf(x3, fmaf(fc5, x2, fc3), x)) and mode 1!
    for (int mode = 0; mode < 3; mode++) {
        uint32_t u3 = f2u(fc3), u5 = f2u(fc5);
        uint64_t best_m = npts + 1;
        int32_t step = 1024;
        while (step >= 1) {
            int imp = 0;
            for (int d3 = -1; d3 <= 1; d3++) {
                for (int d5 = -1; d5 <= 1; d5++) {
                    if (d3 == 0 && d5 == 0 && best_m <= npts) continue;
                    float t3 = u2f(u3 + d3 * step);
                    float t5 = u2f(u5 + d5 * step);
                    uint64_t m = 0;
                    for (size_t i = 0; i < npts; i++) {
                        float x = u2f(pts_u[i]);
                        float x2 = x * x;
                        float x3 = x * x2;
                        float y;
                        if (mode == 0) y = fmaf(x3, fmaf(t5, x2, t3), x);
                        else if (mode == 1) y = fmaf(x, x2 * fmaf(t5, x2, t3), x);
                        else y = x + x3 * (t3 + t5 * x2);
                        if (f2u(y) != pts_y[i]) m++;
                    }
                    if (m < best_m) { best_m = m; u3 += d3 * step; u5 += d5 * step; imp = 1; }
                }
            }
            if (!imp) step >>= 1;
        }
        printf("  f32 mode %d OPT: misses = %llu / %zu  c3=%.9g (0x%08x)  c5=%.9g (0x%08x)\n",
               mode, best_m, npts, u2f(u3), u3, u2f(u5), u5);
    }

    free(pts_u);
    free(pts_y);
}

// PART 2: Inspect [0.125, 0.75) around 0.25, 0.50, and also sample mean(tanhf(x) - tanh(x)) at 200 points!
static void inspect_mid_tanhf(void) {
    printf("\n=== PART 2: BREAKPOINT CHECK AROUND 0.25 AND 0.50 ===\n");
    double centers[] = {0.25, 0.50};
    for (int ci = 0; ci < 2; ci++) {
        double c = centers[ci];
        printf("Around %.2f:\n", c);
        for (int b = -5; b < 5; b++) {
            double xa = c + b * 0.002;
            double xb = xa + 0.002;
            uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
            double sum = 0, mxu = 0, mxd = 0;
            uint64_t cnt = 0, up = 0, dn = 0;
            for (uint32_t u = ua; u < ub; u++) {
                float x = u2f(u);
                float y = tanhf(x);
                double ref = tanh((double)x);
                float rf = (float)ref;
                uint32_t urf = f2u(rf);
                int eb = (int)((urf >> 23) & 0xff);
                double ulp = ldexp(1.0, eb - 127 - 23);
                double ulp_dn = ((urf & 0x7fffffu) == 0) ? (ulp * 0.5) : ulp;
                sum += ((double)y - ref) / ulp;
                double d = ref - (double)rf;
                if (f2u(y) > urf) { double du = (0.5*ulp - d)/ulp; if (du > mxu) mxu = du; up++; }
                else if (f2u(y) < urf) { double dd = (0.5*ulp_dn + d)/ulp; if (dd > mxd) mxd = dd; dn++; }
                cnt++;
            }
            printf("  [%.4f, %.4f]: mean=%+.4f up=%4llu(%+.4f) dn=%4llu(%-.4f)\n",
                   xa, xb, sum/cnt, up, mxu, dn, -mxd);
        }
    }

    // Check high-frequency structure at x near 0.72:
    // Print individual (x, err_ulp) for 40 consecutive float32 values around 0.727!
    printf("\n=== HIGH-FREQ NOISE STRUCTURE AROUND x = 0.727 ===\n");
    uint32_t u0 = f2u(0.727f);
    for (uint32_t i = 0; i < 40; i++) {
        uint32_t u = u0 + i;
        float x = u2f(u);
        float y = tanhf(x);
        double ref = tanh((double)x);
        float rf = (float)ref;
        double ulp = ldexp(1.0, -24);
        double e = ((double)y - ref) / ulp;
        int diff = (int32_t)f2u(y) - (int32_t)f2u(rf);
        printf("  u=0x%08x x=%.9g: got=0x%08x ref=0x%08x diff=%+d err_ulp=%+.4f (ref_frac=%+.4f)\n",
               u, x, f2u(y), f2u(rf), diff, e, (ref - (double)rf)/ulp);
    }
}

int main(void) {
    crack_tanhf_small();
    inspect_mid_tanhf();
    return 0;
}
