#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct {
    double r;
    double bound; // P(r) >= bound if dir=+1, P(r) <= bound if dir=-1
    int dir;      // +1 means got > rf (P(r) >= mid_up), -1 means got < rf (P(r) <= mid_dn)
} Constraint;

// Collect tight constraints on k=0: r in [-0.99*H, +0.99*H]
static void solve_k0_poly(void) {
    const double LN2 = 0.693147180559945309417232121458176568;
    const double H = LN2 / 256.0;

    // For a candidate (c0, c1, c2), count mismatches vs expf(x) across ALL x in [-0.999*H, +0.999*H]!
    // Wait: we can evaluate ALL float32 in [-0.999*H, +0.999*H] in 0.05s!
    // Even better: collect ONLY the ~250,000 points where expf(x) != (float)exp((double)x)
    // PLUS all points within 0.02 ULP of a midpoint!
    // Actually let's first do a clean grid/Nelder-Mead/coordinate search directly minimizing exact bit mismatches
    // on ALL float32 in [0x38000000, f2u(0.995*H)] and negative mirror!
    uint32_t upos_lo = 0x39000000u; // ~0.000122
    uint32_t upos_hi = f2u((float)(0.995 * H));
    uint32_t uneg_lo = 0xb9000000u;
    uint32_t uneg_hi = f2u((float)(-0.995 * H));

    // Store only "interesting" points: where |dist to nearest midpoint| < 0.015 ULP!
    // Those are the ONLY points that can ever differ between exp(x) and P(x) (since max delta ~ 0.007 ULP)!
    size_t cap = 4000000;
    uint32_t *pts_u = malloc(cap * sizeof(uint32_t));
    uint32_t *pts_y = malloc(cap * sizeof(uint32_t));
    size_t npts = 0;

    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? upos_lo : uneg_lo;
        uint32_t b = (sgn == 0) ? upos_hi : uneg_hi;
        for (uint32_t u = a; u <= b; u++) {
            float x = u2f(u);
            double ref = exp((double)x);
            float rf = (float)ref;
            uint32_t urf = f2u(rf);
            int ebits = (int)((urf >> 23) & 0xff);
            double ulp = ldexp(1.0, ebits - 127 - 23);
            double ulp_dn = ((urf & 0x7fffffu) == 0) ? (ulp * 0.5) : ulp;
            double d = ref - (double)rf;
            double dup = 0.5 * ulp - d;
            double ddn = 0.5 * ulp_dn + d;
            if (dup < 0.012 * ulp || ddn < 0.012 * ulp) {
                if (npts < cap) {
                    pts_u[npts] = u;
                    pts_y[npts] = f2u(expf(x));
                    npts++;
                }
            }
        }
    }
    printf("Collected %zu near-midpoint probe points on k=0 (out of ~80M)\n", npts);

    // Now do coordinate refinement on (c1, c2) with c0 = 1.0 first, then also test c0, c3!
    // Model: P(r) = c0 + r * (c1 + r * (c2 + r * c3))
    double c0 = 1.0, c1 = 1.0 + 9.134e-7, c2 = 0.5, c3 = 0.0;

    // Evaluate mismatch count
    #define EVAL(C0, C1, C2, C3, OUT) do { \
        uint64_t _m = 0; \
        for (size_t _i = 0; _i < npts; _i++) { \
            double _r = (double)u2f(pts_u[_i]); \
            double _p = (C0) + _r * ((C1) + _r * ((C2) + _r * (C3))); \
            if (f2u((float)_p) != pts_y[_i]) _m++; \
        } \
        (OUT) = _m; \
    } while (0)

    uint64_t best_m;
    EVAL(c0, c1, c2, c3, best_m);
    printf("Initial (c1=1+9.134e-7, c2=0.5): mismatches = %llu / %zu\n", best_m, npts);

    // Coarse-to-fine coordinate search on c1, c2 (keeping c0=1, c3=0)
    double step1 = 1e-8, step2 = 1e-4;
    for (int iter = 0; iter < 60; iter++) {
        int improved = 0;
        for (int dir = -1; dir <= 1; dir += 2) {
            uint64_t m;
            EVAL(c0, c1 + dir * step1, c2, c3, m);
            if (m < best_m) { best_m = m; c1 += dir * step1; improved = 1; }
        }
        for (int dir = -1; dir <= 1; dir += 2) {
            uint64_t m;
            EVAL(c0, c1, c2 + dir * step2, c3, m);
            if (m < best_m) { best_m = m; c2 += dir * step2; improved = 1; }
        }
        if (!improved) { step1 *= 0.5; step2 *= 0.5; }
        if (step1 < 1e-16 && step2 < 1e-13) break;
    }
    printf("After (c1, c2) opt (c0=1, c3=0): mismatches = %llu / %zu\n", best_m, npts);
    printf("  c1 = %.17g (0x%016llx)  c1-1 = %.12e\n", c1, *(uint64_t*)&c1, c1 - 1.0);
    printf("  c2 = %.17g (0x%016llx)  c2-0.5 = %.12e\n", c2, *(uint64_t*)&c2, c2 - 0.5);

    // Also try optimizing c0 and c3!
    double step0 = 1e-11, step3 = 1e-2;
    step1 = 1e-9; step2 = 1e-5;
    for (int iter = 0; iter < 80; iter++) {
        int improved = 0;
        for (int dir = -1; dir <= 1; dir += 2) {
            uint64_t m;
            EVAL(c0 + dir * step0, c1, c2, c3, m);
            if (m < best_m) { best_m = m; c0 += dir * step0; improved = 1; }
        }
        for (int dir = -1; dir <= 1; dir += 2) {
            uint64_t m;
            EVAL(c0, c1 + dir * step1, c2, c3, m);
            if (m < best_m) { best_m = m; c1 += dir * step1; improved = 1; }
        }
        for (int dir = -1; dir <= 1; dir += 2) {
            uint64_t m;
            EVAL(c0, c1, c2 + dir * step2, c3, m);
            if (m < best_m) { best_m = m; c2 += dir * step2; improved = 1; }
        }
        for (int dir = -1; dir <= 1; dir += 2) {
            uint64_t m;
            EVAL(c0, c1, c2, c3 + dir * step3, m);
            if (m < best_m) { best_m = m; c3 += dir * step3; improved = 1; }
        }
        if (!improved) { step0 *= 0.5; step1 *= 0.5; step2 *= 0.5; step3 *= 0.5; }
        if (step0 < 1e-16 && step1 < 1e-16 && step2 < 1e-13 && step3 < 1e-10) break;
    }
    printf("After (c0, c1, c2, c3) opt: mismatches = %llu / %zu\n", best_m, npts);
    printf("  c0 = %.17g (0x%016llx)  c0-1   = %.12e\n", c0, *(uint64_t*)&c0, c0 - 1.0);
    printf("  c1 = %.17g (0x%016llx)  c1-1   = %.12e\n", c1, *(uint64_t*)&c1, c1 - 1.0);
    printf("  c2 = %.17g (0x%016llx)  c2-0.5 = %.12e\n", c2, *(uint64_t*)&c2, c2 - 0.5);
    printf("  c3 = %.17g (0x%016llx)\n", c3, *(uint64_t*)&c3);

    // Show first 15 remaining mismatches (if any)
    int shown = 0;
    for (size_t i = 0; i < npts && shown < 15; i++) {
        float x = u2f(pts_u[i]);
        double r = (double)x;
        double p = c0 + r * (c1 + r * (c2 + r * c3));
        if (f2u((float)p) != pts_y[i]) {
            printf("  miss x=0x%08x (%.9g): p=%.17g (0x%08x) oracle=0x%08x\n",
                   pts_u[i], x, p, f2u((float)p), pts_y[i]);
            shown++;
        }
    }

    free(pts_u);
    free(pts_y);
}

int main(void) {
    solve_k0_poly();
    return 0;
}
