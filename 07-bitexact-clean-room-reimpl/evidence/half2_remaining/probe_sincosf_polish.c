#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

static void y_interval(float y, double *lo, double *hi) {
    uint32_t uy = f2u(y);
    float prev, next;
    if (y > 0.0f) { prev = u2f(uy - 1); next = u2f(uy + 1); }
    else if (y < 0.0f) { prev = u2f(uy + 1); next = u2f(uy - 1); }
    else { *lo = -ldexp(1.0, -150); *hi = ldexp(1.0, -150); return; }
    *lo = 0.5 * ((double)y + (double)prev);
    *hi = 0.5 * ((double)y + (double)next);
}

int main(void) {
    /* 1. Refine (s3, s5, s7) for S(r) = r + r^3*(s3 + r^2*(s5 + r^2*s7)) on [0, pi/4]!
     *    First check the 97 diffs from our initial fit! */
    double s3 = -0x1.5555452e0bcaep-3;
    double s5 =  0x1.11073eff50e9fp-7;
    double s7 = -0x1.99464a47f575fp-13;
    double c2 = -0x1.ffffffc4933cdp-2;
    double c4 =  0x1.5555397ee021cp-5;
    double c6 = -0x1.6c06a9cbb0363p-10;
    double c8 =  0x1.98c6b89c17484p-16;

    uint32_t u_pio4 = f2u((float)(M_PI / 4.0));

    /* Collect ALL tight constraints for sinf on [0x39000000, u_pio4] (where pred != oracle OR within 1e-10 of boundary) */
    typedef struct { double r, lo, hi; uint32_t u; } Cst;
    Cst *cs_s = malloc(50000 * sizeof(Cst));
    Cst *cs_c = malloc(50000 * sizeof(Cst));
    int ns = 0, nc = 0;

    for (uint32_t u = 0x39000000u; u <= u_pio4; u += 4) {
        float x = u2f(u);
        double r = (double)x, r2 = r * r;

        float ys = sinf(x);
        double ps = fma(r * r2, fma(r2, fma(r2, s7, s5), s3), r);
        double lo, hi;
        y_interval(ys, &lo, &hi);
        if (f2u((float)ps) != f2u(ys) || ps - lo < 5e-12 || hi - ps < 5e-12) {
            if (ns < 50000) { cs_s[ns].r = r; cs_s[ns].lo = lo; cs_s[ns].hi = hi; cs_s[ns].u = u; ns++; }
        }

        float yc = cosf(x);
        double pc = fma(r2, fma(r2, fma(r2, fma(r2, c8, c6), c4), c2), 1.0);
        y_interval(yc, &lo, &hi);
        if (f2u((float)pc) != f2u(yc) || pc - lo < 5e-11 || hi - pc < 5e-11) {
            if (nc < 50000) { cs_c[nc].r = r; cs_c[nc].lo = lo; cs_c[nc].hi = hi; cs_c[nc].u = u; nc++; }
        }
    }
    printf("Collected tight constraints: sinf=%d, cosf=%d\n", ns, nc);

    /* Coordinate descent + exact LP for sinf (s3, s5, s7) */
    {
        double step3 = 1e-8, step5 = 1e-7, step7 = 1e-7;
        for (int iter = 0; iter < 60; iter++) {
            double best_max_viol = 1e9;
            /* Minimize max violation over (s3, s5, s7) using Nelder-Mead / coordinate search */
            double *vars[3] = {&s3, &s5, &s7};
            double steps[3] = {step3, step5, step7};
            for (int v = 0; v < 3; v++) {
                double base = *vars[v];
                double mv0 = 0;
                for (int i = 0; i < ns; i++) {
                    double r = cs_s[i].r, r2 = r * r;
                    double p = fma(r * r2, fma(r2, fma(r2, s7, s5), s3), r);
                    double viol = 0;
                    if (p < cs_s[i].lo) viol = cs_s[i].lo - p;
                    else if (p > cs_s[i].hi) viol = p - cs_s[i].hi;
                    if (viol > mv0) mv0 = viol;
                }
                best_max_viol = mv0;
                for (int dir = -1; dir <= 1; dir += 2) {
                    *vars[v] = base + dir * steps[v];
                    double mv = 0;
                    for (int i = 0; i < ns; i++) {
                        double r = cs_s[i].r, r2 = r * r;
                        double p = fma(r * r2, fma(r2, fma(r2, s7, s5), s3), r);
                        double viol = 0;
                        if (p < cs_s[i].lo) viol = cs_s[i].lo - p;
                        else if (p > cs_s[i].hi) viol = p - cs_s[i].hi;
                        if (viol > mv) mv = viol;
                    }
                    if (mv < best_max_viol) { best_max_viol = mv; base = *vars[v]; break; }
                    else *vars[v] = base;
                }
            }
            step3 *= 0.85; step5 *= 0.85; step7 *= 0.85;
        }
        /* Count diffs on ALL [0, pi/4]!! */
        int d_all = 0;
        for (uint32_t u = 0; u <= u_pio4; u++) {
            float x = u2f(u);
            double r = (double)x, r2 = r * r;
            float p = (float)fma(r * r2, fma(r2, fma(r2, s7, s5), s3), r);
            if (f2u(p) != f2u(sinf(x))) {
                if (d_all < 10) printf("  S diff 0x%08x (x=%.7f): sinf=0x%08x pred=0x%08x\n", u, x, f2u(sinf(x)), f2u(p));
                d_all++;
            }
        }
        printf("S(r) polished: s3=%a s5=%a s7=%a\n", s3, s5, s7);
        printf("S(r) FULL [0, pi/4] (%u floats) DIFFS = %d\n", u_pio4 + 1, d_all);
    }

    /* Coordinate descent for cosf (c2, c4, c6, c8) */
    {
        double steps[4] = {1e-8, 1e-7, 1e-6, 1e-6};
        for (int iter = 0; iter < 80; iter++) {
            double *vars[4] = {&c2, &c4, &c6, &c8};
            for (int v = 0; v < 4; v++) {
                double base = *vars[v];
                double mv0 = 0;
                for (int i = 0; i < nc; i++) {
                    double r = cs_c[i].r, r2 = r * r;
                    double p = fma(r2, fma(r2, fma(r2, fma(r2, c8, c6), c4), c2), 1.0);
                    double viol = 0;
                    if (p < cs_c[i].lo) viol = cs_c[i].lo - p;
                    else if (p > cs_c[i].hi) viol = p - cs_c[i].hi;
                    if (viol > mv0) mv0 = viol;
                }
                for (int dir = -1; dir <= 1; dir += 2) {
                    *vars[v] = base + dir * steps[v];
                    double mv = 0;
                    for (int i = 0; i < nc; i++) {
                        double r = cs_c[i].r, r2 = r * r;
                        double p = fma(r2, fma(r2, fma(r2, fma(r2, c8, c6), c4), c2), 1.0);
                        double viol = 0;
                        if (p < cs_c[i].lo) viol = cs_c[i].lo - p;
                        else if (p > cs_c[i].hi) viol = p - cs_c[i].hi;
                        if (viol > mv) mv = viol;
                    }
                    if (mv < mv0) { mv0 = mv; base = *vars[v]; break; }
                    else *vars[v] = base;
                }
            }
            for (int v = 0; v < 4; v++) steps[v] *= 0.88;
        }
        int d_all = 0;
        for (uint32_t u = 0; u <= u_pio4; u++) {
            float x = u2f(u);
            double r = (double)x, r2 = r * r;
            float p = (float)fma(r2, fma(r2, fma(r2, fma(r2, c8, c6), c4), c2), 1.0);
            if (f2u(p) != f2u(cosf(x))) {
                if (d_all < 10) printf("  C diff 0x%08x (x=%.7f): cosf=0x%08x pred=0x%08x\n", u, x, f2u(cosf(x)), f2u(p));
                d_all++;
            }
        }
        printf("C(r) polished: c2=%a c4=%a c6=%a c8=%a\n", c2, c4, c6, c8);
        printf("C(r) FULL [0, pi/4] (%u floats) DIFFS = %d\n", u_pio4 + 1, d_all);
    }

    free(cs_s); free(cs_c);
    return 0;
}
