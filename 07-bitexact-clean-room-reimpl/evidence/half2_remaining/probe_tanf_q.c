#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double TE[7] = {
    0x1.555555d8dc1e9p-2, 0x1.1110746d26d16p-3, 0x1.ba586aa6c3b53p-5,
    0x1.61eb5070b9904p-6, 0x1.487db0ed7fa04p-7, 0x1.1e9c3e3eedd1p-10,
    0x1.fe5dba2c7dfa6p-9
};
static const double TO[7] = {
    0x1.55559bdd4aaf6p-2, 0x1.10feafb7e6742p-3, 0x1.bd40ccacd483ap-5,
    0x1.464557df921e2p-6, 0x1.cc6d92fb7fd03p-7, -0x1.d933e6d8f8a09p-9,
    0x1.8b8cd69031e46p-8
};
static inline double eval_T15(double r, const double *c) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, c[6], c[5]), c[4]), c[3]), c[2]), c[1]), c[0]), r);
}

int main(void) {
    float (*volatile p_tanf)(float) = tanf;
    double INV_PIO2 = 0x1.45f306dc9c883p-1;
    double PIO2_HI  = 0x1.921fb54442d18p+0;
    double PIO2_LO  = 0x1.1a62633145c07p-54;

    /* Break down diffs on [0, 2*pi] by (q, r>=0 vs r<0)! */
    int cnt[10][2] = {{0}}, d_mine[10][2] = {{0}}, d_te_only[10][2] = {{0}}, d_to_only[10][2] = {{0}};
    for (uint32_t u = 0x3d000000u; u <= 0x40c90fdbu; u += 19) {
        float x = u2f(u); double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int q = (int)qd;
        if (q > 9) continue;
        double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        int s = (r >= 0) ? 1 : 0;
        uint32_t a = f2u(p_tanf(x));
        double vm = (q & 1) ? (-1.0 / eval_T15(r, TO)) : eval_T15(r, TE);
        double ve = (q & 1) ? (-1.0 / eval_T15(r, TE)) : eval_T15(r, TE);
        double vo = (q & 1) ? (-1.0 / eval_T15(r, TO)) : eval_T15(r, TO);
        cnt[q][s]++;
        if (f2u((float)vm) != a) d_mine[q][s]++;
        if (f2u((float)ve) != a) d_te_only[q][s]++;
        if (f2u((float)vo) != a) d_to_only[q][s]++;
    }
    for (int q = 0; q <= 4; q++)
        for (int s = 0; s < 2; s++)
            if (cnt[q][s])
                printf("q=%d r%s0: tot=%6d  mine(TE/TO)=%5d  TE_only=%5d  TO_only=%5d\n",
                       q, s?">=":"< ", cnt[q][s], d_mine[q][s], d_te_only[q][s], d_to_only[q][s]);

    /* Also check if tanf(x) == tanf(x - pi) or if tanf(x) on [pi/2, 3*pi/4] is T15_even or T15_odd! */
    printf("\nCheck error on q=2, r>0 [pi, 5pi/4] vs tan_d64:\n");
    for (int b = 0; b < 8; b++) {
        double r0 = b * (M_PI / 32.0), r1 = r0 + M_PI / 32.0;
        uint32_t u0 = f2u((float)(M_PI + r0)), u1 = f2u((float)(M_PI + r1));
        double lo = -1, hi = 1;
        for (uint32_t u = u0; u < u1; u += 1) {
            float x = u2f(u), a = p_tanf(x);
            double ex = tan((double)x);
            double h = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) - ex;
            double l = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) - ex;
            if (l > lo) lo = l; if (h < hi) hi = h;
        }
        printf("  r=[%.3f, %.3f]: tanf - tan in [%+.3e, %+.3e]\n", r0, r1, lo, hi);
    }
    return 0;
}
