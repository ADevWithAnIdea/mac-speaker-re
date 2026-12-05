#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_exp2)(double) = exp2;
    double EXP2_T[128];
    for (int j = 0; j < 128; j++) EXP2_T[j] = p_exp2((double)j / 128.0);

    /* Test exact E2 = ln(2)^2/2 + scan E1 around 0x1.62e4453e...p-1, AND check if E1, E2 are float32 or double! */
    double E1 = 0x1.62e4453e23d98p-1;
    double E2_exact = 0.5 * log(2.0) * log(2.0); /* 0x1.ebfbdff82c58fp-3 */
    printf("E1_prev  = %a\nE2_prev  = %a\nE2_exact = %a\n", E1, 0x1.ebfbdf095d509p-3, E2_exact);

    /* Check diffs with E2_exact on [-1, 1) (stride 17) */
    for (int k = -3; k <= 3; k++) {
        double e2 = E2_exact + k * 2e-9;
        int d_pos = 0, d_neg = 0;
        for (uint32_t u = 0x38000000u; u < 0x3f800000u; u += 17) {
            for (int sgn = 0; sgn < 2; sgn++) {
                float y = sgn ? -u2f(u) : u2f(u);
                double dy = (double)y, kd = rint(dy * 128.0);
                int64_t ki = (int64_t)kd;
                double r = dy - kd * (1.0 / 128.0);
                double scale = ldexp(EXP2_T[ki & 127], (int)(ki >> 7));
                double v = scale * fma(r, fma(r, e2, E1), 1.0);
                float a = p_powf(2.0f, y);
                if (f2u((float)v) != f2u(a)) { if (a > (float)v) d_pos++; else d_neg++; }
            }
        }
        printf("k=%+d e2=%a: diffs=%3d (a>m:%3d, a<m:%3d)\n", k, e2, d_pos + d_neg, d_pos, d_neg);
    }

    /* Check if EXP2_T[j] itself differs from exp2(j/128) at any j=0..127!
       Test at exact y = j / 128.0f (where r == 0 EXACTLY!) */
    int d_tab = 0;
    for (int j = 0; j < 128; j++) {
        float y = (float)j / 128.0f;
        float a = p_powf(2.0f, y);
        float m = (float)EXP2_T[j];
        if (f2u(a) != f2u(m)) {
            d_tab++;
            printf("TABLE DIFF at j=%d: apple=%08x exp2=%08x\n", j, f2u(a), f2u(m));
        }
    }
    printf("Exact table nodes j/128 diffs: %d / 128\n", d_tab);

    /* Measure exact bounds on (E1, E2) at j=0 ONLY (scale = 1.0 exact!) for r > 0 vs r < 0! */
    printf("\n--- At j=0 ONLY (r in [-0.0039, +0.0039]), measure (poly - E1*r - E2_exact*r^2) ---\n");
    for (int s = 0; s < 2; s++) {
        double max_lo = -1, min_hi = 1;
        /* Pick r in [0.0035, 0.0039] (or negative) */
        for (uint32_t u = 0x3b656042u; u < 0x3b7fffffu; u++) {
            float y = s ? -u2f(u) : u2f(u);
            double r = (double)y;
            float a = p_powf(2.0f, y);
            double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) - 1.0 - (E1 * r + E2_exact * r * r);
            double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) - 1.0 - (E1 * r + E2_exact * r * r);
            if (lo > max_lo) max_lo = lo;
            if (hi < min_hi) min_hi = hi;
        }
        printf("  r %s 0 (|r| in [0.0035, 0.0039]): residual in [%+.3e, %+.3e]\n",
               s ? "<" : ">", max_lo, min_hi);
    }
    return 0;
}
