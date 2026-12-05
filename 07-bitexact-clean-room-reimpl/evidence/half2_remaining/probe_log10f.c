#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* Quick check of log10f on [1.0, 2.0): compare against (float)(LOG10_E * cr_logf_double)
     * and also check phase histogram of log10f diffs vs (float)log10((double)x)! */
    double INVC[129], LOGT[129], LOG10T[129];
    for (int j = 0; j <= 128; j++) {
        double cj = 1.0 + (double)j * 0x1.0p-7;
        INVC[j] = 1.0 / cj;
        LOGT[j] = log(cj);
        LOG10T[j] = log10(cj);
    }
    const double c1 =  0x1.fffffffff6c3ap-1;
    const double c2 = -0x1.0000600200000p-1;
    const double c3 =  0x1.5556160000000p-2;
    const double LOG10_E = 0x1.bcb7b1526e50ep-2;

    int d_scaled = 0, d_exact = 0;
    for (uint32_t u = 0x3f800000u; u < 0x40000000u; u++) {
        float x = u2f(u);
        float ref = log10f(x);
        if (f2u(ref) != f2u((float)log10((double)x))) d_exact++;
        int j = (int)(((u & 0x007fffffu) + 0x00008000u) >> 16);
        double m = (double)x;
        double e = 0.0;
        if (j == 128) { j = 0; e = 1.0; m *= 0.5; }
        double r = fma(m, INVC[j], -1.0);
        double poly = r * fma(r, fma(r, c3, c2), c1);
        double l = fma(e, 0x1.62e42fefa39efp-1, LOGT[j] + poly);
        float p = (float)(LOG10_E * l);
        if (f2u(p) != f2u(ref)) d_scaled++;
    }
    printf("[1.0, 2.0): log10f vs f64_exact=%d, vs LOG10_E*logf_d=%d\n", d_exact, d_scaled);

    /* Phase histogram of the 155 log10f diffs in [1.0, 2.0) */
    for (int lgN = 4; lgN <= 8; lgN++) {
        int shift = 23 - lgN;
        uint32_t mask = (1u << shift) - 1u;
        int ph[8] = {0};
        for (uint32_t u = 0x3f800000u; u < 0x40000000u; u++) {
            float x = u2f(u);
            if (f2u(log10f(x)) != f2u((float)log10((double)x))) {
                int p = (int)(((u & mask) * 8ULL) >> shift);
                ph[p]++;
            }
        }
        printf("  log10f N=%3d: [%3d %3d %3d %3d %3d %3d %3d %3d]\n",
               1 << lgN, ph[0], ph[1], ph[2], ph[3], ph[4], ph[5], ph[6], ph[7]);
    }

    /* Check log10f in [0x3f800000, 0x3f808000) with deg-3 vs deg-4! */
    int d_bin0 = 0;
    for (uint32_t u = 0x3f800001u; u < 0x3f808000u; u++) {
        float x = u2f(u), y = log10f(x);
        double ex = log10((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            double r = (double)x - 1.0;
            double mid = 0.5 * ((double)y + (double)exf);
            if (d_bin0 < 10)
                printf("  log10f bin0 0x%08x (r=%.6f): sgn=%+d mid-ex=%+.3e /r^2=%+.3e /r^3=%+.3e\n",
                       u, r, y > exf ? 1 : -1, mid - ex, (mid-ex)/(r*r), (mid-ex)/(r*r*r));
            d_bin0++;
        }
    }
    printf("log10f diffs in [1.0, 1+1/256): %d\n", d_bin0);
    return 0;
}
