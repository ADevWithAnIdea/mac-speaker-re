
#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
int main(void) {
    float (*volatile p_log10f)(float) = log10f;
    double INVC[128], LOGT[128], LOG10T[128];
    for (int j = 0; j < 128; j++) { double c = 1.0 + j/128.0; INVC[j] = 1.0/c; LOGT[j] = log(c); LOG10T[j] = log10(c); }
    double c1 = 0x1.fffffffff6c3ap-1, c2 = -0x1.0000600200000p-1, c3 = 0x1.5556160000000p-2;
    double LN2 = 0x1.62e42fefa39efp-1, LOG10E = 0x1.bcb7b1526e50ep-2, LOG10_2 = 0x1.34413509f79ffp-2;
    int d1 = 0, d2 = 0;
    for (uint32_t u = 0x3f800001u; u < 0x40000000u; u++) {
        uint32_t mant = u & 0x7fffffu;
        int j = (int)((mant + 0x8000u) >> 16), e = 0;
        double m = (double)u2f(u);
        if (j == 128) { j = 0; e = 1; m *= 0.5; }
        double r = fma(m, INVC[j], -1.0);
        double poly = r * fma(r, fma(r, c3, c2), c1);
        double dl = fma((double)e, LN2, LOGT[j] + poly);
        uint32_t a = f2u(p_log10f(u2f(u)));
        if (f2u((float)(dl * LOG10E)) != a) d1++;
        double d10 = fma((double)e, LOG10_2, LOG10T[j] + poly * LOG10E);
        if (f2u((float)d10) != a) d2++;
    }
    printf("On [1, 2) (8.38M): dl*LOG10E diffs=%d, LOG10T+poly*LOG10E diffs=%d\n", d1, d2);
    return 0;
}
