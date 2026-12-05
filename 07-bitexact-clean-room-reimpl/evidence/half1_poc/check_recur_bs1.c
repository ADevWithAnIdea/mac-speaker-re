#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *fp = fopen("lsm_imp_bs1.f32", "rb");
    float h[672]; fread(h, sizeof(float), 672, fp); fclose(fp);

    uint32_t a1_0 = 0xbff9ce5d, a2_0 = 0x3f74a04c;
    // Check direct 1-step prediction h[n] from ACTUAL h[n-1], h[n-2] for n=3..100
    for (int mode = 0; mode < 4; mode++) {
        const char *mname[] = {"fma(-a1,h1,-a2*h2)", "fma(-a2,h2,-a1*h1)", "(-a1*h1)+(-a2*h2)", "TDF2_recur(fma)"};
        int best = 9999, bda1=0, bda2=0;
        for (int da1 = -5; da1 <= 5; da1++)
        for (int da2 = -5; da2 <= 5; da2++) {
            float a1 = from_bits(a1_0 + da1);
            float a2 = from_bits(a2_0 + da2);
            int d = 0;
            for (int n = 3; n < 100; n++) {
                float p;
                if (mode == 0) p = fmaf(-a1, h[n-1], -a2 * h[n-2]);
                else if (mode == 1) p = fmaf(-a2, h[n-2], -a1 * h[n-1]);
                else if (mode == 2) p = (-a1 * h[n-1]) + (-a2 * h[n-2]);
                else {
                    // TDF-II: z1_prev = h[n], z2_prev = -a2*h[n-2]; next z1 = fma(-a1, h[n-1], -a2*h[n-2]) (same as mode 0!)
                    // Wait: what if TDF-II uses +(-a1)*h[n-1] + (-a2)*h[n-2]? Same as mode 2!
                    // What if a1, a2 are stored negated and we do -(a1*h1 + a2*h2)?
                    p = -fmaf(a1, h[n-1], a2 * h[n-2]);
                }
                if (bits(p) != bits(h[n])) d++;
            }
            if (d < best) { best = d; bda1 = da1; bda2 = da2; }
        }
        printf("%-20s: best 1-step diffs=%2d/97 at a1=%08x(%+d) a2=%08x(%+d)\n",
               mname[mode], best, a1_0+bda1, bda1, a2_0+bda2, bda2);
    }

    // ALSO print ULP diff for each n=3..30 for mode 0 at (0, 0) and (0, +1)
    printf("\nPer-sample 1-step ULP error for mode 0 (a1=bff9ce5d, a2=3f74a04c / 4d):\n");
    for (int n = 3; n < 25; n++) {
        float p0 = fmaf(-from_bits(a1_0), h[n-1], -from_bits(a2_0)*h[n-2]);
        float p1 = fmaf(-from_bits(a1_0), h[n-1], -from_bits(a2_0+1)*h[n-2]);
        float p2 = (-from_bits(a1_0)*h[n-1]) + (-from_bits(a2_0)*h[n-2]);
        printf("n=%2d: h=%08x  fma(4c)=%08x(%+d)  fma(4d)=%08x(%+d)  nofma(4c)=%08x(%+d)\n",
               n, bits(h[n]), bits(p0), (int)(bits(p0)-bits(h[n])),
               bits(p1), (int)(bits(p1)-bits(h[n])), bits(p2), (int)(bits(p2)-bits(h[n])));
    }
    return 0;
}
