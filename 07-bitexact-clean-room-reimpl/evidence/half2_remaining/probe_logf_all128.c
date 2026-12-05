#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

int main(void) {
    /* First test [0x3f7f8000, 0x3f808000) with our exact c2, c3 from [0x3f800000, 0x3f808000)! */
    double c2 = -0x1.0000603134f48p-1;
    double c3 =  0x1.555657b3d466ap-2;
    const double LN2 = 0x1.62e42fefa39efp-1;

    int dn_direct = 0, dn_ln2 = 0;
    for (uint32_t u = 0x3f7f8000u; u < 0x3f800000u; u++) {
        float x = u2f(u);
        double r = (double)x - 1.0;
        double poly = fma(r * r, fma(r, c3, c2), r);
        uint32_t ref = f2u(logf(x));
        if (f2u((float)poly) != ref) dn_direct++;
        if (f2u((float)((-LN2) + (LN2 + poly))) != ref) dn_ln2++;
    }
    printf("[0x3f7f8000, 0x3f800000) (32768 floats): direct=%d  (-LN2)+(LN2+poly)=%d\n", dn_direct, dn_ln2);
    if (dn_ln2 > 0) {
        int shown = 0;
        for (uint32_t u = 0x3f7f8000u; u < 0x3f800000u && shown < 10; u++) {
            float x = u2f(u);
            double r = (double)x - 1.0;
            double poly = fma(r * r, fma(r, c3, c2), r);
            float p = (float)((-LN2) + (LN2 + poly));
            if (f2u(p) != f2u(logf(x))) {
                printf("  diff 0x%08x (r=%+.6f): logf=0x%08x pred=0x%08x\n", u, r, f2u(logf(x)), f2u(p));
                shown++;
            }
        }
    }

    /* NOW test ALL 128 bins of [1.0, 2.0) (0x3f800000 .. 0x40000000 = 8,388,608 floats)!!
     * Check two standard table designs:
     * Design A: j = (mant + 0x8000) >> 16  (0..128), c_j = 1 + j/128, invc = 1.0 / c_j, r = fma(m, invc, -1.0) or (m - c_j)*invc, T[j] = log(c_j)
     * Design B: j = mant >> 16 (0..127), c_j = 1 + (j + 0.5)/128 ... no, we saw 1.0 and 1+1/128 are centers!
     * Design C: j = (mant + 0x8000) >> 16, r = (m - c_j) / c_j
     * Design D: invc_j rounded to f32 or f64, T[j] = -log(invc_j)!
     */
    int dA_fma = 0, dA_sub = 0, dA_div = 0, dA_f32invc = 0, d_f64 = 0;
    double invc_tab[129], T_tab[129], T_f32invc[129];
    float invc_f32[129];
    for (int j = 0; j <= 128; j++) {
        double cj = 1.0 + (double)j * 0x1.0p-7;
        invc_tab[j] = 1.0 / cj;
        T_tab[j] = log(cj);
        invc_f32[j] = (float)(1.0 / cj);
        T_f32invc[j] = -log((double)invc_f32[j]);
    }

    for (uint32_t u = 0x3f800000u; u < 0x40000000u; u++) {
        float x = u2f(u);
        uint32_t ref = f2u(logf(x));
        uint32_t mant = u & 0x007fffffu;
        int j = (int)((mant + 0x00008000u) >> 16);
        double m = (double)x;
        double cj = 1.0 + (double)j * 0x1.0p-7;

        double r0 = fma(m, invc_tab[j], -1.0);
        double r1 = (m - cj) * invc_tab[j];
        double r2 = (m - cj) / cj;
        double r3 = fma(m, (double)invc_f32[j], -1.0);

        float p0 = (float)(T_tab[j] + fma(r0 * r0, fma(r0, c3, c2), r0));
        float p1 = (float)(T_tab[j] + fma(r1 * r1, fma(r1, c3, c2), r1));
        float p2 = (float)(T_tab[j] + fma(r2 * r2, fma(r2, c3, c2), r2));
        float p3 = (float)(T_f32invc[j] + fma(r3 * r3, fma(r3, c3, c2), r3));

        if (f2u(p0) != ref) dA_fma++;
        if (f2u(p1) != ref) dA_sub++;
        if (f2u(p2) != ref) dA_div++;
        if (f2u(p3) != ref) dA_f32invc++;
    }
    printf("\nALL 8,388,608 floats in [1.0, 2.0):\n");
    printf("  Design A (fma(m,invc,-1))   : %d\n", dA_fma);
    printf("  Design A ((m-c)*invc)       : %d\n", dA_sub);
    printf("  Design A ((m-c)/c)          : %d\n", dA_div);
    printf("  Design D (f32 invc, -log)   : %d\n", dA_f32invc);

    /* Print first 15 diffs of best design! */
    int shown = 0;
    for (uint32_t u = 0x3f800000u; u < 0x40000000u && shown < 15; u++) {
        float x = u2f(u);
        uint32_t ref = f2u(logf(x));
        uint32_t mant = u & 0x007fffffu;
        int j = (int)((mant + 0x00008000u) >> 16);
        double m = (double)x;
        double r0 = fma(m, invc_tab[j], -1.0);
        float p0 = (float)(T_tab[j] + fma(r0 * r0, fma(r0, c3, c2), r0));
        if (f2u(p0) != ref) {
            printf("  diff 0x%08x (j=%3d, r=%+.6f): logf=0x%08x p0=0x%08x\n", u, j, r0, ref, f2u(p0));
            shown++;
        }
    }
    return 0;
}
