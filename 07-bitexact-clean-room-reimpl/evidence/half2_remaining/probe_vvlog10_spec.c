#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* 1. Check exact boundary around sqrt(2)/2 = 0x3f3504f3 and sqrt(2) = 0x3fb504f3 */
    printf("Boundary around sqrt(2)/2:\n");
    for (uint32_t u = 0x3f3504f0u; u <= 0x3f3504f8u; u++) {
        float x = u2f(u), y, y2, ye;
        int one = 1;
        vvlog10f(&y, &x, &one);
        vvlog2f(&y2, &x, &one);
        vvlogf(&ye, &x, &one);
        printf("  0x%08x (%a): vv10=0x%08x (err=%+.3e)  vv2=0x%08x (err=%+.3e)  vve=0x%08x (err=%+.3e)\n",
               u, x, f2u(y), (double)y - log10((double)x),
               f2u(y2), (double)y2 - log2((double)x),
               f2u(ye), (double)ye - log((double)x));
    }

    /* 2. Check if vvlog10f(x) == LOG10_E * vvlogf(x) or LOG10_2 * vvlog2f(x) or its own poly! */
    float xs[4096], y10[4096], y2[4096], ye[4096];
    int n = 4096;
    for (int i = 0; i < n; i++) {
        uint32_t u = 0x3f3504f4u + (uint32_t)i * 2048u;
        xs[i] = u2f(u);
    }
    vvlog10f(y10, xs, &n);
    vvlog2f(y2, xs, &n);
    vvlogf(ye, xs, &n);

    int d_mul_e = 0, d_mul_2 = 0;
    float c_l10e = (float)log10(M_E);
    float c_l102 = (float)log10(2.0);
    for (int i = 0; i < n; i++) {
        if (f2u(c_l10e * ye[i]) != f2u(y10[i])) d_mul_e++;
        if (f2u(c_l102 * y2[i]) != f2u(y10[i])) d_mul_2++;
    }
    printf("\nIn [sqrt(2)/2, sqrt(2)] (e=0, n=4096): diff vs LOG10E*vvlog=%d, LOG102*vvlog2=%d\n",
           d_mul_e, d_mul_2);

    /* 3. Check how e is combined across exponents e = -126..127 for m = 1.0 and m = 1.125 */
    printf("\nCheck e dependence at m = 1.0f:\n");
    for (int e = -10; e <= 10; e++) {
        float x = ldexpf(1.0f, e), y;
        int one = 1;
        vvlog10f(&y, &x, &one);
        double exact = (double)e * log10(2.0);
        printf("  e=%3d: y=%a (0x%08x)  err=%+.4e  e*(float)log10(2)=0x%08x\n",
               e, y, f2u(y), (double)y - exact, f2u((float)e * c_l102));
    }

    /* Check if vvlog10f(2^e) == (float)(e * log10(2)) for ALL e in [-149, 127] */
    int d_pow2_f32 = 0, d_pow2_f64 = 0, d_pow2_hi_lo = 0;
    const float L10_2_HI = u2f(0x3e9a209bu); /* 0x1.344136p-2 */
    const float L10_2_LO = (float)(log10(2.0) - (double)L10_2_HI);
    for (int e = -149; e <= 127; e++) {
        float x = ldexpf(1.0f, e), y;
        int one = 1;
        vvlog10f(&y, &x, &one);
        float p_f32 = (float)e * L10_2_HI;
        float p_f64 = (float)((double)e * log10(2.0));
        float p_hl = fmaf((float)e, L10_2_HI, (float)e * L10_2_LO);
        if (f2u(y) != f2u(p_f32)) d_pow2_f32++;
        if (f2u(y) != f2u(p_f64)) d_pow2_f64++;
        if (f2u(y) != f2u(p_hl)) d_pow2_hi_lo++;
    }
    printf("All 277 powers of 2: diff vs e*f32=%d, e*f64=%d, fma(e,hi,e*lo)=%d\n",
           d_pow2_f32, d_pow2_f64, d_pow2_hi_lo);

    /* Print a few cases where e*f64 != vvlog10f(2^e) */
    for (int e = -149; e <= 127; e++) {
        float x = ldexpf(1.0f, e), y;
        int one = 1;
        vvlog10f(&y, &x, &one);
        float p_f64 = (float)((double)e * log10(2.0));
        if (f2u(y) != f2u(p_f64)) {
            printf("  pow2 diff e=%d: vv10=0x%08x (%a) f64=0x%08x (%a) e*f32=0x%08x\n",
                   e, f2u(y), y, f2u(p_f64), p_f64, f2u((float)e * L10_2_HI));
        }
    }

    /* 4. Check symmetry of vvlog10f(m) around m = 1: is vvlog10f(1/m) == -vvlog10f(m)? */
    printf("\nCheck if vvlog10f uses t = (m-1)/(m+1) (odd function -> symmetric under m <-> 1/m) or f = m - 1:\n");
    float ms[] = {0.75f, 0.8f, 0.875f, 0.9f, 0.95f};
    for (int i = 0; i < 5; i++) {
        float m = ms[i], im = 1.0f / m, ym, yim;
        int one = 1;
        vvlog10f(&ym, &m, &one);
        vvlog10f(&yim, &im, &one);
        printf("  m=%.4f: err(m)=%+.4e  err(1/m)=%+.4e  sum=%+.4e\n",
               m, (double)ym - log10((double)m), (double)yim - log10((double)im),
               ((double)ym - log10((double)m)) + ((double)yim - log10((double)im)));
    }

    /* 5. Check tiny f = m - 1 near 1.0: x = 1 + k * 2^-23 */
    printf("\nNear x = 1.0 (1 + k*2^-23):\n");
    for (int k = -4; k <= 4; k++) {
        uint32_t u = 0x3f800000u + k;
        float x = u2f(u), y, y2, ye;
        int one = 1;
        vvlog10f(&y, &x, &one);
        vvlog2f(&y2, &x, &one);
        vvlogf(&ye, &x, &one);
        float f = x - 1.0f;
        printf("  k=%+d x=0x%08x f=%a: vv10=0x%08x(f*l10e=0x%08x)  vv2=0x%08x(f*l2e=0x%08x)  vve=0x%08x\n",
               k, u, f, f2u(y), f2u(f * c_l10e), f2u(y2), f2u(f * (float)M_LOG2E), f2u(ye));
    }

    return 0;
}
