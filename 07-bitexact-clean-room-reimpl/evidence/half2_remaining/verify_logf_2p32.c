#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static double INVC[129];
static double LOGT[129];

static inline float cr_logf_mode(float x, int mode, double c2, double c3) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return -INFINITY;
    if (ax > 0x7f800000u) return x; /* preserve exact NaN bit pattern (including sNaN!) */
    if (ux >= 0x80000000u) return u2f(0x7fc00000u);
    if (ux == 0x7f800000u) return INFINITY;

    int e = 0;
    if (ux < 0x00800000u) {
        x *= 0x1.0p+24f;
        ux = f2u(x);
        e = -24;
    }
    e += (int)(ux >> 23) - 127;
    uint32_t mant = ux & 0x007fffffu;
    int j = (int)((mant + 0x00008000u) >> 16);
    double m = (double)u2f(0x3f800000u | mant);
    if (j == 128) {
        j = 0;
        e += 1;
        m *= 0.5;
    }
    double r = fma(m, INVC[j], -1.0);
    const double c1 =  0x1.fffffffff6c3ap-1;
    const double LN2 = 0x1.62e42fefa39efp-1;

    double poly = r * fma(r, fma(r, c3, c2), c1);
    double y;
    if (mode == 0) y = fma((double)e, LN2, LOGT[j] + poly);
    else if (mode == 1) y = ((double)e * LN2 + LOGT[j]) + poly;
    else y = fma((double)e, LN2, LOGT[j]) + poly;
    return (float)y;
}

int main(void) {
    for (int j = 0; j <= 128; j++) {
        double cj = 1.0 + (double)j * 0x1.0p-7;
        INVC[j] = 1.0 / cj;
        LOGT[j] = log(cj);
    }

    double c2 = -0x1.00006000541aap-1;
    double c3 =  0x1.55560a86fae9cp-2;

    /* Inspect 0x3f639588 */
    float x0 = u2f(0x3f639588u);
    printf("0x3f639588: oracle=0x%08x  mode0=0x%08x  mode1=0x%08x  mode2=0x%08x\n",
           f2u(logf(x0)),
           f2u(cr_logf_mode(x0, 0, c2, c3)),
           f2u(cr_logf_mode(x0, 1, c2, c3)),
           f2u(cr_logf_mode(x0, 2, c2, c3)));

    /* Check exact distance to midpoint at 0x3f639588 */
    {
        uint32_t ux = 0x3f639588u;
        int e = -1;
        uint32_t mant = ux & 0x007fffffu;
        int j = (int)((mant + 0x00008000u) >> 16);
        double m = (double)u2f(0x3f800000u | mant);
        double r = fma(m, INVC[j], -1.0);
        double poly = r * fma(r, fma(r, c3, c2), 0x1.fffffffff6c3ap-1);
        double y = fma((double)e, 0x1.62e42fefa39efp-1, LOGT[j] + poly);
        double mid = 0.5 * ((double)u2f(0xbdf0f674u) + (double)u2f(0xbdf0f675u));
        printf("  j=%d r=%+.8f  y - mid = %+.4e (need y < mid => more negative, so dc2=%+.3e)\n",
               j, r, y - mid, (mid - y) / (r * r));
    }

    /* Try c2 shifted slightly more negative within our feasible box [-0.5000028619267, -0.5000028604089]
     * e.g., c2 = -0.5000028615 (-0x1.00006003p-1) and test ALL 2^32 floats! */
    double c2_try = -0.5000028615;
    double c3_try =  0.33333595;
    printf("Testing c2=%a, c3=%a on 0x3f639588: mode0=0x%08x (oracle=0x%08x)\n",
           c2_try, c3_try, f2u(cr_logf_mode(x0, 0, c2_try, c3_try)), f2u(logf(x0)));

    /* Run EXHAUSTIVE 2^32 check (all 4,294,967,296 float32 inputs)!! */
    uint64_t diffs = 0;
    for (uint64_t u = 0; u < 0x100000000ULL; u++) {
        float x = u2f((uint32_t)u);
        float ref = logf(x);
        float cr  = cr_logf_mode(x, 0, c2_try, c3_try);
        if (f2u(ref) != f2u(cr)) {
            if (diffs < 15)
                printf("  DIFF x=0x%08x: ref=0x%08x cr=0x%08x\n", (uint32_t)u, f2u(ref), f2u(cr));
            diffs++;
        }
    }
    printf("EXHAUSTIVE 2^32 cr_logf RESULT: diffs = %llu / 4294967296\n", (unsigned long long)diffs);
    return 0;
}
