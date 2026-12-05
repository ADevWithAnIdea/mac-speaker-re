#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;
    double (*volatile p_sin)(double) = sin;
    double (*volatile p_cos)(double) = cos;

    /* Check exact boundary around 120.0f for sinf */
    for (uint32_t u = 0x42effff8u; u <= 0x42f00020u; u++) {
        float x = u2f(u);
        float a = p_sinf(x);
        float d = (float)p_sin((double)x);
        if (f2u(a) != f2u(d) || u == 0x42f00000u || u == 0x42f00001u)
            printf("sin near 120: u=%08x x=%.9g apple=%08x d64=%08x diff=%d\n",
                   u, x, f2u(a), f2u(d), (int)(f2u(a)-f2u(d)));
    }

    /* Check exact boundary around 2^26 (0x4c800000) for cosf */
    for (uint32_t u = 0x4c7ffff0u; u <= 0x4c800100u; u++) {
        float x = u2f(u);
        float a = p_cosf(x);
        float d = (float)p_cos((double)x);
        if (f2u(a) != f2u(d) || u == 0x4c7fffffu || u == 0x4c800000u)
            printf("cos near 2^26: u=%08x x=%.9g apple=%08x d64=%08x diff=%d\n",
                   u, x, f2u(a), f2u(d), (int)(f2u(a)-f2u(d)));
    }

    /* Check error profile of sinf for x in [128, 256) grouped by quadrant q%4 and |r| */
    printf("\n--- Error profile of sinf in [128, 256) by (q&3) and |r| bin ---\n");
    int cnt[4][8] = {{0}}, dif[4][8] = {{0}}, pos[4][8] = {{0}}, neg[4][8] = {{0}};
    double sum_sign[4][8] = {{0}};
    double INV_PIO2 = 2.0 / M_PI;
    double PIO2_HI = 0x1.921fb54442d18p+0;
    double PIO2_LO = 0x1.1a62633145c07p-54;
    for (uint32_t u = 0x43000000u; u < 0x43800000u; u += 17) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        int bin = (int)(fabs(r) / (M_PI / 4.0) * 8.0);
        if (bin > 7) bin = 7;
        int q4 = (int)(q & 3);
        cnt[q4][bin]++;
        float a = p_sinf(x);
        float d = (float)p_sin(dx);
        if (f2u(a) != f2u(d)) {
            dif[q4][bin]++;
            double err = (double)a - p_sin(dx);
            if (err > 0) pos[q4][bin]++; else neg[q4][bin]++;
            sum_sign[q4][bin] += (err > 0 ? 1.0 : -1.0);
        }
    }
    for (int q4 = 0; q4 < 4; q4++) {
        printf("q4=%d: ", q4);
        for (int b = 0; b < 8; b++) {
            double pct = cnt[q4][b] ? 100.0 * dif[q4][b] / cnt[q4][b] : 0;
            printf("b%d:%4.1f%%(%+d) ", b, pct, pos[q4][b] - neg[q4][b]);
        }
        printf("\n");
    }

    /* Also check if sinf(x) for x > 120 equals (float)sin_something or float poly or double poly!
       Check midpoint crossings for sinf(x) in [128, 256) where q%4 == 0 and r in [0.1, 0.7] */
    printf("\n--- Sample exact residual (mid - exact_sin) at transitions in [128, 256) ---\n");
    int printed = 0;
    for (uint32_t u = 0x43000000u; u < 0x43100000u && printed < 20; u++) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        float a = p_sinf(x);
        double exact = p_sin(dx);
        float d = (float)exact;
        if (f2u(a) != f2u(d)) {
            /* compute midpoint between a and d */
            double mid = 0.5 * ((double)a + (double)d);
            double res = mid - exact;
            double ulp = fabs((double)a - (double)d);
            printf("q4=%lld r=%+10.7f exact=%+12.9f err_dir=%+d mid-exact=%+.3e (%.3f ulp)\n",
                   (long long)(q&3), r, exact, (a > d ? +1 : -1), res, (a > d ? +1 : -1)*fabs(res)/ulp);
            printed++;
        }
    }
    return 0;
}
