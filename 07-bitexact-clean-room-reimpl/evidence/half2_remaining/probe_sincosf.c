#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* 1. Count diffs of sinf and cosf vs (float)sin((double)x) and (float)cos((double)x)
     *    in slices across [0, 2*pi] (step pi/16)! */
    printf("=== 1. Diffs of sinf & cosf vs f64 across [0, 2*pi] in slices of pi/16 ===\n");
    for (int k = 0; k < 32; k++) {
        double a = k * (M_PI / 16.0), b = (k + 1) * (M_PI / 16.0);
        uint32_t ua = f2u((float)a), ub = f2u((float)b);
        if (k == 0) ua = 0x38000000u; /* skip tiny x < 2^-15 in bin 0 summary */
        int ds = 0, dc = 0, ds_p = 0, ds_m = 0, dc_p = 0, dc_m = 0;
        double max_es = 0, max_ec = 0;
        for (uint32_t u = ua; u < ub; u++) {
            float x = u2f(u);
            float ys = sinf(x), yc = cosf(x);
            double es = sin((double)x), ec = cos((double)x);
            float esf = (float)es, ecf = (float)ec;
            if (f2u(ys) != f2u(esf)) {
                ds++;
                if (ys > esf) ds_p++; else ds_m++;
                double mid = 0.5 * ((double)ys + (double)esf);
                if (fabs(mid - es) > max_es) max_es = fabs(mid - es);
            }
            if (f2u(yc) != f2u(ecf)) {
                dc++;
                if (yc > ecf) dc_p++; else dc_m++;
                double mid = 0.5 * ((double)yc + (double)ecf);
                if (fabs(mid - ec) > max_ec) max_ec = fabs(mid - ec);
            }
        }
        printf("  [%2d..%2d]*pi/16 (N=%7u): sinf=%4d(+%3d/-%3d max=%.2e)  cosf=%4d(+%3d/-%3d max=%.2e)\n",
               k, k+1, ub - ua, ds, ds_p, ds_m, max_es, dc, dc_p, dc_m, max_ec);
    }

    /* 2. Check small x < 2^-10 for sinf(x) == x and cosf(x) == 1.0f */
    printf("\n=== 2. Small x threshold ===\n");
    for (uint32_t u = 0x39000000u; u < 0x3b800000u; u += 0x00100000u) {
        float x = u2f(u);
        int ds = (f2u(sinf(x)) != f2u((float)sin((double)x)));
        int dc = (f2u(cosf(x)) != f2u((float)cos((double)x)));
        if (ds || dc) printf("  0x%08x (%a): sin_diff=%d cos_diff=%d\n", u, x, ds, dc);
    }
    /* Check first diff in [0, 0x3f490fdb] (pi/4) */
    printf("First 10 sinf diffs in [0, pi/4]:\n");
    int shown = 0;
    for (uint32_t u = 0x30000000u; u < f2u((float)(M_PI/4.0)) && shown < 10; u++) {
        float x = u2f(u), y = sinf(x);
        double ex = sin((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            double mid = 0.5 * ((double)y + (double)exf);
            printf("  0x%08x (x=%.7f): sgn=%+d mid-ex=%+.3e /x^3=%+.3e /x^5=%+.3e\n",
                   u, x, y > exf ? 1 : -1, mid - ex, (mid-ex)/pow(x,3), (mid-ex)/pow(x,5));
            shown++;
        }
    }
    printf("First 10 cosf diffs in [0, pi/4]:\n");
    shown = 0;
    for (uint32_t u = 0x30000000u; u < f2u((float)(M_PI/4.0)) && shown < 10; u++) {
        float x = u2f(u), y = cosf(x);
        double ex = cos((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            double mid = 0.5 * ((double)y + (double)exf);
            printf("  0x%08x (x=%.7f): sgn=%+d mid-ex=%+.3e /x^2=%+.3e /x^4=%+.3e\n",
                   u, x, y > exf ? 1 : -1, mid - ex, (mid-ex)/pow(x,2), (mid-ex)/pow(x,4));
            shown++;
        }
    }

    /* 3. Check large arguments: does sinf/cosf use Cody-Waite or Payne-Hanek for huge x (1e3, 1e6, 1e12, 1e30)? */
    printf("\n=== 3. Large argument check (sinf & cosf vs f64 sin/cos) ===\n");
    double exps[] = {10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e10, 1e15, 1e25, 1e38};
    for (int ei = 0; ei < 12; ei++) {
        uint32_t u0 = f2u((float)exps[ei]);
        int ds = 0, dc = 0, max_us = 0, max_uc = 0;
        for (int k = 0; k < 10000; k++) {
            float x = u2f(u0 + k);
            float ys = sinf(x), yc = cosf(x);
            float es = (float)sin((double)x), ec = (float)cos((double)x);
            if (f2u(ys) != f2u(es)) {
                ds++;
                int u_d = abs((int)f2u(ys) - (int)f2u(es));
                if (u_d > max_us) max_us = u_d;
            }
            if (f2u(yc) != f2u(ec)) {
                dc++;
                int u_d = abs((int)f2u(yc) - (int)f2u(ec));
                if (u_d > max_uc) max_uc = u_d;
            }
        }
        printf("  x ~ %8.0e (0x%08x): sinf_diffs=%4d/10000 (max %d ulp)  cosf_diffs=%4d/10000 (max %d ulp)\n",
               exps[ei], u0, ds, max_us, dc, max_uc);
    }

    return 0;
}
