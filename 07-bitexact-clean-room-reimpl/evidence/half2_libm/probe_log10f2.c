#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    // Dump ALL diffs of log10f on [0.95, 1.05] to see the sign pattern & breakpoints!
    printf("=== LOG10F ALL DIFFS IN [0.98, 1.02] ===\n");
    uint32_t u0 = f2u(0.98f), u1 = f2u(1.02f);
    int cnt = 0;
    for (uint32_t u = u0; u <= u1; u++) {
        float x = u2f(u);
        float y = log10f(x);
        double ref = log10((double)x);
        float rf = (float)ref;
        if (f2u(y) != f2u(rf)) {
            int eb = (int)((f2u(rf) >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            double e = ((double)y - ref) / ulp;
            double extra = fabs(e) - 0.5;
            double sgn_extra = (e > 0) ? extra : -extra;
            if (cnt < 60) {
                printf("  x=0x%08x (%10.7f, x-1=%+10.7f): e=%+10.7f extra=%+10.7f ULP (abs_err=%+.3e)\n",
                       u, x, (double)x - 1.0, e, sgn_extra, sgn_extra * ulp);
            }
            cnt++;
        }
    }
    printf("Total diffs in [0.98, 1.02]: %d\n", cnt);

    // Also check if log10f(x) == (float)(log((double)x) * log10(e)) or (float)(log2((double)x) * log10(2))!
    uint64_t d_e = 0, d_2 = 0, d_10 = 0;
    const double LOG10E = 0.434294481903251827651128918916605082;
    const double LOG10_2 = 0.301029995663981195213738894724493027;
    for (uint32_t u = f2u(0.5f); u <= f2u(2.0f); u++) {
        float x = u2f(u);
        uint32_t ry = f2u(log10f(x));
        if (f2u((float)log10((double)x)) != ry) d_10++;
        if (f2u((float)(log((double)x) * LOG10E)) != ry) d_e++;
        if (f2u((float)(log2((double)x) * LOG10_2)) != ry) d_2++;
    }
    printf("\nOn [0.5, 2.0] (16,777,217 values):\n");
    printf("  vs (float)log10(x):          %llu diffs\n", d_10);
    printf("  vs (float)(log(x)*LOG10E):   %llu diffs\n", d_e);
    printf("  vs (float)(log2(x)*LOG10_2): %llu diffs\n", d_2);
    return 0;
}
