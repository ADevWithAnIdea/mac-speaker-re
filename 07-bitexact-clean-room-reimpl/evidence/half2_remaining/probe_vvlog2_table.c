#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* 1. Check where the table breakpoints are across ALL of [0x3f3504f4, 0x3fb504f3]
     *    Wait: at each table center c_j, the local error near c_j is ~0!
     *    Let's check m = k/16 and k/32 across [0.707, 1.414]! */
    printf("Check avg_err (window 512) at every 0x00020000 in [0x3f360000, 0x3fb40000]:\n");
    float xs[512], ys[512];
    int n = 512;
    for (uint32_t u = 0x3f360000u; u <= 0x3fb40000u; u += 0x00020000u) {
        for (int k = 0; k < n; k++) xs[k] = u2f(u + k);
        vvlog2f(ys, xs, &n);
        double s = 0;
        for (int k = 0; k < n; k++) s += (double)ys[k] - log2((double)xs[k]);
        printf("  0x%08x (%.6f): avg=%+11.4e\n", u, u2f(u), s / n);
    }

    /* 2. Check the exact value of vvlog2f at the suspected table centers!
     *    In [0.707, 1.0]: 0.75 (0x3f40), 0.8125 (0x3f50), 0.875 (0x3f60), 0.9375 (0x3f70)
     *    In [1.0, 1.414]: 1.0 (0x3f80), 1.125 (0x3f90), 1.25 (0x3fa0), 1.375 (0x3fb0)
     *    Wait: notice the mantissa step in [0.5, 1.0) is 0x00100000 = 1/16,
     *    and in [1.0, 2.0) is 0x00100000 = 1/8! BOTH are top 3 bits of mantissa!! */
    printf("\nCheck exact centers (top 3 bits of mantissa -> 0x3f400000 .. 0x3fb00000 step 0x100000):\n");
    uint32_t centers[] = {
        0x3f400000, 0x3f500000, 0x3f600000, 0x3f700000,
        0x3f800000, 0x3f900000, 0x3fa00000, 0x3fb00000
    };
    for (int i = 0; i < 8; i++) {
        uint32_t c = centers[i];
        float x = u2f(c), y;
        int one = 1;
        vvlog2f(&y, &x, &one);
        double ex = log2((double)x);
        float exf = (float)ex;
        printf("  c=0x%08x (%.6f): vv2=0x%08x  (float)log2=0x%08x  diff_ulp=%+d  err=%+.3e\n",
               c, x, f2u(y), f2u(exf), (int)f2u(y) - (int)f2u(exf), (double)y - ex);
    }

    /* 3. Check exact jump locations around 0x3f880000, 0x3f980000, 0x3fa80000 and in [0.707, 1.0] (0x3f38, 0x3f48, 0x3f58, 0x3f68, 0x3f78)! */
    printf("\nCheck transitions at 0x3f38..0x3fa8:\n");
    uint32_t mids[] = {0x3f380000, 0x3f480000, 0x3f580000, 0x3f680000, 0x3f780000,
                       0x3f880000, 0x3f980000, 0x3fa80000};
    for (int i = 0; i < 8; i++) {
        uint32_t m = mids[i];
        float a[256], b[256], ya[256], yb[256];
        int nn = 256;
        for (int k = 0; k < nn; k++) { a[k] = u2f(m - 256 + k); b[k] = u2f(m + k); }
        vvlog2f(ya, a, &nn);
        vvlog2f(yb, b, &nn);
        double sa = 0, sb = 0;
        for (int k = 0; k < nn; k++) {
            sa += (double)ya[k] - log2((double)a[k]);
            sb += (double)yb[k] - log2((double)b[k]);
        }
        printf("  mid=0x%08x (%.6f): before=%+11.4e  after=%+11.4e  jump=%+11.4e\n",
               m, u2f(m), sa/nn, sb/nn, (sb-sa)/nn);
    }
    return 0;
}
