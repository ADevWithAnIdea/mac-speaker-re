#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* Scan [0x3f900000, 0x3fa00000] in 64 steps of 0x4000, averaging 512 floats at each step */
    printf("Detailed scan of [0x3f900000 (1.125), 0x3fa00000 (1.250)]:\n");
    float xs[512], ys[512];
    int n = 512;
    for (int i = 0; i < 64; i++) {
        uint32_t u = 0x3f900000u + (uint32_t)i * 0x4000u;
        for (int k = 0; k < n; k++) xs[k] = u2f(u + k);
        vvlog2f(ys, xs, &n);
        double s = 0, mx = 0;
        for (int k = 0; k < n; k++) {
            double e = (double)ys[k] - log2((double)xs[k]);
            s += e;
            if (fabs(e) > mx) mx = fabs(e);
        }
        printf("  0x%08x (%.6f): avg=%+11.4e  max=%10.3e\n", u, u2f(u), s/n, mx);
    }

    /* Also check exact values at 1 + k/16 for k = -4..8 */
    printf("\nExact values at m = k/16:\n");
    for (int k = 12; k <= 23; k++) {
        float m = (float)k / 16.0f;
        float y;
        int one = 1;
        vvlog2f(&y, &m, &one);
        double ex = log2((double)m);
        printf("  m=%2d/16=%.4f (0x%08x): vv2=0x%08x (%+.9f) exact=%+.9f err=%+.3e\n",
               k, m, f2u(m), f2u(y), y, ex, (double)y - ex);
    }
    return 0;
}
