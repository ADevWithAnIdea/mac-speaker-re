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
    const float c1 = u2f(0x3fb8aa3bu);
    const float c2 = u2f(0xbf38aa2du);
    const float c3 = u2f(0x3ef638b0u);
    const float c4 = u2f(0xbeb8aa3bu);
    const float c5 = u2f(0x3e93ba2fu);

    /* Scan b=9, 10, 11 (0x3f824000 .. 0x3f832000) in steps of 0x400 (1024 floats) */
    printf("Fine scan of [0x3f824000, 0x3f832000]:\n");
    float xs[1024], ys[1024];
    int n = 1024;
    for (uint32_t u = 0x3f824000u; u < 0x3f832000u; u += 0x400u) {
        for (int i = 0; i < n; i++) xs[i] = u2f(u + i);
        vvlog2f(ys, xs, &n);
        int dt0 = 0, dt2 = 0;
        double st0 = 0, st2 = 0, sex = 0;
        for (int i = 0; i < n; i++) {
            float r = xs[i] - 1.0f;
            float r2 = r * r, r4 = r2 * r2;
            float p01 = fmaf(r, c2, c1);
            float t0 = r * fmaf(r2, fmaf(r, c4, c3), p01);
            float t2 = r * fmaf(r4, c5, fmaf(r2, fmaf(r, c4, c3), p01));
            if (f2u(t0) != f2u(ys[i])) dt0++;
            if (f2u(t2) != f2u(ys[i])) dt2++;
            st0 += (double)ys[i] - (double)t0;
            st2 += (double)ys[i] - (double)t2;
            sex += (double)ys[i] - log2((double)xs[i]);
        }
        printf("  0x%08x (r=%.6f): dt0=%4d dt2=%4d | vv2-t0=%+10.3e vv2-t2=%+10.3e vv2-ex=%+10.3e\n",
               u, u2f(u) - 1.0f, dt0, dt2, st0/n, st2/n, sex/n);
    }
    return 0;
}
