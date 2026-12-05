#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_log2)(double) = log2;

    /* 1. Check powf(x, 1.0f), powf(x, 2.0f), powf(x, 0.0f) */
    int d_y1 = 0, d_y0 = 0;
    for (uint32_t u = 0x3f800000u; u < 0x40000000u; u += 13) {
        float x = u2f(u);
        if (f2u(p_powf(x, 1.0f)) != u) d_y1++;
        if (f2u(p_powf(x, 0.0f)) != 0x3f800000u) d_y0++;
    }
    printf("On [1, 2): powf(x, 1.0f) != x: %d, powf(x, 0.0f) != 1: %d\n", d_y1, d_y0);

    /* 2. Measure error curve of powf(2.0f, y) on y in [0, 1) -> find table size N_exp! */
    printf("\n=== powf(2.0f, y) error profile on y in [0, 0.125) (64 bins -> 1/512 width) ===\n");
    int bins[64] = {0}, pos[64] = {0}, neg[64] = {0};
    for (uint32_t u = 0x38000000u; u < 0x3e000000u; u++) {
        float y = u2f(u);
        if (y >= 0.125f) break;
        float a = p_powf(2.0f, y);
        double ex = p_exp2((double)y);
        float d = (float)ex;
        int b = (int)(y * 512.0f);
        if (b >= 64) b = 63;
        bins[b]++;
        if (f2u(a) != f2u(d)) {
            if (a > d) pos[b]++; else neg[b]++;
        }
    }
    for (int b = 0; b < 32; b++) {
        printf("b=%2d (y=%.5f..%.5f): +%3d -%3d (tot=%d)\n",
               b, b/512.0, (b+1)/512.0, pos[b], neg[b], bins[b]);
    }

    /* 3. Phase histogram of powf(2.0f, y) diffs on y in [0.5, 1.0) mod 1/N for N=16,32,64,128 */
    printf("\n=== Phase histogram of powf(2.0f, y) on y in [0.5, 1.0) ===\n");
    int Ns[] = { 16, 32, 64, 128 };
    for (int ni = 0; ni < 4; ni++) {
        int N = Ns[ni];
        int h[8] = {0}, s[8] = {0};
        for (uint32_t u = 0x3f000000u; u < 0x3f800000u; u++) {
            float y = u2f(u);
            float a = p_powf(2.0f, y);
            float d = (float)p_exp2((double)y);
            if (f2u(a) != f2u(d)) {
                double ph = y * N - floor(y * N);
                int b = (int)(ph * 8.0);
                if (b >= 8) b = 7;
                h[b]++;
                s[b] += (a > d ? 1 : -1);
            }
        }
        printf("N=%3d: ", N);
        for (int b = 0; b < 8; b++) printf("%4d(%+4d) ", h[b], s[b]);
        printf("\n");
    }

    /* 4. Phase histogram of powf(x, 128.0f) vs x in [1, 1.5) to find log2 table size N_log!
       Wait: at y = 1.0000001f (non-integer? No, just y = 0.0078125f = 1/128, or y = 32.0f!)
       Better: use y = 64.0f on x in [1, 1.5), where 64*log2(x) covers [0, 37] so exp2 error averages out,
       OR y = 1.0f! Wait: check d_y1 above! If d_y1 > 0, powf(x, 1.0f) ALSO shows log2 table directly!
       Let's test y = 32.0f AND y = 1.0f! */
    printf("\n=== Phase histogram of powf(x, 32.0f) on x in [1, 2) vs N_log ===\n");
    for (int ni = 0; ni < 4; ni++) {
        int N = Ns[ni];
        int h[8] = {0}, s[8] = {0};
        for (uint32_t u = 0x3f800000u; u < 0x3fc00000u; u += 3) {
            float x = u2f(u);
            float a = p_powf(x, 32.0f);
            float d = (float)p_exp2(32.0 * p_log2((double)x));
            if (f2u(a) != f2u(d)) {
                double ph = (x - 1.0) * N - floor((x - 1.0) * N);
                int b = (int)(ph * 8.0);
                if (b >= 8) b = 7;
                h[b]++;
                s[b] += (a > d ? 1 : -1);
            }
        }
        printf("N_log=%3d: ", N);
        for (int b = 0; b < 8; b++) printf("%4d(%+4d) ", h[b], s[b]);
        printf("\n");
    }
    return 0;
}
