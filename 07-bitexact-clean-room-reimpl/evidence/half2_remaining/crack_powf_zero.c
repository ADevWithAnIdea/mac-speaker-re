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

    double EXP2_T[128];
    for (int j = 0; j < 128; j++) EXP2_T[j] = p_exp2((double)j / 128.0);
    double E1 = 0x1.62e4453e23d98p-1, E2 = 0x1.ebfbdf095d509p-3;

    /* 1. Print ALL diffs of powf(2, y) in [-1, 1) with residual v - mid */
    int cnt = 0;
    for (uint32_t u = 0x38000000u; u < 0x3f800000u; u += 1) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            double dy = (double)y, kd = rint(dy * 128.0);
            int64_t k = (int64_t)kd;
            double r = dy - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double v = scale * fma(r, fma(r, E2, E1), 1.0);
            float a = p_powf(2.0f, y);
            if (f2u((float)v) != f2u(a)) {
                cnt++;
                if (cnt <= 25) {
                    double mid = 0.5 * ((double)a + (double)(float)v);
                    printf("p2 diff #%2d: y=%+.8f j=%3d r=%+.7e (v-mid)/scale=%+.3e\n",
                           cnt, y, (int)(k&127), r, (v - mid) / scale);
                }
            }
        }
    }
    printf("Total powf(2, y) diffs in [-1, 1) (~218M floats): %d\n", cnt);

    /* 2. Full special-case matrix for powf(x, y) */
    printf("\n=== Special-case matrix for powf(x, y) ===\n");
    struct { const char *name; uint32_t u; } vals[] = {
        {"+0",    0x00000000u}, {"-0",    0x80000000u},
        {"+sub",  0x00000001u}, {"-sub",  0x80000001u},
        {"+0.5",  0x3f000000u}, {"-0.5",  0xbf000000u},
        {"+1",    0x3f800000u}, {"-1",    0xbf800000u},
        {"+1.5",  0x3fc00000u}, {"-1.5",  0xbfc00000u},
        {"+2",    0x40000000u}, {"-2",    0xc0000000u},
        {"+3",    0x40400000u}, {"-3",    0xc0400000u},
        {"+2^23", 0x4b000000u}, {"+2^23+1",0x4b000001u}, {"+2^24", 0x4b800000u},
        {"+Inf",  0x7f800000u}, {"-Inf",  0xff800000u},
        {"+qNaN", 0x7fc12345u}, {"-qNaN", 0xffc12345u},
        {"+sNaN", 0x7fa12345u}, {"-sNaN", 0xffa12345u},
    };
    int nv = (int)(sizeof(vals)/sizeof(vals[0]));
    /* Print interesting special results (NaNs, Infs, -0, +-1, negative x) */
    for (int i = 0; i < nv; i++) {
        for (int j = 0; j < nv; j++) {
            float x = u2f(vals[i].u), y = u2f(vals[j].u);
            float r = p_powf(x, y);
            uint32_t ur = f2u(r);
            /* Print NaN/Inf/signed-zero/negative-base cases selectively */
            if ((vals[i].u & 0x7fffffffu) >= 0x7f800000u || (vals[j].u & 0x7fffffffu) >= 0x7f800000u ||
                (vals[i].u & 0x7fffffffu) == 0 || (vals[j].u & 0x7fffffffu) == 0 ||
                (vals[i].u == 0x3f800000u || vals[i].u == 0xbf800000u)) {
                if (i == 0 || i == 1 || i == 6 || i == 7 || i >= 17 || j == 0 || j == 1 || j >= 17)
                    if (j <= 1 || j == 4 || j == 6 || j == 10 || j == 12 || j >= 17)
                        printf("  powf(%7s, %7s) = %08x (%.6g)\n", vals[i].name, vals[j].name, ur, r);
            }
        }
    }
    return 0;
}
