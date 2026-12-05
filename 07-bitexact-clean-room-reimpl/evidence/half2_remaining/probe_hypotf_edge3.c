#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static inline float cr_hypotf(float x, float y) {
    uint32_t ax = f2u(x) & 0x7fffffffu;
    uint32_t ay = f2u(y) & 0x7fffffffu;
    if (ax == 0x7f800000u || ay == 0x7f800000u) return u2f(0x7f800000u);
    if (ax > 0x7f800000u) return x + x; if (ay > 0x7f800000u) return y + y;
    double dx = (double)x, dy = (double)y;
    return (float)sqrt(dx * dx + dy * dy);
}

int main(void) {
    float (*volatile p_hypotf)(float, float) = hypotf;
    uint32_t sv[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu,
        0x00800000u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu,
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u,
        0x7fc12345u, 0xffc12345u, 0x7fa12345u, 0xffa12345u,
        0x7fc99999u, 0xffa99999u,
    };
    int n = (int)(sizeof(sv)/4), diffs = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float x = u2f(sv[i]), y = u2f(sv[j]);
            uint32_t a = f2u(p_hypotf(x, y)), m = f2u(cr_hypotf(x, y));
            if (a != m) {
                diffs++;
                if (diffs <= 25)
                    printf("DIFF hypotf(%08x, %08x): apple=%08x mine=%08x\n", sv[i], sv[j], a, m);
            }
        }
    }
    printf("hypotf special matrix (%d pairs): diffs = %d\n", n * n, diffs);

    /* Test Pythagorean / double-rounding edge cases where sqrt(dx*dx+dy*dy) is very close to float32 midpoint! */
    int dr_diffs = 0;
    uint64_t s = 0x9876543210abcdefULL;
    for (int i = 0; i < 5000000; i++) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t r1 = (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t r2 = (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
        /* Mix same-exponent, extreme-exponent, subnormals, overflow */
        uint32_t ux, uy;
        if ((i & 3) == 0) {
            uint32_t exp = (r1 % 254u) << 23;
            ux = exp | (r1 & 0x7fffffu);
            uy = exp | (r2 & 0x7fffffu);
        } else if ((i & 3) == 1) {
            ux = r1 & 0x00ffffffu; /* subnormal or tiny normal */
            uy = r2 & 0x00ffffffu;
        } else {
            ux = r1 & 0x7f7fffffu;
            uy = r2 & 0x7f7fffffu;
        }
        if (i & 8) ux |= 0x80000000u;
        if (i & 16) uy |= 0x80000000u;
        float x = u2f(ux), y = u2f(uy);
        if (f2u(p_hypotf(x, y)) != f2u(cr_hypotf(x, y))) {
            dr_diffs++;
            if (dr_diffs <= 10)
                printf("STRESS DIFF hypotf(%08x, %08x): apple=%08x mine=%08x\n",
                       ux, uy, f2u(p_hypotf(x, y)), f2u(cr_hypotf(x, y)));
        }
    }
    printf("hypotf 5M stress (incl. subnormals, same-exp, overflow): diffs = %d / 5,000,000\n", dr_diffs);
    return 0;
}
