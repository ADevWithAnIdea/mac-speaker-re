#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    float (*volatile p_exp2f)(float) = exp2f;
    float (*volatile p_tanf)(float)  = tanf;
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_tan)(double)  = tan;

    /* 1. Probe exp2f on [0, 1) and [-150, 128) */
    int de_d64 = 0, de_p2 = 0, de_max = 0, de_tot = 0;
    for (uint32_t u = 0x38000000u; u < 0x3f800000u; u += 17) {
        float x = u2f(u);
        float a = p_exp2f(x);
        float d = (float)p_exp2((double)x);
        float p = p_powf(2.0f, x);
        de_tot++;
        if (f2u(a) != f2u(d)) {
            de_d64++;
            int err = abs((int)(f2u(a) - f2u(d)));
            if (err > de_max) de_max = err;
        }
        if (f2u(a) != f2u(p)) de_p2++;
    }
    printf("exp2f [0, 1) (%d pts): vs exp2_d64=%d (max_ulp=%d), vs powf(2,x)=%d\n",
           de_tot, de_d64, de_max, de_p2);

    /* Phase histogram of exp2f on [0.5, 1.0) for N=16,32,64,128 */
    int Ns[] = { 16, 32, 64, 128 };
    for (int ni = 0; ni < 4; ni++) {
        int N = Ns[ni], h[8] = {0}, s[8] = {0};
        for (uint32_t u = 0x3f000000u; u < 0x3f800000u; u += 3) {
            float x = u2f(u);
            float a = p_exp2f(x), d = (float)p_exp2((double)x);
            if (f2u(a) != f2u(d)) {
                double ph = x * N - floor(x * N);
                int b = (int)(ph * 8.0); if (b >= 8) b = 7;
                h[b]++; s[b] += (a > d ? 1 : -1);
            }
        }
        printf("exp2f N=%3d: ", N);
        for (int b = 0; b < 8; b++) printf("%4d(%+4d) ", h[b], s[b]);
        printf("\n");
    }

    /* exp2f specials */
    uint32_t esp[] = { 0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u,
                       0x7fc12345u, 0xffc12345u, 0x7fa12345u, 0xffa12345u,
                       0x43000000u, 0xc315ffffu, 0xc3160000u, 0xc3160001u };
    printf("exp2f specials:");
    for (int i = 0; i < (int)(sizeof(esp)/4); i++)
        printf(" %08x->%08x", esp[i], f2u(p_exp2f(u2f(esp[i]))));
    printf("\n\n");

    /* 2. Probe tanf on [0, pi/4], [pi/4, pi/2], and across exponents 0..127 */
    int dt_q0 = 0, dt_q1 = 0, dt_q0_tot = 0, dt_q1_tot = 0;
    for (uint32_t u = 0x3a000000u; u <= 0x3f490fdbu; u += 13) {
        float x = u2f(u); dt_q0_tot++;
        if (f2u(p_tanf(x)) != f2u((float)p_tan((double)x))) dt_q0++;
    }
    for (uint32_t u = 0x3f490fdcu; u <= 0x3fc90fdbu; u += 13) {
        float x = u2f(u); dt_q1_tot++;
        if (f2u(p_tanf(x)) != f2u((float)p_tan((double)x))) dt_q1++;
    }
    printf("tanf [0, pi/4]: vs tan_d64 = %d / %d\n", dt_q0, dt_q0_tot);
    printf("tanf [pi/4, pi/2]: vs tan_d64 = %d / %d\n", dt_q1, dt_q1_tot);

    /* Measure error profile of tanf on [0, pi/4] in 16 bins */
    double lo[16], hi[16];
    for (int b = 0; b < 16; b++) { lo[b] = -1.0; hi[b] = 1.0; }
    for (uint32_t u = 0x3b000000u; u <= 0x3f490fdbu; u += 3) {
        float x = u2f(u);
        int b = (int)(x / (M_PI / 4.0) * 16.0); if (b >= 16) b = 15;
        float a = p_tanf(x);
        double ex = p_tan((double)x);
        double h = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) - ex;
        double l = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) - ex;
        if (l > lo[b]) lo[b] = l;
        if (h < hi[b]) hi[b] = h;
    }
    printf("tanf error on [0, pi/4]:\n");
    for (int b = 0; b < 16; b++)
        printf("  b=%2d x=%.4f: [%+.3e, %+.3e]\n", b, (b+0.5)*M_PI/64.0, lo[b], hi[b]);

    /* Check tanf across exponents 1..127 vs tan_d64 */
    printf("\ntanf vs (float)tan((double)x) across exponents:\n");
    for (int e = 1; e <= 127; e += (e < 10 ? 1 : (e < 32 ? 2 : 16))) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int d = 0, mx = 0;
        for (uint32_t k = 0; k < 50000; k++) {
            float x = u2f(base + k * 157);
            float a = p_tanf(x), r = (float)p_tan((double)x);
            if (f2u(a) != f2u(r)) {
                d++;
                int u_err = abs((int)(f2u(a) - f2u(r)));
                if (u_err > mx) mx = u_err;
            }
        }
        printf("  exp=%3d: diffs=%5d / 50k (max_ulp=%d)\n", e, d, mx);
    }

    /* tanf specials */
    uint32_t tsp[] = { 0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
                       0x7f800000u, 0xff800000u, 0x7fc12345u, 0xffc12345u,
                       0x7fa12345u, 0xffa12345u };
    printf("tanf specials:");
    for (int i = 0; i < (int)(sizeof(tsp)/4); i++)
        printf(" %08x->%08x", tsp[i], f2u(p_tanf(u2f(tsp[i]))));
    printf("\n");
    return 0;
}
