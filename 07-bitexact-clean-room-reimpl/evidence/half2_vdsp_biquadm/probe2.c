#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static int ulp_diff(float a, float b) {
    uint32_t ua = f2u(a), ub = f2u(b);
    if (ua == ub) return 0;
    int32_t sa = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    int64_t d = (int64_t)sa - (int64_t)sb;
    if (d < 0) d = -d;
    return (d > 1000000) ? 1000000 : (int)d;
}

static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

static void fill_coeffs(double *coeffs, size_t n_sec, size_t n_ch) {
    for (size_t s = 0; s < n_sec; s++) {
        for (size_t c = 0; c < n_ch; c++) {
            double f0 = 80.0 + 37.3 * (double)s + 19.7 * (double)c;
            double fs = 48000.0;
            double w0 = 2.0 * M_PI * f0 / fs;
            double Q = 4.0 + 0.7 * (double)s + 0.3 * (double)c;
            double A = 1.4142135623730951 + 0.05 * (double)s - 0.03 * (double)c;
            double alpha = sin(w0) / (2.0 * Q);
            double a0 = 1.0 + alpha / A;
            double b0 = (1.0 + alpha * A) / a0;
            double b1 = (-2.0 * cos(w0)) / a0;
            double b2 = (1.0 - alpha * A) / a0;
            double a1 = (-2.0 * cos(w0)) / a0;
            double a2 = (1.0 - alpha / A) / a0;
            double *dst = coeffs + (s * n_ch + c) * 5;
            dst[0] = b0; dst[1] = b1; dst[2] = b2; dst[3] = a1; dst[4] = a2;
        }
    }
}

int main(void) {
    const size_t N = 32;
    float in_rand[32], in_imp[32];
    gen_audio(in_rand, N, 12345);
    memset(in_imp, 0, sizeof(in_imp));
    in_imp[0] = 1.0f;

    double c1[5];
    fill_coeffs(c1, 1, 1);
    double c2[10];
    memcpy(c2, c1, 5 * sizeof(double));
    memcpy(c2 + 5, c1, 5 * sizeof(double));

    printf("Coeffs f64: b0=%.17g b1=%.17g b2=%.17g a1=%.17g a2=%.17g\n",
           c1[0], c1[1], c1[2], c1[3], c1[4]);
    printf("Coeffs f32: b0=%.9g b1=%.9g b2=%.9g a1=%.9g a2=%.9g\n\n",
           (float)c1[0], (float)c1[1], (float)c1[2], (float)c1[3], (float)c1[4]);

    /* Compare C=2 bs=32 vs C=2 bs=1 vs C=1 bs=32 vs vDSP_biquad on random input */
    float out_c2_32[2][32], out_c2_1[2][32], out_c1_32[32], out_bq[32];
    {
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c2, 1, 2);
        const float *ins[2] = {in_rand, in_rand};
        float *outs[2] = {out_c2_32[0], out_c2_32[1]};
        vDSP_biquadm(s, ins, 1, outs, 1, N);
        vDSP_biquadm_DestroySetup(s);
    }
    {
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c2, 1, 2);
        for (size_t i = 0; i < N; i++) {
            const float *ins[2] = {in_rand + i, in_rand + i};
            float *outs[2] = {out_c2_1[0] + i, out_c2_1[1] + i};
            vDSP_biquadm(s, ins, 1, outs, 1, 1);
        }
        vDSP_biquadm_DestroySetup(s);
    }
    {
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c1, 1, 1);
        const float *ins[1] = {in_rand};
        float *outs[1] = {out_c1_32};
        vDSP_biquadm(s, ins, 1, outs, 1, N);
        vDSP_biquadm_DestroySetup(s);
    }
    {
        vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(c1, 1);
        float delay[4] = {0, 0, 0, 0};
        vDSP_biquad(s, delay, in_rand, 1, out_bq, 1, N);
        vDSP_biquad_DestroySetup(s);
    }

    printf("=== First 16 samples on random input ===\n");
    printf(" i |   c2_bs32     |   c2_bs1     (u) |   c1_bs32    (u) | vDSP_biquad  (vs c1:%du)\n", 0);
    for (size_t i = 0; i < 16; i++) {
        printf("%2zu | %+.9g | %+.9g (%d) | %+.9g (%d) | %+.9g (vs c1:%d, vs c2:%d)\n",
               i,
               out_c2_32[0][i],
               out_c2_1[0][i], ulp_diff(out_c2_32[0][i], out_c2_1[0][i]),
               out_c1_32[i], ulp_diff(out_c2_32[0][i], out_c1_32[i]),
               out_bq[i], ulp_diff(out_c1_32[i], out_bq[i]), ulp_diff(out_c2_32[0][i], out_bq[i]));
    }

    /* Check why c2_bs1 differs ALREADY at sample 0, 1, 2! */
    printf("\n=== Detailed hex at i=0..5 for c2_bs32 vs c2_bs1 ===\n");
    float b0 = (float)c1[0], b1 = (float)c1[1], b2 = (float)c1[2];
    float a1 = (float)c1[3], a2 = (float)c1[4];
    for (size_t i = 0; i < 6; i++) {
        printf("i=%zu x=%+.9g (0x%08x) | c2_32=%+.9g (0x%08x) | c2_1=%+.9g (0x%08x) | diff=%.9g\n",
               i, in_rand[i], f2u(in_rand[i]),
               out_c2_32[0][i], f2u(out_c2_32[0][i]),
               out_c2_1[0][i], f2u(out_c2_1[0][i]),
               out_c2_1[0][i] - out_c2_32[0][i]);
    }

    /* Check i=0,1,2 with simple impulse + exact non-resonant easy numbers to see formula! */
    printf("\n=== Test with simple distinct coeffs on C=2 bs=1 vs bs=8 ===\n");
    double simple[10] = {
        1.1, 0.7, -0.3, -1.5, 0.6,
        1.1, 0.7, -0.3, -1.5, 0.6
    };
    float xin[8] = {1.0f, 0.5f, -0.25f, 0.125f, 0.75f, -0.33f, 0.2f, -0.1f};
    float yo8[2][8], yo1[2][8], yo1_c1[8], yo8_c1[8];
    {
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(simple, 1, 2);
        const float *ins[2] = {xin, xin};
        float *outs[2] = {yo8[0], yo8[1]};
        vDSP_biquadm(s, ins, 1, outs, 1, 8);
        vDSP_biquadm_DestroySetup(s);
    }
    {
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(simple, 1, 2);
        for (size_t i = 0; i < 8; i++) {
            const float *ins[2] = {xin + i, xin + i};
            float *outs[2] = {yo1[0] + i, yo1[1] + i};
            vDSP_biquadm(s, ins, 1, outs, 1, 1);
        }
        vDSP_biquadm_DestroySetup(s);
    }
    {
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(simple, 1, 1);
        for (size_t i = 0; i < 8; i++) {
            const float *ins[1] = {xin + i};
            float *outs[1] = {yo1_c1 + i};
            vDSP_biquadm(s, ins, 1, outs, 1, 1);
        }
        vDSP_biquadm_DestroySetup(s);
    }
    {
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(simple, 1, 1);
        const float *ins[1] = {xin};
        float *outs[1] = {yo8_c1};
        vDSP_biquadm(s, ins, 1, outs, 1, 8);
        vDSP_biquadm_DestroySetup(s);
    }
    for (size_t i = 0; i < 8; i++) {
        printf("i=%zu: c2_bs8=%+.9g (0x%08x) | c2_bs1=%+.9g (0x%08x) | c1_bs8=%+.9g (0x%08x) | c1_bs1=%+.9g (0x%08x)\n",
               i, yo8[0][i], f2u(yo8[0][i]), yo1[0][i], f2u(yo1[0][i]),
               yo8_c1[i], f2u(yo8_c1[i]), yo1_c1[i], f2u(yo1_c1[i]));
    }

    /* Check switching bs mid-stream: bs=2 then bs=1 then bs=5 vs bs=8 */
    printf("\n=== Switching block sizes mid-stream on C=2 ===\n");
    float yo_mix[2][8];
    {
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(simple, 1, 2);
        const float *ins[2] = {xin, xin};
        float *outs[2] = {yo_mix[0], yo_mix[1]};
        vDSP_biquadm(s, ins, 1, outs, 1, 2);
        ins[0] = xin + 2; ins[1] = xin + 2; outs[0] = yo_mix[0] + 2; outs[1] = yo_mix[1] + 2;
        vDSP_biquadm(s, ins, 1, outs, 1, 1);
        ins[0] = xin + 3; ins[1] = xin + 3; outs[0] = yo_mix[0] + 3; outs[1] = yo_mix[1] + 3;
        vDSP_biquadm(s, ins, 1, outs, 1, 5);
        vDSP_biquadm_DestroySetup(s);
    }
    for (size_t i = 0; i < 8; i++) {
        printf("i=%zu: bs8=%+.9g | mix(2,1,5)=%+.9g (diff=%+.9g, ulp=%d)\n",
               i, yo8[0][i], yo_mix[0][i], yo_mix[0][i] - yo8[0][i], ulp_diff(yo8[0][i], yo_mix[0][i]));
    }

    (void)b0; (void)b1; (void)b2; (void)a1; (void)a2;
    return 0;
}
