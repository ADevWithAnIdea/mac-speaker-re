#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static uint32_t rng = 0xdeadbeefu;
static float randf(void) {
    uint32_t x = rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng = x;
    return ((float)(int32_t)x) * 0x1.0p-31f;
}

int main(void) {
    /* Realistic stable biquad coefficients (4 sections) */
    double coeffs[20] = {
        0.131106439916626,  0.262212879833252,  0.131106439916626, -0.747789178258504,  0.272214937925007,
        0.854080685463467, -1.708161370926934,  0.854080685463467, -1.682150615014474,  0.734172126839394,
        0.067455273889072,  0.134910547778144,  0.067455273889072, -1.142980502539901,  0.412801598096189,
        0.923456789123456, -1.456789123456789,  0.654321987654321, -1.321098765432109,  0.543210987654321
    };

    /* 1. Inspect Delay buffer contents after running N=1, 2, 4, 8 samples for M=1, 2, 3! */
    printf("=== 1. Inspect Delay buffer for M=1, 2, 3 ===\n");
    for (int M = 1; M <= 3; M++) {
        vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, M);
        float x[16], y[16], d[16];
        for (int i = 0; i < 16; i++) x[i] = (i == 0) ? 1.0f : (float)(i + 1) * 0.125f;
        memset(d, 0, sizeof(d));
        for (int k = 0; k < 2*M + 4; k++) d[k] = 777.0f;
        for (int k = 0; k < 2*M + 2; k++) d[k] = 0.0f;
        vDSP_biquad(st, d, x, 1, y, 1, 5);
        printf("M=%d, N=5: y=[%.6f, %.6f, %.6f, %.6f, %.6f]\n", M, y[0], y[1], y[2], y[3], y[4]);
        printf("  Delay[0..%d]:", 2*M + 1);
        for (int k = 0; k < 2*M + 2; k++) printf(" [%d]=%.6f", k, d[k]);
        printf("  (sentinel=%g)\n", d[2*M + 2]);

        /* Check what standard DF-II gives for M=1..3! */
        if (M == 1) {
            float b0 = (float)coeffs[0], b1 = (float)coeffs[1], b2 = (float)coeffs[2];
            float a1 = (float)coeffs[3], a2 = (float)coeffs[4];
            float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            for (int i = 0; i < 5; i++) {
                float yi = b0*x[i] + b1*x1 + b2*x2 - a1*y1 - a2*y2;
                x2 = x1; x1 = x[i]; y2 = y1; y1 = yi;
            }
            printf("  Ref DF-I state: x1=%.6f x2=%.6f y1=%.6f y2=%.6f\n", x1, x2, y1, y2);
        }
        vDSP_biquad_DestroySetup(st);
    }

    /* 2. Check chunking / period invariance for M=1, 2, 3, 4! */
    printf("\n=== 2. Chunking / period invariance (N=64 full vs chunks of size C) ===\n");
    float x64[80], y_full[80], y_ch[80], d_full[16], d_ch[16];
    for (int i = 0; i < 80; i++) x64[i] = randf();
    for (int M = 1; M <= 4; M++) {
        vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, M);
        memset(d_full, 0, sizeof(d_full));
        vDSP_biquad(st, d_full, x64, 1, y_full, 1, 64);

        printf("M=%d: ", M);
        int chunks[] = {1, 2, 3, 4, 5, 7, 8, 12, 16, 32};
        for (int ci = 0; ci < 10; ci++) {
            int C = chunks[ci];
            memset(d_ch, 0, sizeof(d_ch));
            for (int off = 0; off < 64; off += C) {
                int len = (off + C <= 64) ? C : (64 - off);
                vDSP_biquad(st, d_ch, x64 + off, 1, y_ch + off, 1, len);
            }
            int diffs = 0;
            for (int i = 0; i < 64; i++) if (f2u(y_ch[i]) != f2u(y_full[i])) diffs++;
            printf("C=%d:%d ", C, diffs);
        }
        printf("\n");

        /* Also check alignment, non-unit stride, and in-place! */
        float y_al[80], y_st[160], y_ip[80];
        memset(d_ch, 0, sizeof(d_ch));
        vDSP_biquad(st, d_ch, x64 + 1, 1, y_al + 3, 1, 64);
        memset(d_full, 0, sizeof(d_full));
        vDSP_biquad(st, d_full, x64 + 1, 1, y_full, 1, 64);
        int d_al = 0;
        for (int i = 0; i < 64; i++) if (f2u(y_al[3 + i]) != f2u(y_full[i])) d_al++;

        memset(d_ch, 0, sizeof(d_ch));
        vDSP_biquad(st, d_ch, x64, 2, y_st, 3, 32);
        /* compare stride vs N=1 calls */
        memset(d_full, 0, sizeof(d_full));
        int d_st_n1 = 0, d_st_unit = 0;
        float x32[32], y32[32];
        for (int i = 0; i < 32; i++) x32[i] = x64[2 * i];
        vDSP_biquad(st, d_full, x32, 1, y32, 1, 32);
        for (int i = 0; i < 32; i++) if (f2u(y_st[3 * i]) != f2u(y32[i])) d_st_unit++;
        memset(d_full, 0, sizeof(d_full));
        for (int i = 0; i < 32; i++) {
            float yo;
            vDSP_biquad(st, d_full, &x32[i], 1, &yo, 1, 1);
            if (f2u(y_st[3 * i]) != f2u(yo)) d_st_n1++;
        }

        memcpy(y_ip, x64, 64 * 4);
        memset(d_ch, 0, sizeof(d_ch));
        vDSP_biquad(st, d_ch, y_ip, 1, y_ip, 1, 64);
        memset(d_full, 0, sizeof(d_full));
        vDSP_biquad(st, d_full, x64, 1, y_full, 1, 64);
        int d_ip = 0;
        for (int i = 0; i < 64; i++) if (f2u(y_ip[i]) != f2u(y_full[i])) d_ip++;

        printf("     align=%d  stride_vs_unit=%d  stride_vs_n1=%d  inplace=%d\n",
               d_al, d_st_unit, d_st_n1, d_ip);
        vDSP_biquad_DestroySetup(st);
    }

    /* 3. Check exact N=1 formula for M=1! Test DF-I (f32/f64, FMA orders)! */
    printf("\n=== 3. Check N=1 formula for M=1 ===\n");
    {
        vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, 1);
        float d[4] = {0.123f, -0.456f, 0.789f, -0.234f};
        float x1 = 0.54321f, y1;
        float d_in[4]; memcpy(d_in, d, 16);
        vDSP_biquad(st, d, &x1, 1, &y1, 1, 1);
        printf("  d_in  = [%.6f, %.6f, %.6f, %.6f]\n", d_in[0], d_in[1], d_in[2], d_in[3]);
        printf("  d_out = [%.6f, %.6f, %.6f, %.6f], y1 = %.9f (0x%08x)\n",
               d[0], d[1], d[2], d[3], y1, f2u(y1));
        float b0 = (float)coeffs[0], b1 = (float)coeffs[1], b2 = (float)coeffs[2];
        float a1 = (float)coeffs[3], a2 = (float)coeffs[4];
        /* Note: check which element of d is x[-1], x[-2], y[-1], y[-2]! */
        float cand_01 = b0*x1 + b1*d_in[0] + b2*d_in[1] - a1*d_in[2] - a2*d_in[3];
        float cand_10 = b0*x1 + b1*d_in[1] + b2*d_in[0] - a1*d_in[3] - a2*d_in[2];
        printf("  cand(d0=x1,d1=x2,d2=y1,d3=y2)=%.9f (0x%08x)\n", cand_01, f2u(cand_01));
        printf("  cand(d1=x1,d0=x2,d3=y1,d2=y2)=%.9f (0x%08x)\n", cand_10, f2u(cand_10));
        vDSP_biquad_DestroySetup(st);
    }

    return 0;
}
