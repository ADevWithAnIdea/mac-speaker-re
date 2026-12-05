#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Full 48-tap interleaved filter in causal order (phases p18, p38, p58, p78) */
static const float P18[12] = {
    -0.0089852773f,  0.0161200315f, -0.0288048126f,  0.0515317880f,
    -0.1107270345f,  1.0523042679f,  0.1486493498f, -0.0643485412f,
     0.0359401815f, -0.0212733652f,  0.0118919024f,  0.0018494299f
};
static const float P38[12] = {
    -0.0204805918f,  0.0358079597f, -0.0630271882f,  0.1099342480f,
    -0.2168296576f,  0.8440634012f,  0.5034250617f, -0.1802290976f,
     0.0964567065f, -0.0560242422f,  0.0317117572f, -0.0315798596f
};

static float w_hs[24], T_eff;

static float pk_to_out(float pk, int bs) {
    float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
    float g_buf[64];
    for (int i = 0; i < 64; i++) g_buf[i] = gi;
    float g_sm[64];
    vDSP_conv(g_buf, 1, w_hs + 23, -1, g_sm, 1, (vDSP_Length)(bs < 64 ? bs : 64), 24);
    /* Wait: for bs=1, g_sm[0] uses N=1! For bs=512, index 272 uses 272%16 == 0! */
    return 0.5f * g_sm[0];
}

int main(void) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    double sw = 0.0;
    for (int k = 0; k < 24; k++) sw += sin(M_PI * (double)(k + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < 24; k++) w_hs[k] = (float)sin(M_PI * (double)(k + 1) / 25.0) * inv_sw;

    /* Load x37 */
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    float buf13[13];
    fseek(f, 37 * 52, SEEK_SET);
    fread(buf13, 4, 13, f);
    fclose(f);
    float x37[12];
    for (int m = 0; m < 12; m++) x37[m] = buf13[m];

    /* Also test with OLD P18! */
    const float P18_old[12] = {
        -0.008985052f,  0.016120173f, -0.028804940f,  0.051531751f,
        -0.110726977f,  1.052304268f,  0.148649097f, -0.064348511f,
         0.035940055f, -0.021273397f,  0.011891911f,  0.001849819f
    };

    /* Build 48-tap 4x filter H48[0..47] (causal m4=0..47):
     * phase 0 (p18): m4 = 4*m + 0 -> P18_old[m] (or P18[m])
     * Wait: check both 12-tap strided, 48-tap zero-stuffed, and 12-tap contiguous! */
    const float *H = P18_old;

    /* Test A: vDSP_conv 12-tap contiguous (N=512, P=12) across pos=205..220 */
    printf("=== A: vDSP_conv contiguous (N=512, P=12) ===\n");
    for (int d = 0; d < 16; d++) {
        float pad[512 + 11] = {0}, out[512];
        int pos = 205 + d;
        for (int m = 0; m < 12; m++) pad[11 + pos - m] = x37[m];
        vDSP_conv(pad, 1, H + 11, -1, out, 1, 512, 12);
        printf(" d=%2d(p%%16=%2d): pk=0x%08x out=0x%08x\n", d, pos%16, f2u(out[pos]), f2u(pk_to_out(fabsf(out[pos]), 512)));
    }

    /* Test B: vDSP_conv 12-tap with output stride 4 (C_stride=4) */
    printf("\n=== B: vDSP_conv (N=512, P=12, C_stride=4) ===\n");
    for (int d = 0; d < 16; d++) {
        float pad[512 + 11] = {0}, out4[512 * 4] = {0};
        int pos = 205 + d;
        for (int m = 0; m < 12; m++) pad[11 + pos - m] = x37[m];
        vDSP_conv(pad, 1, H + 11, -1, out4, 4, 512, 12);
        float pk = fabsf(out4[pos * 4]);
        if (d == 0 || d == 7 || d == 11)
            printf(" d=%2d(p%%16=%2d): pk=0x%08x out=0x%08x\n", d, pos%16, f2u(pk), f2u(pk_to_out(pk, 512)));
    }

    /* Test C: vDSP_conv 4x zero-stuffed (N=2048, P=48) */
    printf("\n=== C: vDSP_conv 4x zero-stuffed (N=2048, P=48) ===\n");
    float H48[48] = {0};
    for (int m = 0; m < 12; m++) {
        H48[4*m + 0] = H[m];
        H48[4*m + 1] = P38[m];
        H48[4*m + 2] = P38[11 - m];
        H48[4*m + 3] = H[11 - m];
    }
    for (int d = 0; d < 16; d++) {
        float pad4[2048 + 47] = {0}, out4[2048] = {0};
        int pos = 205 + d;
        for (int m = 0; m < 12; m++) pad4[47 + 4*(pos - m)] = x37[m];
        vDSP_conv(pad4, 1, H48 + 47, -1, out4, 1, 2048, 48);
        float pk = fabsf(out4[4*pos]);
        printf(" d=%2d(p%%16=%2d): pk=0x%08x out=0x%08x\n", d, pos%16, f2u(pk), f2u(pk_to_out(pk, 512)));
    }

    /* Test D: vDSP_conv 12-tap with F_stride=-4 (strided kernel) */
    printf("\n=== D: vDSP_conv (N=512, P=12, F_stride=-4) ===\n");
    for (int d = 0; d < 16; d++) {
        float pad[512 + 11] = {0}, out[512] = {0};
        int pos = 205 + d;
        for (int m = 0; m < 12; m++) pad[11 + pos - m] = x37[m];
        vDSP_conv(pad, 1, H48 + 44, -4, out, 1, 512, 12);
        float pk = fabsf(out[pos]);
        if (d == 0 || d == 7 || d == 11)
            printf(" d=%2d(p%%16=%2d): pk=0x%08x out=0x%08x\n", d, pos%16, f2u(pk), f2u(pk_to_out(pk, 512)));
    }

    /* Test E: vDSP_conv with bs=1..32 on 4x zero-stuffed (N=4*bs, P=48) */
    printf("\n=== E: vDSP_conv 4x zero-stuffed vs bs (1..32) ===\n");
    int bss[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 32};
    for (int bi = 0; bi < 12; bi++) {
        int bs = bss[bi];
        /* Simulate peak at local offset (205 % bs) inside a block of size bs */
        int loc = 205 % bs;
        float pad4[4*32 + 47] = {0}, out4[4*32] = {0};
        /* Wait: in streaming bs blocks, input sample 205-m is at pad4[47 + 4*(loc - m)]! */
        for (int m = 0; m < 12; m++) pad4[47 + 4*(loc - m)] = x37[m];
        vDSP_conv(pad4, 1, H48 + 47, -1, out4, 1, (vDSP_Length)(4*bs), 48);
        float pk = fabsf(out4[4*loc]);
        printf(" bs=%2d(loc=%2d): pk=0x%08x out=0x%08x\n", bs, loc, f2u(pk), f2u(pk_to_out(pk, bs)));
    }

    /* Test F: vDSP_conv 12-tap with positive stride (correlation: reversed kernel stored forward!) */
    printf("\n=== F: vDSP_conv 12-tap correlation (F_stride=+1, rev kernel) ===\n");
    float Hrev[12];
    for (int m = 0; m < 12; m++) Hrev[m] = H[11 - m];
    for (int d = 0; d < 16; d++) {
        float pad[512 + 11] = {0}, out[512] = {0};
        int pos = 205 + d;
        for (int m = 0; m < 12; m++) pad[11 + pos - m] = x37[m];
        vDSP_conv(pad, 1, Hrev, 1, out, 1, 512, 12);
        float pk = fabsf(out[pos]);
        if (d == 0 || d == 7 || d == 11)
            printf(" d=%2d(p%%16=%2d): pk=0x%08x out=0x%08x\n", d, pos%16, f2u(pk), f2u(pk_to_out(pk, 512)));
    }

    /* Test G: vDSP_conv with input stride 2 (interleaved stereo!) */
    printf("\n=== G: vDSP_conv (A_stride=2, interleaved stereo!) ===\n");
    for (int d = 0; d < 16; d++) {
        float pad2[(512 + 11)*2] = {0}, out[512] = {0};
        int pos = 205 + d;
        for (int m = 0; m < 12; m++) pad2[(11 + pos - m)*2] = x37[m];
        vDSP_conv(pad2, 2, H + 11, -1, out, 1, 512, 12);
        float pk = fabsf(out[pos]);
        if (d == 0 || d == 7 || d == 11)
            printf(" d=%2d(p%%16=%2d): pk=0x%08x out=0x%08x\n", d, pos%16, f2u(pk), f2u(pk_to_out(pk, 512)));
    }

    return 0;
}
