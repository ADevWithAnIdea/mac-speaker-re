#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

typedef struct { float x[12]; float out_ref; } Sample;

static float w_hs[24], T_eff;
static void init_lim(void) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    double sw = 0.0;
    for (int k = 0; k < 24; k++) sw += sin(M_PI * (double)(k + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < 24; k++) w_hs[k] = (float)sin(M_PI * (double)(k + 1) / 25.0) * inv_sw;
}

static float eval_out_from_pk_512(float pk) {
    float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
    float g_buf[512+23], g_sm[512];
    for (int i = 0; i < 512+23; i++) g_buf[i] = gi;
    vDSP_conv(g_buf, 1, w_hs + 23, -1, g_sm, 1, 512, 24);
    return 0.5f * g_sm[256];
}

int main(void) {
    init_lim();
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    Sample s[150]; int N = (int)fread(s, sizeof(Sample), 150, f); fclose(f);

    /* Check ALL P = 12..48 with lz = P - 12 (trailing zeros in F = [h11..h0, 0..0]) AND lz = 0 (leading zeros in F)! */
    float H[12] = {
        u2f(0xbc1335de), u2f(0x3c840e50), u2f(0xbcebf82b), u2f(0x3d5312e9),
        u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c932),
        u2f(0x3d1335e6), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe)
    };
    int best_su = 999999;
    for (int P = 12; P <= 48; P++) {
      for (int lz = 0; lz <= P - 12; lz++) {
        float Hp[64] = {0};
        for (int m=0;m<12;m++) Hp[lz+m] = H[m];
        int nd = 0, su = 0, mu = 0;
        for (int i = 0; i < N; i++) {
            float pad[600] = {0}, out[512];
            for (int m=0;m<12;m++) pad[(P-1)+205-(lz+m)] = s[i].x[m];
            vDSP_conv(pad, 1, Hp+P-1, -1, out, 1, 512, (vDSP_Length)P);
            float o = eval_out_from_pk_512(fabsf(out[205]));
            int u = abs((int)f2u(o) - (int)f2u(s[i].out_ref));
            if (u) { nd++; su += u; if (u > mu) mu = u; }
        }
        if (su < best_su || su <= 65) {
            if (su < best_su) best_su = su;
            printf("P=%2d lz=%2d -> nd=%3d/150 sum_u=%3d max_u=%d\n", P, lz, nd, su, mu);
        }
      }
    }
    return 0;
}
