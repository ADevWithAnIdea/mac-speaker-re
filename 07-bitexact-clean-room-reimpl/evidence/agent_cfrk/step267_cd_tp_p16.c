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
    double sw = 0.0; for (int k=0;k<24;k++) sw += sin(M_PI*(double)(k+1)/25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k=0;k<24;k++) w_hs[k] = (float)sin(M_PI*(double)(k+1)/25.0) * inv_sw;
}
static float eval_out_from_pk_512(float pk) {
    float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
    float g_buf[512+23], g_sm[512];
    for (int i=0;i<512+23;i++) g_buf[i] = gi;
    vDSP_conv(g_buf, 1, w_hs+23, -1, g_sm, 1, 512, 24);
    return 0.5f * g_sm[256];
}

/* Also check: what frame index inside 512 was used when generating tp_batch_p18.bin?
 * Check frame 200..215 (all mod 16 residues) for P=16! */
static int score_H(const Sample *s, int N, const uint32_t Hu[12], int P, int lz, int IF_sign, int fidx, int *out_nd, int *out_mu) {
    float Hp[64] = {0}, Hr[64] = {0};
    for (int m=0;m<12;m++) Hp[lz+m] = u2f(Hu[m]);
    for (int m=0;m<P;m++) Hr[m] = Hp[P-1-m];
    int nd=0, su=0, mu=0;
    for (int i=0;i<N;i++) {
        float pad[600]={0}, out[512];
        for (int m=0;m<12;m++) pad[(P-1)+fidx-(lz+m)] = s[i].x[m];
        if (IF_sign < 0) vDSP_conv(pad, 1, Hp+P-1, -1, out, 1, 512, (vDSP_Length)P);
        else vDSP_conv(pad, 1, Hr, 1, out, 1, 512, (vDSP_Length)P);
        float o = eval_out_from_pk_512(fabsf(out[fidx]));
        int u = abs((int)f2u(o) - (int)f2u(s[i].out_ref));
        if (u) { nd++; su+=u; if(u>mu)mu=u; }
    }
    if (out_nd) *out_nd = nd;
    if (out_mu) *out_mu = mu;
    return su;
}

int main(void) {
    init_lim();
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    Sample s[150]; int N = (int)fread(s, sizeof(Sample), 150, f); fclose(f);
    const uint32_t H0[12] = {
        0xbc1335deu, 0x3c840e50u, 0xbcebf82bu, 0x3d5312e9u,
        0xbde2c4e5u, 0x3f86b1e8u, 0x3e18377fu, 0xbd83c932u,
        0x3d1335e6u, 0xbcae4566u, 0x3c42d65du, 0x3af277feu
    };

    /* First check fidx = 200..215 for P=16, lz=0..4 (initial score without CD) */
    printf("=== Check P=16 lz=0..4 fidx=200..215 ===\n");
    for (int lz=0; lz<=4; lz++) {
        int best_su=999999, best_f=-1, bnd=0, bmu=0;
        for (int fidx=200; fidx<216; fidx++) {
            int nd, mu, su = score_H(s, N, H0, 16, lz, -1, fidx, &nd, &mu);
            if (su < best_su) { best_su=su; best_f=fidx; bnd=nd; bmu=mu; }
        }
        printf("  P=16 lz=%d best fidx=%d (mod16=%2d): nd=%3d/150 sum_u=%3d max_u=%d\n", lz, best_f, best_f%16, bnd, best_su, bmu);
    }

    /* Now run coordinate descent for key (P, lz, fidx) combos! */
    int configs[][3] = {
        {12, 0, 205}, {16, 0, 205}, {16, 0, 200}, {16, 4, 205}, {16, 4, 200}, {16, 2, 205}, {15, 0, 205}
    };
    for (int ci=0; ci<7; ci++) {
        int P=configs[ci][0], lz=configs[ci][1], fidx=configs[ci][2];
        uint32_t Hu[12]; memcpy(Hu, H0, sizeof(H0));
        int nd, mu, best_su = score_H(s, N, Hu, P, lz, -1, fidx, &nd, &mu);
        for (int r=0; r<5; r++) {
            int imp=0;
            for (int j=0; j<12; j++) {
                uint32_t orig=Hu[j], bv=orig;
                for (int d=-12; d<=12; d++) {
                    if (!d) continue;
                    Hu[j] = orig + (uint32_t)d;
                    int nd2, mu2, su = score_H(s, N, Hu, P, lz, -1, fidx, &nd2, &mu2);
                    if (su < best_su) { best_su=su; nd=nd2; mu=mu2; bv=Hu[j]; imp=1; }
                }
                Hu[j] = bv;
            }
            if (!imp) break;
        }
        printf("CD P=%2d lz=%d f=%d -> nd=%3d/150 sum_u=%3d max_u=%d\n", P, lz, fidx, nd, best_su, mu);
    }
    return 0;
}
