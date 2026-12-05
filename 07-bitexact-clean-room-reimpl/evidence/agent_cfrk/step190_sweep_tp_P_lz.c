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
static float eval_out_from_pk(float pk) {
    float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
    float g_buf[48], g_sm[24];
    for (int i = 0; i < 48; i++) g_buf[i] = gi;
    vDSP_conv(g_buf, 1, w_hs + 23, -1, g_sm, 1, 16, 24);
    return 0.5f * g_sm[0];
}

int main(void) {
    init_lim();
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    Sample s[150]; int N = (int)fread(s, sizeof(Sample), 150, f); fclose(f);

    /* P18_old (from step126 / step136) */
    const float H0[12] = {
        -0.008985052f,  0.016120173f, -0.028804940f,  0.051531751f,
        -0.110726977f,  1.052304268f,  0.148649097f, -0.064348511f,
         0.035940055f, -0.021273397f,  0.011891911f,  0.001849819f
    };

    /* Check ALL P = 12..32 and lead_z = 0..P-12 on ALL 150 samples of tp_batch_p18.bin! */
    for (int P = 12; P <= 24; P++) {
      for (int lz = 0; lz <= P - 12; lz++) {
        float Hp[32] = {0};
        for (int m = 0; m < 12; m++) Hp[lz + m] = H0[m];
        int nd = 0, max_u = 0;
        for (int i = 0; i < N; i++) {
            float pad[560] = {0}, out[512];
            for (int m = 0; m < 12; m++) pad[(P - 1) + 205 - (lz + m)] = s[i].x[m];
            vDSP_conv(pad, 1, Hp + P - 1, -1, out, 1, 512, (vDSP_Length)P);
            float o = eval_out_from_pk(fabsf(out[205]));
            int u = abs((int)f2u(o) - (int)f2u(s[i].out_ref));
            if (u) { nd++; if (u > max_u) max_u = u; }
        }
        /* Also check 3-tap m=4,5,6 on x37! */
        float x3[12] = {0}; x3[4]=s[37].x[4]; x3[5]=s[37].x[5]; x3[6]=s[37].x[6];
        float p1[560]={0}, p2[560]={0}, p3[560]={0}, o1[1], o2[512], o3[512];
        for (int m=0;m<12;m++) { p1[(P-1)-(lz+m)]=x3[m]; p2[(P-1)+205-(lz+m)]=x3[m]; p3[(P-1)+212-(lz+m)]=x3[m]; }
        vDSP_conv(p1,1,Hp+P-1,-1,o1,1,1,(vDSP_Length)P);
        vDSP_conv(p2,1,Hp+P-1,-1,o2,1,512,(vDSP_Length)P);
        vDSP_conv(p3,1,Hp+P-1,-1,o3,1,512,(vDSP_Length)P);
        int d1 = (int)f2u(o1[0]) - (int)f2u(o2[205]);
        int d2 = (int)f2u(o3[212]) - (int)f2u(o2[205]);
        if (nd <= 40 || d1 != 0 || d2 != 0) {
            printf("P=%2d lz=%2d: nd=%3d/150 max_u=%d | 3tap(1-205=%+d, 212-205=%+d)\n", P, lz, nd, max_u, d1, d2);
        }
      }
    }
    return 0;
}
