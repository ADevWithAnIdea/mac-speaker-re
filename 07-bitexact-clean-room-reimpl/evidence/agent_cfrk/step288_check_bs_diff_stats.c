#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static int ulp_diff(float a, float b) {
    uint32_t ua = f2u(a), ub = f2u(b);
    int32_t ia = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    return ia - ib;
}

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387,  1.7212848e-20
};

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    float x[1024], r1[1024], r4[1024], r16[1024];
    snprintf(path, sizeof(path), "%s/os1_wn_in.f32", dir); FILE *f = fopen(path, "rb"); fread(x, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_wn_bs1.f32", dir); f = fopen(path, "rb"); fread(r1, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_wn_bs4.f32", dir); f = fopen(path, "rb"); fread(r4, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_wn_bs16.f32", dir); f = fopen(path, "rb"); fread(r16, 4, 1024, f); fclose(f);

    double rms4 = 0, rms16 = 0, max4 = 0, max16 = 0;
    for (int i = 24; i < 1024; i++) {
        double e4 = fabs((double)r4[i] - r1[i]), e16 = fabs((double)r16[i] - r1[i]);
        rms4 += e4 * e4; rms16 += e16 * e16;
        if (e4 > max4) max4 = e4;
        if (e16 > max16) max16 = e16;
    }
    printf("Oracle WN: r4-r1 rms=%.3e max=%.3e | r16-r1 rms=%.3e max=%.3e\n",
           sqrt(rms4/1000), max4, sqrt(rms16/1000), max16);

    // Self-correlation test: arch 0 with OS1_HALF vs OS1_HALF + 1e-6 perturbation
    float hf[50]={0}, he2[25]={0}, ho2[25]={0}, hfB[50]={0}, he2B[25]={0}, ho2B[25]={0};
    for (int k = 0; k < 49; k++) {
        hf[k] = (float)OS1_HALF[abs(k - 24)];
        hfB[k] = (float)(OS1_HALF[abs(k - 24)] * (1.0 + 1e-6 * ((k % 3) - 1)));
    }
    for (int j = 0; j < 25; j++) {
        he2[j] = 2*hf[2*j]; ho2[j] = 2*hf[2*j+1];
        he2B[j] = 2*hfB[2*j]; ho2B[j] = 2*hfB[2*j+1];
    }
    float a1[1024], a4[1024], a16[1024], b1[1024], b4[1024], b16[1024];
    float *As[3] = {a1, a4, a16}, *Bs[3] = {b1, b4, b16};
    int bss[3] = {1, 4, 16};
    for (int bi = 0; bi < 3; bi++) {
        int bs = bss[bi];
        for (int ver = 0; ver < 2; ver++) {
            float *out = ver ? Bs[bi] : As[bi];
            float *f_he = ver ? he2B : he2, *f_ho = ver ? ho2B : ho2, *f_hf = ver ? hfB : hf;
            float xh[32]={0}, z2h[64]={0};
            for (int pos = 0; pos < 1024; pos += bs) {
                int n = (pos+bs<=1024)?bs:(1024-pos);
                float px[1100]={0}, ze[1024], zo[1024], pz[2200]={0};
                memcpy(px, xh, 24*4); memcpy(px+24, x+pos, n*4); memcpy(xh, px+n, 24*4);
                vDSP_conv(px, 1, f_he+24, -1, ze, 1, n, 25);
                vDSP_conv(px, 1, f_ho+24, -1, zo, 1, n, 25);
                memcpy(pz, z2h, 48*4);
                for (int i=0;i<n;i++){ pz[48+2*i]=ze[i]; pz[48+2*i+1]=zo[i]; }
                memcpy(z2h, pz+2*n, 48*4);
                for (int i=0;i<n;i++) vDSP_dotpr(pz+2*i, 1, f_hf, 1, out+pos+i, 49);
            }
        }
    }
    int md4=0, md16=0, t4=0, t16=0;
    double corr4 = 0, na4 = 0, nb4 = 0, corr16 = 0, na16 = 0, nb16 = 0;
    for (int i = 24; i < 1024; i++) {
        int d4a = ulp_diff(a4[i], a1[i]), d4b = ulp_diff(b4[i], b1[i]);
        int d16a = ulp_diff(a16[i], a1[i]), d16b = ulp_diff(b16[i], b1[i]);
        if (d4a) t4++;
        if (d4a && d4a == d4b) md4++;
        if (d16a) t16++;
        if (d16a && d16a == d16b) md16++;
        double ea4 = a4[i]-a1[i], eb4 = b4[i]-b1[i];
        corr4 += ea4*eb4; na4 += ea4*ea4; nb4 += eb4*eb4;
        double ea16 = a16[i]-a1[i], eb16 = b16[i]-b1[i];
        corr16 += ea16*eb16; na16 += ea16*ea16; nb16 += eb16*eb16;
    }
    printf("Self-corr (1e-6 pert): md4=%d/%d (r=%.3f) | md16=%d/%d (r=%.3f)\n",
           md4, t4, corr4/sqrt(na4*nb4), md16, t16, corr16/sqrt(na16*nb16));

    // Also compute float-diff correlation between arch 0 (OS1_HALF) and ORACLE!
    double oc4=0, oa4=0, ob4=0, oc16=0, oa16=0, ob16=0;
    for (int i = 24; i < 1024; i++) {
        double ea4 = a4[i]-a1[i], eb4 = r4[i]-r1[i];
        oc4 += ea4*eb4; oa4 += ea4*ea4; ob4 += eb4*eb4;
        double ea16 = a16[i]-a1[i], eb16 = r16[i]-r1[i];
        oc16 += ea16*eb16; oa16 += ea16*ea16; ob16 += eb16*eb16;
    }
    printf("Arch0 vs Oracle float-diff corr: r4=%.4f | r16=%.4f\n",
           oc4/sqrt(oa4*ob4), oc16/sqrt(oa16*ob16));
    return 0;
}
