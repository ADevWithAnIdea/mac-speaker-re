#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32", "rb");
    float in2[4096*2]; fread(in2, sizeof(float), 4096*2, fi); fclose(fi);
    float x[4096] = {0};
    for (int i = 352; i < 4096; i++) x[i] = in2[(i-352)*2];

    float ref_imp8[672], ref_sys4[4096], ref_sys8[4096];
    FILE *f;
    f = fopen("lsm_imp_bs8.f32", "rb"); fread(ref_imp8, 4, 672, f); fclose(f);
    f = fopen("lsm_sys_bs4.f32", "rb"); fread(ref_sys4, 4, 4096, f); fclose(f);
    f = fopen("lsm_sys_bs8.f32", "rb"); fread(ref_sys8, 4, 4096, f); fclose(f);

    float b0 = from_bits(0x3f7d9dd7);
    float b1 = from_bits(0xbff9c4c0);
    float b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d);
    float a2 = from_bits(0x3f74a04d);

    // Precompute H[0..7], C1[0..7], C2[0..7] in double from f32 coeffs, cast to f32
    double hd[8], C1d[8], C2d[8];
    {
        double z1=0, z2=0;
        for (int i=0;i<8;i++) {
            double xi = (i==0)?1.0:0.0;
            double out = (double)b0*xi + z1;
            z1 = (double)b1*xi - (double)a1*out + z2;
            z2 = (double)b2*xi - (double)a2*out;
            hd[i] = out;
        }
        C1d[0]=1; C1d[1]=-(double)a1; C2d[0]=0; C2d[1]=1;
        for (int i=2;i<8;i++) {
            C1d[i] = -(double)a1*C1d[i-1] - (double)a2*C1d[i-2];
            C2d[i] = -(double)a1*C2d[i-1] - (double)a2*C2d[i-2];
        }
    }
    float H[8], C1[8], C2[8];
    for (int i=0;i<8;i++) { H[i]=(float)hd[i]; C1[i]=(float)C1d[i]; C2[i]=(float)C2d[i]; }

    // 1. Test 8-wide on impulse (lsm_imp_bs8.f32)
    {
        float z1 = fmaf(-a1, H[7], -a2*H[6]);
        float z2 = -a2 * H[7];
        int diffs = 0, first = -1;
        for (int i=0;i<8;i++) if (bits(H[i]) != bits(ref_imp8[i])) { if (first<0) first=i; diffs++; }
        for (int b=8; b<672; b+=8) {
            float y[8];
            for (int k=0;k<8;k++) {
                y[k] = fmaf(C2[k], z2, C1[k]*z1);
                if (bits(y[k]) != bits(ref_imp8[b+k])) { if (first<0) first=b+k; diffs++; }
            }
            z1 = fmaf(-a1, y[7], -a2*y[6]);
            z2 = -a2 * y[7];
        }
        printf("8-wide impulse direct C1/C2: diffs=%3d/672 first=%d\n", diffs, first);
    }

    // 2. Test 4-wide on real audio (lsm_sys_bs4.f32) with several FMA accumulation orders!
    for (int ord = 0; ord < 6; ord++) {
        float z1=0, z2=0;
        int diffs = 0, first = -1;
        for (int b=0; b<4096; b+=4) {
            float y[4];
            for (int k=0;k<4;k++) {
                float acc;
                if (ord == 0) {
                    // state first, then j=0..k ascending
                    acc = fmaf(C2[k], z2, C1[k]*z1);
                    for (int j=0;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                } else if (ord == 1) {
                    // state first, then j=k..0 descending (i.e. H[0]*x[k], H[1]*x[k-1], ...)
                    acc = fmaf(C2[k], z2, C1[k]*z1);
                    for (int j=k;j>=0;j--) acc = fmaf(H[k-j], x[b+j], acc);
                } else if (ord == 2) {
                    // x first (j=0..k), then state C1, C2
                    acc = H[k]*x[b];
                    for (int j=1;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                    acc = fmaf(C1[k], z1, acc);
                    acc = fmaf(C2[k], z2, acc);
                } else if (ord == 3) {
                    // x first (j=k..0), then state C1, C2
                    acc = H[0]*x[b+k];
                    for (int j=k-1;j>=0;j--) acc = fmaf(H[k-j], x[b+j], acc);
                    acc = fmaf(C1[k], z1, acc);
                    acc = fmaf(C2[k], z2, acc);
                } else if (ord == 4) {
                    // (x sum) + fma(C2, z2, C1*z1)
                    float xs = H[k]*x[b];
                    for (int j=1;j<=k;j++) xs = fmaf(H[k-j], x[b+j], xs);
                    acc = xs + fmaf(C2[k], z2, C1[k]*z1);
                } else {
                    // Vector Toeplitz: acc starts at C1*z1, then C2*z2, then H[0]*x_vec + H[1]*shift1 + ...
                    // That's identical to ord=1! Try H[3]*shift3 + H[2]*shift2 + H[1]*shift1 + H[0]*x_vec + state
                    // Wait: for fixed k, j=0 is H[k], j=k is H[0]. What if we loop lag m=0..3: acc = fma(H[m], x_shifted[m], acc)?
                    // When m > k, x_shifted is 0! Wait: starting from acc = fma(C2,z2,C1*z1), adding 0 is exact!
                    // Try starting from H[0]*x[k], then m=1..3 (with 0s), then fma(C1,z1) then fma(C2,z2) -> ord 3.
                    // Try paired tree: (H[0]*x[k] + H[1]*x[k-1]) + (H[2]*x[k-2] + H[3]*x[k-3]) + fma(C2,z2,C1*z1)
                    float x0 = x[b+k];
                    float x1 = (k>=1)?x[b+k-1]:0.0f;
                    float x2 = (k>=2)?x[b+k-2]:0.0f;
                    float x3 = (k>=3)?x[b+k-3]:0.0f;
                    float p0 = fmaf(H[1], x1, H[0]*x0);
                    float p1 = fmaf(H[3], x3, H[2]*x2);
                    float ps = fmaf(C2[k], z2, C1[k]*z1);
                    acc = (p0 + p1) + ps;
                }
                y[k] = acc;
                if (bits(y[k]) != bits(ref_sys4[b+k])) { if (first<0) first=b+k; diffs++; }
            }
            float z2_prev = fmaf(b2, x[b+2], -a2*y[2]);
            z1 = fmaf(-a1, y[3], fmaf(b1, x[b+3], z2_prev));
            z2 = fmaf(b2, x[b+3], -a2*y[3]);
        }
        printf("4-wide sys ord=%d: diffs=%4d/4096 first=%d\n", ord, diffs, first);
    }

    // 3. Test 8-wide on real audio (lsm_sys_bs8.f32) for ord=0, 1, 2, 3, 4!
    for (int ord = 0; ord < 5; ord++) {
        float z1=0, z2=0;
        int diffs = 0, first = -1;
        for (int b=0; b<4096; b+=8) {
            float y[8];
            for (int k=0;k<8;k++) {
                float acc;
                if (ord == 0) {
                    acc = fmaf(C2[k], z2, C1[k]*z1);
                    for (int j=0;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                } else if (ord == 1) {
                    acc = fmaf(C2[k], z2, C1[k]*z1);
                    for (int j=k;j>=0;j--) acc = fmaf(H[k-j], x[b+j], acc);
                } else if (ord == 2) {
                    acc = H[k]*x[b];
                    for (int j=1;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                    acc = fmaf(C1[k], z1, acc);
                    acc = fmaf(C2[k], z2, acc);
                } else if (ord == 3) {
                    acc = H[0]*x[b+k];
                    for (int j=k-1;j>=0;j--) acc = fmaf(H[k-j], x[b+j], acc);
                    acc = fmaf(C1[k], z1, acc);
                    acc = fmaf(C2[k], z2, acc);
                } else {
                    float xs = H[k]*x[b];
                    for (int j=1;j<=k;j++) xs = fmaf(H[k-j], x[b+j], xs);
                    acc = xs + fmaf(C2[k], z2, C1[k]*z1);
                }
                y[k] = acc;
                if (bits(y[k]) != bits(ref_sys8[b+k])) { if (first<0) first=b+k; diffs++; }
            }
            float z2_prev = fmaf(b2, x[b+6], -a2*y[6]);
            z1 = fmaf(-a1, y[7], fmaf(b1, x[b+7], z2_prev));
            z2 = fmaf(b2, x[b+7], -a2*y[7]);
        }
        printf("8-wide sys ord=%d: diffs=%4d/4096 first=%d\n", ord, diffs, first);
    }
    return 0;
}
