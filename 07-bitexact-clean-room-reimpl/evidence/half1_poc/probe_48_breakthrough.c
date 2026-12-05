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

    double hd[16], C1d[16], C2d[16], Hz2d[16], D1d[16], D2d[16];
    {
        double z1=0, z2=0;
        for (int i=0;i<16;i++) {
            double xi = (i==0)?1.0:0.0;
            double out = (double)b0*xi + z1;
            z1 = (double)b1*xi - (double)a1*out + z2;
            z2 = (double)b2*xi - (double)a2*out;
            hd[i] = out;
            Hz2d[i] = z2; // z2 after sample i when impulse at 0!
        }
        C1d[0]=1; C1d[1]=-(double)a1; C2d[0]=0; C2d[1]=1;
        for (int i=2;i<16;i++) {
            C1d[i] = -(double)a1*C1d[i-1] - (double)a2*C1d[i-2];
            C2d[i] = -(double)a1*C2d[i-1] - (double)a2*C2d[i-2];
        }
        // After k samples of zero input starting from (z1, z2):
        // z1_after_k = C1d[k]*z1 + C2d[k]*z2
        // z2_after_k = -a2*y[k-1] = (-a2*C1d[k-1])*z1 + (-a2*C2d[k-1])*z2
        for (int i=1;i<16;i++) {
            D1d[i] = -(double)a2 * C1d[i-1];
            D2d[i] = -(double)a2 * C2d[i-1];
        }
    }
    float H[16], C1[16], C2[16], Hz2[16], D1[16], D2[16];
    for (int i=0;i<16;i++) {
        H[i]=(float)hd[i]; C1[i]=(float)C1d[i]; C2[i]=(float)C2d[i];
        Hz2[i]=(float)Hz2d[i]; D1[i]=(float)D1d[i]; D2[i]=(float)D2d[i];
    }

    // === PART 1: Check 8-wide impulse n=12..15 ===
    printf("=== PART 1: 8-wide impulse n=12..15 ===\n");
    float z1_8 = fmaf(-a1, ref_imp8[7], -a2*ref_imp8[6]);
    float z2_8 = -a2 * ref_imp8[7];
    // Wait: what if z1_8, z2_8 came from the matrix update at n=0..7?!
    float z1_8m = H[8]; // since x[0]=1, x[1..7]=0, z1=z2=0 -> z1 after 8 samples IS H[8]!
    float z2_8m = Hz2[7]; // -a2*hd[7]
    printf("z1_8(scalar)=%08x vs H[8]=%08x | z2_8(scalar)=%08x vs Hz2[7]=%08x\n",
           bits(z1_8), bits(z1_8m), bits(z2_8), bits(z2_8m));
    for (int k=4; k<8; k++) {
        float nofma = (C1[k]*z1_8) + (C2[k]*z2_8);
        float nofma_m = (C1[k]*z1_8m) + (C2[k]*z2_8m);
        float c2c1_m = fmaf(C2[k], z2_8m, C1[k]*z1_8m);
        // What if lanes 4..7 use state from y[8..11] via 4-wide matrix?
        // Wait: z1_12 = fma(C2[4], z2_8, C1[4]*z1_8), z2_12 = fma(D2[4], z2_8, D1[4]*z1_8)
        float z1_12m = fmaf(C2[4], z2_8, C1[4]*z1_8);
        float z2_12m = fmaf(D2[4], z2_8, D1[4]*z1_8);
        float p_m4 = fmaf(C2[k-4], z2_12m, C1[k-4]*z1_12m);
        // What if C1[4..7] is computed in f32 from C1[0..3]?! No, check!
        printf("n=%2d: apple=%08x | nofma=%08x(%+d) | c2c1_m=%08x(%+d) | nofma_m=%08x(%+d) | m4=%08x(%+d)\n",
               8+k, bits(ref_imp8[8+k]),
               bits(nofma),   (int)(bits(nofma)-bits(ref_imp8[8+k])),
               bits(c2c1_m),  (int)(bits(c2c1_m)-bits(ref_imp8[8+k])),
               bits(nofma_m), (int)(bits(nofma_m)-bits(ref_imp8[8+k])),
               bits(p_m4),    (int)(bits(p_m4)-bits(ref_imp8[8+k])));
    }

    // === PART 2: Test 4-wide sys with FULL MATRIX z1 & z2 update! ===
    printf("\n=== PART 2: 4-wide sys with FULL MATRIX z1 & z2 update ===\n");
    for (int ord = 0; ord < 4; ord++) {
        for (int zord = 0; zord < 4; zord++) {
            float z1=0, z2=0;
            int diffs=0, first=-1;
            for (int b=0; b<4096; b+=4) {
                float y[4];
                for (int k=0;k<4;k++) {
                    float acc;
                    if (ord == 0) {
                        acc = fmaf(C2[k], z2, C1[k]*z1);
                        for (int j=0;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                    } else if (ord == 1) {
                        acc = H[k]*x[b];
                        for (int j=1;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                        acc = fmaf(C1[k], z1, acc);
                        acc = fmaf(C2[k], z2, acc);
                    } else if (ord == 2) {
                        // Reverse j: j=k..0 after state
                        acc = fmaf(C2[k], z2, C1[k]*z1);
                        for (int j=k;j>=0;j--) acc = fmaf(H[k-j], x[b+j], acc);
                    } else {
                        // (state) + (x_sum)
                        float xs = H[k]*x[b];
                        for (int j=1;j<=k;j++) xs = fmaf(H[k-j], x[b+j], xs);
                        acc = xs + fmaf(C2[k], z2, C1[k]*z1);
                    }
                    y[k] = acc;
                    if (bits(y[k]) != bits(ref_sys4[b+k])) { if (first<0) first=b+k; diffs++; }
                }
                float zn1, zn2;
                if (zord == 0) {
                    zn1 = fmaf(C2[4], z2, C1[4]*z1);
                    for (int j=0;j<4;j++) zn1 = fmaf(H[4-j], x[b+j], zn1);
                    zn2 = fmaf(D2[4], z2, D1[4]*z1);
                    for (int j=0;j<4;j++) zn2 = fmaf(Hz2[3-j], x[b+j], zn2);
                } else if (zord == 1) {
                    zn1 = fmaf(C2[4], z2, C1[4]*z1);
                    for (int j=0;j<4;j++) zn1 = fmaf(H[4-j], x[b+j], zn1);
                    zn2 = fmaf(-a2, y[3], b2*x[b+3]);
                } else if (zord == 2) {
                    // x first then state
                    zn1 = H[4]*x[b];
                    for (int j=1;j<4;j++) zn1 = fmaf(H[4-j], x[b+j], zn1);
                    zn1 = fmaf(C2[4], z2, fmaf(C1[4], z1, zn1));
                    zn2 = Hz2[3]*x[b];
                    for (int j=1;j<4;j++) zn2 = fmaf(Hz2[3-j], x[b+j], zn2);
                    zn2 = fmaf(D2[4], z2, fmaf(D1[4], z1, zn2));
                } else {
                    // z1 = fma(C2[4],z2,C1[4]*z1) + x; z2 = fma(b2, x[3], -a2*y[3])
                    // wait: try j=3..0
                    zn1 = fmaf(C2[4], z2, C1[4]*z1);
                    for (int j=3;j>=0;j--) zn1 = fmaf(H[4-j], x[b+j], zn1);
                    zn2 = fmaf(D2[4], z2, D1[4]*z1);
                    for (int j=3;j>=0;j--) zn2 = fmaf(Hz2[3-j], x[b+j], zn2);
                }
                z1 = zn1; z2 = zn2;
            }
            if (diffs < 100 || first > 356)
                printf("ord=%d zord=%d: diffs=%4d/4096 first=%d\n", ord, zord, diffs, first);
        }
    }
    return 0;
}
