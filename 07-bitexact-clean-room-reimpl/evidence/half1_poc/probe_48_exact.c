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

    double hd[16], C1d[16], C2d[16];
    {
        double z1=0, z2=0;
        for (int i=0;i<16;i++) {
            double xi = (i==0)?1.0:0.0;
            double out = (double)b0*xi + z1;
            z1 = (double)b1*xi - (double)a1*out + z2;
            z2 = (double)b2*xi - (double)a2*out;
            hd[i] = out;
        }
        C1d[0]=1; C1d[1]=-(double)a1; C2d[0]=0; C2d[1]=1;
        for (int i=2;i<16;i++) {
            C1d[i] = -(double)a1*C1d[i-1] - (double)a2*C1d[i-2];
            C2d[i] = -(double)a1*C2d[i-1] - (double)a2*C2d[i-2];
        }
    }
    float H[16], C1[16], C2[16];
    for (int i=0;i<16;i++) { H[i]=(float)hd[i]; C1[i]=(float)C1d[i]; C2[i]=(float)C2d[i]; }

    // === PART A: 8-wide impulse n=8..15 ===
    printf("=== PART A: 8-wide impulse n=8..15 ===\n");
    float z1_8 = fmaf(-a1, ref_imp8[7], -a2*ref_imp8[6]);
    float z2_8 = -a2 * ref_imp8[7];
    // What if lanes 4..7 use z1_mid, z2_mid from lanes 2, 3 (y[10], y[11])?!
    float z1_12 = fmaf(-a1, ref_imp8[11], -a2*ref_imp8[10]);
    float z2_12 = -a2 * ref_imp8[11];
    // What if lanes 4..7 use C1[4..7], C2[4..7] with C1*z1 + C2*z2 (reversed)?
    for (int k=0;k<8;k++) {
        float p_c2c1 = fmaf(C2[k], z2_8, C1[k]*z1_8);
        float p_c1c2 = fmaf(C1[k], z1_8, C2[k]*z2_8);
        float p_mid  = (k>=4) ? fmaf(C2[k-4], z2_12, C1[k-4]*z1_12) : p_c2c1;
        // Also check: what if C1[4..7] is computed from C1[0..3] in f32?!
        // Wait: in an 8-wide recursive doubling, C1[4..7] = C1[4]*C1[0..3] + ...
        float p_dbl  = (float)(C1d[k]*(double)z1_8 + C2d[k]*(double)z2_8);
        printf("n=%2d (k=%d): apple=%08x | c2c1=%08x(%+d) | c1c2=%08x(%+d) | mid=%08x(%+d) | dbl=%08x(%+d)\n",
               8+k, k, bits(ref_imp8[8+k]),
               bits(p_c2c1), (int)(bits(p_c2c1)-bits(ref_imp8[8+k])),
               bits(p_c1c2), (int)(bits(p_c1c2)-bits(ref_imp8[8+k])),
               bits(p_mid),  (int)(bits(p_mid) -bits(ref_imp8[8+k])),
               bits(p_dbl),  (int)(bits(p_dbl) -bits(ref_imp8[8+k])));
    }

    // === PART B: 4-wide sys z1, z2 update at b=352 -> 356 ===
    printf("\n=== PART B: 4-wide sys b=352..359 ===\n");
    for (int i=352; i<360; i++) {
        printf("i=%d: x=%08x (%+.7f)  apple_sys4=%08x (%+.7f)\n", i, bits(x[i]), x[i], bits(ref_sys4[i]), ref_sys4[i]);
    }
    // Check what z1 at 356 MUST be: ref_sys4[356] = fma(b0, x[356], z1) or b0*x[356] + z1
    // Test several z1/z2 update rules AND accumulation orders on full 4096!
    for (int zmode = 0; zmode < 6; zmode++) {
        for (int ord = 0; ord < 4; ord++) {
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
                        acc = H[k]*x[b];
                        for (int j=1;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                        acc = fmaf(C2[k], z2, fmaf(C1[k], z1, acc));
                    } else {
                        // Start with C1*z1, then C2*z2, then x[b], x[b+1]... (same as ord 0)
                        // Try: x[b+k]*H[0] + ... + state, OR: (H[0]*x[b+k] + ...) + (C1*z1 + C2*z2)
                        float xs = H[k]*x[b];
                        for (int j=1;j<=k;j++) xs = fmaf(H[k-j], x[b+j], xs);
                        acc = xs + fmaf(C2[k], z2, C1[k]*z1);
                    }
                    y[k] = acc;
                    if (bits(y[k]) != bits(ref_sys4[b+k])) { if (first<0) first=b+k; diffs++; }
                }
                if (zmode == 0) {
                    float z2p = fmaf(b2, x[b+2], -a2*y[2]);
                    z1 = fmaf(-a1, y[3], fmaf(b1, x[b+3], z2p));
                    z2 = fmaf(b2, x[b+3], -a2*y[3]);
                } else if (zmode == 1) {
                    float z2p = fmaf(-a2, y[2], b2*x[b+2]);
                    z1 = fmaf(-a1, y[3], fmaf(b1, x[b+3], z2p));
                    z2 = fmaf(-a2, y[3], b2*x[b+3]);
                } else if (zmode == 2) {
                    float z2p = fmaf(b2, x[b+2], -a2*y[2]);
                    z1 = fmaf(b1, x[b+3], fmaf(-a1, y[3], z2p));
                    z2 = fmaf(b2, x[b+3], -a2*y[3]);
                } else if (zmode == 3) {
                    float z2p = fmaf(-a2, y[2], b2*x[b+2]);
                    z1 = fmaf(b1, x[b+3], fmaf(-a1, y[3], z2p));
                    z2 = fmaf(-a2, y[3], b2*x[b+3]);
                } else if (zmode == 4) {
                    // Direct matrix for z1, z2!
                    // z1_next = H[4]*x0 + H[3]*x1 + H[2]*x2 + H[1]*x3 + C1[4]*z1 + C2[4]*z2  (Wait: y[4] with x[4]=0 IS z1_next!!)
                    float zn1 = fmaf(C2[4], z2, C1[4]*z1);
                    for (int j=0;j<4;j++) zn1 = fmaf(H[4-j], x[b+j], zn1);
                    // z2_next = fmaf(-a2, y[3], b2*x[b+3])
                    z1 = zn1;
                    z2 = fmaf(b2, x[b+3], -a2*y[3]);
                } else {
                    // Direct matrix for z1 AND z2:
                    // z2_next = y[5] - (-a1)*y[4] with x[4]=x[5]=0 = -a2*y[3] + b2*x[3]
                    // Wait: what if z1 = fmaf(b1, x[3], fmaf(b2, x[2], fmaf(-a1, y[3], -a2*y[2])))?!
                    z1 = fmaf(b1, x[b+3], fmaf(b2, x[b+2], fmaf(-a1, y[3], -a2*y[2])));
                    z2 = fmaf(b2, x[b+3], -a2*y[3]);
                }
            }
            if (diffs < 100 || first > 356)
                printf("zmode=%d ord=%d: diffs=%4d/4096 first=%d\n", zmode, ord, diffs, first);
            else if (ord == 0)
                printf("zmode=%d ord=%d: diffs=%4d/4096 first=%d\n", zmode, ord, diffs, first);
        }
    }
    return 0;
}
