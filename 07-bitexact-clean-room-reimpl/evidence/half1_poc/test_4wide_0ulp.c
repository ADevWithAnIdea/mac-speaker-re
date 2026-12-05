#include <stdio.h>
#include <stdint.h>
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

    float ref4[4096];
    FILE *f = fopen("lsm_sys_bs4.f32", "rb"); fread(ref4, 4, 4096, f); fclose(f);

    float b0 = from_bits(0x3f7d9dd7), b1 = from_bits(0xbff9c4c0), b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d), a2 = from_bits(0x3f74a04d);
    double hd[8], C1d[8], C2d[8];
    double z1d=0, z2d=0;
    for (int i=0;i<8;i++) {
        double xi = (i==0)?1.0:0.0;
        double out = (double)b0*xi + z1d;
        z1d = (double)b1*xi - (double)a1*out + z2d;
        z2d = (double)b2*xi - (double)a2*out;
        hd[i] = out;
    }
    C1d[0]=1; C1d[1]=-(double)a1; C2d[0]=0; C2d[1]=1;
    for (int i=2;i<8;i++) {
        C1d[i] = -(double)a1*C1d[i-1] - (double)a2*C1d[i-2];
        C2d[i] = -(double)a1*C2d[i-1] - (double)a2*C2d[i-2];
    }
    float H[8], C1[8], C2[8];
    for (int i=0;i<8;i++) { H[i]=(float)hd[i]; C1[i]=(float)C1d[i]; C2[i]=(float)C2d[i]; }

    // Test multiple ord & z1/z2 FMA variants!
    for (int zvar = 0; zvar < 4; zvar++) {
        for (int ord = 0; ord < 8; ord++) {
            float z1=0, z2=0;
            int diffs=0, first=-1;
            for (int b=0; b<4096; b+=4) {
                float y[4];
                for (int k=0;k<4;k++) {
                    float acc;
                    if (ord == 0) {
                        // state first (fma C2,z2, C1*z1), then j=0..k
                        acc = fmaf(C2[k], z2, C1[k]*z1);
                        for (int j=0;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                    } else if (ord == 1) {
                        // state first, then j=0..3 (including 0s: H_mat[k][j]*x[j])
                        // Wait: if H_mat[k][j]=0 for j>k, fmaf(0, x, acc) is exact!
                        // What about j=k..0?
                        acc = fmaf(C2[k], z2, C1[k]*z1);
                        for (int j=k;j>=0;j--) acc = fmaf(H[k-j], x[b+j], acc);
                    } else if (ord == 2) {
                        // x first (j=0..k), then C1, then C2
                        acc = H[k]*x[b];
                        for (int j=1;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                        acc = fmaf(C1[k], z1, acc);
                        acc = fmaf(C2[k], z2, acc);
                    } else if (ord == 3) {
                        // x first (j=0..k), then C2, then C1
                        acc = H[k]*x[b];
                        for (int j=1;j<=k;j++) acc = fmaf(H[k-j], x[b+j], acc);
                        acc = fmaf(C2[k], z2, acc);
                        acc = fmaf(C1[k], z1, acc);
                    } else if (ord == 4) {
                        // (x sum j=0..k) + fma(C2,z2, C1*z1)
                        float xs = H[k]*x[b];
                        for (int j=1;j<=k;j++) xs = fmaf(H[k-j], x[b+j], xs);
                        acc = xs + fmaf(C2[k], z2, C1[k]*z1);
                    } else if (ord == 5) {
                        // Two accumulators: acc1 = C1*z1 + x0 + x2, acc2 = C2*z2 + x1 + x3?
                        // No, for 4-wide x=0 we already know y = fmaf(C2, z2, C1*z1)!
                        // Try: x_mat_col0 = H[k]*x0 + C1*z1 + C2*z2?
                        // Try: fma(C1,z1,0) -> +x0 -> +x1 -> +x2 -> +x3 -> +C2*z2?
                        // Wait: try (C1*z1 + C2*z2) split: acc1 = fma(C2,z2,C1*z1) + fma(H[k-1],x1,H[k]*x0) + ...
                        float x0 = x[b], x1 = (k>=1)?x[b+1]:0, x2 = (k>=2)?x[b+2]:0, x3 = (k>=3)?x[b+3]:0;
                        float h0 = H[k], h1 = (k>=1)?H[k-1]:0, h2 = (k>=2)?H[k-2]:0, h3 = (k>=3)?H[k-3]:0;
                        float p0 = fmaf(h1, x1, h0*x0);
                        float p1 = fmaf(h3, x3, h2*x2);
                        acc = fmaf(C2[k], z2, C1[k]*z1) + (p0 + p1);
                    } else if (ord == 6) {
                        // Paired: (fma(C2,z2,C1*z1) + fma(h1,x1,h0*x0)) + fma(h3,x3,h2*x2)
                        float x0 = x[b], x1 = (k>=1)?x[b+1]:0, x2 = (k>=2)?x[b+2]:0, x3 = (k>=3)?x[b+3]:0;
                        float h0 = H[k], h1 = (k>=1)?H[k-1]:0, h2 = (k>=2)?H[k-2]:0, h3 = (k>=3)?H[k-3]:0;
                        float s = fmaf(C2[k], z2, C1[k]*z1);
                        float p0 = fmaf(h1, x1, fmaf(h0, x0, s));
                        float p1 = fmaf(h3, x3, h2*x2);
                        acc = p0 + p1;
                    } else {
                        // Reverse paired: fma(h0, x0, fma(h1, x1, ...)) + state
                        float x0 = x[b], x1 = (k>=1)?x[b+1]:0, x2 = (k>=2)?x[b+2]:0, x3 = (k>=3)?x[b+3]:0;
                        float h0 = H[k], h1 = (k>=1)?H[k-1]:0, h2 = (k>=2)?H[k-2]:0, h3 = (k>=3)?H[k-3]:0;
                        float s = fmaf(C2[k], z2, C1[k]*z1);
                        acc = fmaf(h0, x0, fmaf(h1, x1, fmaf(h2, x2, fmaf(h3, x3, s))));
                    }
                    y[k] = acc;
                    if (bits(y[k]) != bits(ref4[b+k])) { if (first<0) first=b+k; diffs++; }
                }
                if (zvar == 0) {
                    z1 = fmaf(-a1, y[3], fmaf(-a2, y[2], fmaf(b1, x[b+3], b2*x[b+2])));
                    z2 = fmaf(-a2, y[3], b2*x[b+3]);
                } else if (zvar == 1) {
                    z1 = fmaf(-a1, y[3], fmaf(-a2, y[2], fmaf(b2, x[b+2], b1*x[b+3])));
                    z2 = fmaf(-a2, y[3], b2*x[b+3]);
                } else if (zvar == 2) {
                    z1 = fmaf(b1, x[b+3], b2*x[b+2]) + fmaf(-a1, y[3], -a2*y[2]);
                    z2 = fmaf(-a2, y[3], b2*x[b+3]);
                } else {
                    z1 = fmaf(b2, x[b+2], b1*x[b+3]) + fmaf(-a1, y[3], -a2*y[2]);
                    z2 = fmaf(-a2, y[3], b2*x[b+3]);
                }
            }
            if (diffs < 100 || first > 356)
                printf("zvar=%d ord=%d: diffs=%4d/4096 first=%d\n", zvar, ord, diffs, first);
        }
    }
    return 0;
}
