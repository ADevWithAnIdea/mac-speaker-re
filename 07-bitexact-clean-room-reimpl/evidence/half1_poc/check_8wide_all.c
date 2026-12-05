#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float ref[672];
    FILE *f = fopen("lsm_imp_bs8.f32", "rb"); fread(ref, 4, 672, f); fclose(f);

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

    float z1 = fmaf(-a1, H[7], -a2*H[6]);
    float z2 = -a2 * H[7];
    int diffs = 0, first = -1;
    for (int i=0;i<8;i++) if (bits(H[i]) != bits(ref[i])) { if (first<0) first=i; diffs++; }
    for (int b=8; b<672; b+=8) {
        float y[8];
        for (int k=0;k<4;k++) y[k] = fmaf(C2[k], z2, C1[k]*z1);
        for (int k=4;k<8;k++) y[k] = (C1[k]*z1) + (C2[k]*z2);
        for (int k=0;k<8;k++) {
            if (bits(y[k]) != bits(ref[b+k])) {
                if (first<0) first=b+k;
                if (diffs < 10) printf("diff at %d (lane %d): got=%08x ref=%08x (%+d)\n", b+k, k, bits(y[k]), bits(ref[b+k]), (int)(bits(y[k])-bits(ref[b+k])));
                diffs++;
            }
        }
        z1 = fmaf(-a1, y[7], -a2*y[6]);
        z2 = -a2 * y[7];
    }
    printf("8-wide impulse (lo=fma, hi=nofma): diffs=%d/672 first=%d\n", diffs, first);
    return 0;
}
