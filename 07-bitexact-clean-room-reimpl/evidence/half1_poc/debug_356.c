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

    float ref4[4096], ref8[4096];
    FILE *f = fopen("lsm_sys_bs4.f32", "rb"); fread(ref4, 4, 4096, f); fclose(f);
    f = fopen("lsm_sys_bs8.f32", "rb"); fread(ref8, 4, 4096, f); fclose(f);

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

    // Block 352..355 (z1=z2=0)
    float y[4];
    for (int k=0;k<4;k++) {
        float acc = H[k]*x[352];
        for (int j=1;j<=k;j++) acc = fmaf(H[k-j], x[352+j], acc);
        y[k] = acc;
        printf("k=%d: pred=%08x apple=%08x (%+d)\n", k, bits(y[k]), bits(ref4[352+k]), (int)(bits(y[k])-bits(ref4[352+k])));
    }

    // Check ALL possible z1 at 356!
    float z2p_b = fmaf(-a2, y[2], b2*x[354]);
    float z2p_a = fmaf(b2, x[354], -a2*y[2]);
    float z2p_nf = b2*x[354] - a2*y[2];

    float z1_cand[6];
    const char *zname[6] = {
        "fma(-a1,y3, fma(b1,x3, fma(-a2,y2,b2*x2)))",
        "fma(-a1,y3, fma(b1,x3, fma(b2,x2,-a2*y2)))",
        "fma(-a1,y3, (b1*x3) + fma(-a2,y2,b2*x2))",
        "fma(b1,x3, fma(-a1,y3, fma(-a2,y2,b2*x2)))",
        "fma(-a1,y3, fma(-a2,y2, fma(b1,x3, b2*x2)))",
        "fma(b2,x2, fma(-a2,y2, fma(-a1,y3, b1*x3)))"
    };
    z1_cand[0] = fmaf(-a1, y[3], fmaf(b1, x[355], z2p_b));
    z1_cand[1] = fmaf(-a1, y[3], fmaf(b1, x[355], z2p_a));
    z1_cand[2] = fmaf(-a1, y[3], (b1*x[355]) + z2p_b);
    z1_cand[3] = fmaf(b1, x[355], fmaf(-a1, y[3], z2p_b));
    z1_cand[4] = fmaf(-a1, y[3], fmaf(-a2, y[2], fmaf(b1, x[355], b2*x[354])));
    z1_cand[5] = fmaf(b2, x[354], fmaf(-a2, y[2], fmaf(-a1, y[3], b1*x[355])));

    printf("\nApple ref4[356] = %08x\n", bits(ref4[356]));
    for (int i=0;i<6;i++) {
        float y0_fma = fmaf(b0, x[356], z1_cand[i]);
        float y0_add = b0*x[356] + z1_cand[i];
        printf("  %s:\n    z1=%08x | fma=%08x(%+d) | add=%08x(%+d)\n",
               zname[i], bits(z1_cand[i]),
               bits(y0_fma), (int)(bits(y0_fma)-bits(ref4[356])),
               bits(y0_add), (int)(bits(y0_add)-bits(ref4[356])));
    }
    return 0;
}
