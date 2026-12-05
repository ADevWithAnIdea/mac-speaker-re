#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
};

/* Test 4 vDSP implementations of 2x OS on 512-sample 10 kHz sine across bs = 1,2,3,4,7,8,15,16,32,512!
 * m=0: polyphase vDSP_conv (25-tap even + 24-tap odd) for BOTH up and dn!
 * m=1: polyphase vDSP_conv (25-tap + 24-tap) for up, vDSP_desamp(D=2, P=49) for dn!
 * m=2: 49-tap vDSP_conv (2*n) for BOTH up and dn!
 * m=3: polyphase vDSP_conv (25-tap + 24-tap, padded to 25?)
 */
static void run_os(int mode, const float *x, int N, int bs, float *y) {
    float hf[49], h_rev[49], he[25], ho[24], he2[25], ho2[24];
    for (int k=0;k<49;k++) hf[k] = (float)OS1_HALF[abs(k-24)];
    for (int k=0;k<49;k++) h_rev[k] = hf[48-k];
    for (int j=0;j<25;j++) { he[j] = hf[2*j]; he2[j] = 2.0f * hf[2*j]; }
    for (int j=0;j<24;j++) { ho[j] = hf[2*j+1]; ho2[j] = 2.0f * hf[2*j+1]; }

    float hist1[24]={0}, hist_e[24]={0}, hist_o[24]={0}, hist2_u[48]={0}, hist2_d[48]={0};
    for (int pos = 0; pos < N; pos += bs) {
        int n = (pos + bs <= N) ? bs : (N - pos);
        if (mode == 0) {
            /* Polyphase vDSP_conv: up (N=n, P=25 and P=24) -> dn (N=n, P=25 and P=24) */
            float pad1[512+24], ze[512], zo[512];
            memcpy(pad1, hist1, 24*4); memcpy(pad1+24, x+pos, n*4); memcpy(hist1, pad1+n, 24*4);
            vDSP_conv(pad1, 1, he2 + 24, -1, ze, 1, n, 25);
            vDSP_conv(pad1 + 1, 1, ho2 + 23, -1, zo, 1, n, 24);
            float pade[512+24], pado[512+24], ye[512], yo[512];
            memcpy(pade, hist_e, 24*4); memcpy(pade+24, ze, n*4); memcpy(hist_e, pade+n, 24*4);
            memcpy(pado, hist_o, 24*4); memcpy(pado+24, zo, n*4); memcpy(hist_o, pado+n, 24*4);
            vDSP_conv(pade, 1, he + 24, -1, ye, 1, n, 25);
            vDSP_conv(pado, 1, ho + 23, -1, yo, 1, n, 24);
            vDSP_vadd(ye, 1, yo, 1, y+pos, 1, n);
        } else if (mode == 1) {
            /* Polyphase vDSP_conv up -> vDSP_desamp(D=2, P=49) dn */
            float pad1[512+24], ze[512], zo[512], omid[1024+48];
            memcpy(pad1, hist1, 24*4); memcpy(pad1+24, x+pos, n*4); memcpy(hist1, pad1+n, 24*4);
            vDSP_conv(pad1, 1, he2 + 24, -1, ze, 1, n, 25);
            vDSP_conv(pad1 + 1, 1, ho2 + 23, -1, zo, 1, n, 24);
            memcpy(omid, hist2_d, 48*4);
            for (int i=0;i<n;i++) { omid[48+2*i]=ze[i]; omid[48+2*i+1]=zo[i]; }
            memcpy(hist2_d, omid+2*n, 48*4);
            vDSP_desamp(omid, 2, h_rev, y+pos, n, 49);
        } else if (mode == 2) {
            /* 49-tap vDSP_conv (2*n) for up and dn */
            float oin[1024+48], omid[1024+48], oout[1024];
            memcpy(oin, hist2_u, 48*4);
            for (int i=0;i<n;i++) { oin[48+2*i]=2.0f*x[pos+i]; oin[48+2*i+1]=0.0f; }
            memcpy(hist2_u, oin+2*n, 48*4);
            memcpy(omid, hist2_d, 48*4);
            vDSP_conv(oin, 1, hf+48, -1, omid+48, 1, 2*n, 49);
            memcpy(hist2_d, omid+2*n, 48*4);
            vDSP_conv(omid, 1, hf+48, -1, oout, 1, 2*n, 49);
            for (int i=0;i<n;i++) y[pos+i] = oout[2*i];
        } else {
            /* 49-tap vDSP_conv up (2*n) -> vDSP_desamp(D=2, P=49) dn */
            float oin[1024+48], omid[1024+48];
            memcpy(oin, hist2_u, 48*4);
            for (int i=0;i<n;i++) { oin[48+2*i]=2.0f*x[pos+i]; oin[48+2*i+1]=0.0f; }
            memcpy(hist2_u, oin+2*n, 48*4);
            memcpy(omid, hist2_d, 48*4);
            vDSP_conv(oin, 1, hf+48, -1, omid+48, 1, 2*n, 49);
            memcpy(hist2_d, omid+2*n, 48*4);
            vDSP_desamp(omid, 2, h_rev, y+pos, n, 49);
        }
    }
}

int main(void) {
    float x[512];
    for (int i=0;i<512;i++) x[i] = 0.25f * sinf(2.0f*(float)M_PI*10000.0f*i/48000.0f);
    int bss[] = {1, 2, 3, 4, 7, 8, 15, 16, 32, 512};
    const char *mnames[] = {"poly vDSP_conv(25+24)", "poly up + desamp(49)", "49-tap vDSP_conv(2n)", "49-tap up + desamp"};
    printf("ORACLE TARGET: bs=1,2,3 same (vs512=311), jump at bs=4 (vs512=278, bs4==bs8), jump at bs=16 (vs512=0!)\n\n");
    for (int m = 0; m < 4; m++) {
        float y512[512], y1[512], yb[512];
        run_os(m, x, 512, 512, y512);
        run_os(m, x, 512, 1, y1);
        printf("=== mode=%d (%s) ===\n", m, mnames[m]);
        for (int bi = 0; bi < 9; bi++) {
            int bs = bss[bi];
            run_os(m, x, 512, bs, yb);
            int d512 = 0, d1 = 0;
            for (int i=0;i<512;i++) { if (f2u(yb[i])!=f2u(y512[i])) d512++; if (f2u(yb[i])!=f2u(y1[i])) d1++; }
            printf("  bs=%2d: vs512=%3d vs1=%3d\n", bs, d512, d1);
        }
    }
    return 0;
}
