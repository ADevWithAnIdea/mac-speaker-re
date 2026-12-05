#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
};

static void run_os_v(int mode, const float *x, int N, int bs, float *y) {
    float hf[49], he[25], ho[24], he2[25], ho2[24];
    float he_r[25], ho_r[24], he2_r[25], ho2_r[24];
    for (int k=0;k<49;k++) hf[k] = (float)OS1_HALF[abs(k-24)];
    for (int j=0;j<25;j++) { he[j]=hf[2*j]; he2[j]=2.0f*hf[2*j]; he_r[24-j]=he[j]; he2_r[24-j]=he2[j]; }
    for (int j=0;j<24;j++) { ho[j]=hf[2*j+1]; ho2[j]=2.0f*hf[2*j+1]; ho_r[23-j]=ho[j]; ho2_r[23-j]=ho2[j]; }
    /* mode 0: stride=1 F=-1 (25+24)
     * mode 1: C_stride=2 up, A_stride=2 dn, F=-1 (25+24)
     * mode 2: stride=1 F=+1 (25+24)
     * mode 3: polyphase P=25+25 (ho padded with 1 zero -> 25 taps!)
     * mode 4: polyphase P=28+28 (zero padded to mult of 4!)
     * mode 5: polyphase F=-2 directly into hf[49]!! (vDSP_conv(pad, 1, hf+48, -2, ..., 25)!)
     */
    float hist1[32]={0}, hist_e[32]={0}, hist_o[32]={0}, hist2[64]={0};
    for (int pos = 0; pos < N; pos += bs) {
        int n = (pos + bs <= N) ? bs : (N - pos);
        if (mode == 0 || mode == 2 || mode == 5) {
            float pad1[512+24], ze[512], zo[512], pade[512+24], pado[512+24], ye[512], yo[512];
            memcpy(pad1, hist1, 24*4); memcpy(pad1+24, x+pos, n*4); memcpy(hist1, pad1+n, 24*4);
            if (mode == 0) {
                vDSP_conv(pad1, 1, he2+24, -1, ze, 1, n, 25);
                vDSP_conv(pad1+1, 1, ho2+23, -1, zo, 1, n, 24);
            } else if (mode == 2) {
                vDSP_conv(pad1, 1, he2_r, +1, ze, 1, n, 25);
                vDSP_conv(pad1+1, 1, ho2_r, +1, zo, 1, n, 24);
            } else {
                float hf2[49]; for (int k=0;k<49;k++) hf2[k] = 2.0f*hf[k];
                vDSP_conv(pad1, 1, hf2+48, -2, ze, 1, n, 25);
                vDSP_conv(pad1+1, 1, hf2+47, -2, zo, 1, n, 24);
            }
            memcpy(pade, hist_e, 24*4); memcpy(pade+24, ze, n*4); memcpy(hist_e, pade+n, 24*4);
            memcpy(pado, hist_o, 24*4); memcpy(pado+24, zo, n*4); memcpy(hist_o, pado+n, 24*4);
            if (mode == 0) {
                vDSP_conv(pade, 1, he+24, -1, ye, 1, n, 25);
                vDSP_conv(pado, 1, ho+23, -1, yo, 1, n, 24);
            } else if (mode == 2) {
                vDSP_conv(pade, 1, he_r, +1, ye, 1, n, 25);
                vDSP_conv(pado, 1, ho_r, +1, yo, 1, n, 24);
            } else {
                vDSP_conv(pade, 1, hf+48, -2, ye, 1, n, 25);
                vDSP_conv(pado, 1, hf+47, -2, yo, 1, n, 24);
            }
            vDSP_vadd(ye, 1, yo, 1, y+pos, 1, n);
        } else if (mode == 1) {
            float pad1[512+24], z2[1024+48], ye[512], yo[512];
            memcpy(pad1, hist1, 24*4); memcpy(pad1+24, x+pos, n*4); memcpy(hist1, pad1+n, 24*4);
            memcpy(z2, hist2, 48*4);
            vDSP_conv(pad1, 1, he2+24, -1, z2+48, 2, n, 25);
            vDSP_conv(pad1+1, 1, ho2+23, -1, z2+49, 2, n, 24);
            memcpy(hist2, z2+2*n, 48*4);
            vDSP_conv(z2, 2, he+24, -1, ye, 1, n, 25);
            vDSP_conv(z2+1, 2, ho+23, -1, yo, 1, n, 24);
            vDSP_vadd(ye, 1, yo, 1, y+pos, 1, n);
        } else if (mode == 3) {
            float ho25[25]={0}, ho2_25[25]={0};
            for (int j=0;j<24;j++) { ho25[j]=ho[j]; ho2_25[j]=ho2[j]; }
            float pad1[512+24], ze[512], zo[512], pade[512+24], pado[512+24], ye[512], yo[512];
            memcpy(pad1, hist1, 24*4); memcpy(pad1+24, x+pos, n*4); memcpy(hist1, pad1+n, 24*4);
            vDSP_conv(pad1, 1, he2+24, -1, ze, 1, n, 25);
            vDSP_conv(pad1, 1, ho2_25+24, -1, zo, 1, n, 25);
            memcpy(pade, hist_e, 24*4); memcpy(pade+24, ze, n*4); memcpy(hist_e, pade+n, 24*4);
            memcpy(pado, hist_o, 24*4); memcpy(pado+24, zo, n*4); memcpy(hist_o, pado+n, 24*4);
            vDSP_conv(pade, 1, he+24, -1, ye, 1, n, 25);
            vDSP_conv(pado, 1, ho25+24, -1, yo, 1, n, 25);
            vDSP_vadd(ye, 1, yo, 1, y+pos, 1, n);
        } else {
            /* mode 4: P=28 padded */
            float he28[28]={0}, ho28[28]={0}, he2_28[28]={0}, ho2_28[28]={0};
            for (int j=0;j<25;j++) { he28[j]=he[j]; he2_28[j]=he2[j]; }
            for (int j=0;j<24;j++) { ho28[j]=ho[j]; ho2_28[j]=ho2[j]; }
            float pad1[512+27], ze[512], zo[512], pade[512+27], pado[512+27], ye[512], yo[512];
            memcpy(pad1, hist1, 27*4); memcpy(pad1+27, x+pos, n*4); memcpy(hist1, pad1+n, 27*4);
            vDSP_conv(pad1, 1, he2_28+27, -1, ze, 1, n, 28);
            vDSP_conv(pad1, 1, ho2_28+27, -1, zo, 1, n, 28);
            memcpy(pade, hist_e, 27*4); memcpy(pade+27, ze, n*4); memcpy(hist_e, pade+n, 27*4);
            memcpy(pado, hist_o, 27*4); memcpy(pado+27, zo, n*4); memcpy(hist_o, pado+n, 27*4);
            vDSP_conv(pade, 1, he28+27, -1, ye, 1, n, 28);
            vDSP_conv(pado, 1, ho28+27, -1, yo, 1, n, 28);
            vDSP_vadd(ye, 1, yo, 1, y+pos, 1, n);
        }
    }
}

int main(void) {
    float x[512];
    for (int i=0;i<512;i++) x[i] = 0.25f * sinf(2.0f*(float)M_PI*10000.0f*i/48000.0f);
    int bss[] = {1, 2, 3, 4, 7, 8, 15, 16, 32};
    const char *names[] = {"str1 F=-1 (25+24)", "str2 F=-1 (25+24)", "str1 F=+1 (25+24)", "str1 P=25+25", "str1 P=28+28", "F=-2 into hf49"};
    printf("ORACLE TARGET: bs=1,2,3 (vs512=311, vs1=0), bs=4 (vs512=278, vs1=103), bs=8==bs=4, bs=16 (vs512=0!)\n\n");
    for (int m = 0; m < 6; m++) {
        float y512[512], y1[512], yb[512];
        run_os_v(m, x, 512, 512, y512);
        run_os_v(m, x, 512, 1, y1);
        printf("mode=%d (%-18s): ", m, names[m]);
        for (int bi = 0; bi < 9; bi++) {
            int bs = bss[bi];
            run_os_v(m, x, 512, bs, yb);
            int d512 = 0, d1 = 0;
            for (int i=0;i<512;i++) { if (f2u(yb[i])!=f2u(y512[i])) d512++; if (f2u(yb[i])!=f2u(y1[i])) d1++; }
            printf("b%d(%d/%d) ", bs, d512, d1);
        }
        printf("\n");
    }
    return 0;
}
