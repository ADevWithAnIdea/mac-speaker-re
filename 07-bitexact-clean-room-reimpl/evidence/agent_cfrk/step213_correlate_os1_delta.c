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

static void run_os_cfg(int cfg, const float *x, int N, int bs, float *y) {
    float hf[49], he[25], ho[25]={0}, he2[25], ho2[25]={0}, ho_l[25]={0}, ho2_l[25]={0};
    for (int k=0;k<49;k++) hf[k] = (float)OS1_HALF[abs(k-24)];
    for (int j=0;j<25;j++) { he[j]=hf[2*j]; he2[j]=2.0f*hf[2*j]; }
    for (int j=0;j<24;j++) { ho[j]=hf[2*j+1]; ho2[j]=2.0f*hf[2*j+1]; ho_l[j+1]=ho[j]; ho2_l[j+1]=ho2[j]; }

    /* cfg 0: P=25+24 (F=-1)
     * cfg 1: P=25+25 [ho,0] up, [0,ho] dn (F=-1)
     * cfg 2: P=25+25 [0,ho] up, [ho,0] dn (F=-1)
     * cfg 3: P=25+24 (F=+1)
     * cfg 4: P=25+25 [ho,0] up, [0,ho] dn (F=+1)
     * cfg 5: P=25+24 with up=vDSP_conv(25,24) and dn=vDSP_conv(25,24), *2 AFTER up? (2.0 is exact exp shift!)
     * cfg 6: P=26+26 or P=28+28 (trailing zeros)
     * cfg 7: P=25+24 where even=24+1? No, check P=24+24 (dropping h[0]=1.7e-20? No, y[100]!=0!)
     * cfg 8: P=25+25 where up has he/ho (no 2x), dn has 2*he/2*ho! (same as 1)
     */
    float h1[32]={0}, heh[32]={0}, hoh[32]={0};
    for (int pos = 0; pos < N; pos += bs) {
        int n = (pos + bs <= N) ? bs : (N - pos);
        float pad1[544]={0}, ze[512], zo[512], pade[544]={0}, pado[544]={0}, ye[512], yo[512];
        int H = (cfg == 6) ? 27 : 24;
        memcpy(pad1, h1, (size_t)H*4); memcpy(pad1+H, x+pos, (size_t)n*4); memcpy(h1, pad1+n, (size_t)H*4);
        if (cfg == 0) {
            vDSP_conv(pad1, 1, he2+24, -1, ze, 1, n, 25);
            vDSP_conv(pad1+1, 1, ho2+23, -1, zo, 1, n, 24);
        } else if (cfg == 1) {
            vDSP_conv(pad1, 1, he2+24, -1, ze, 1, n, 25);
            vDSP_conv(pad1, 1, ho2+24, -1, zo, 1, n, 25);
        } else if (cfg == 2) {
            vDSP_conv(pad1, 1, he2+24, -1, ze, 1, n, 25);
            vDSP_conv(pad1, 1, ho2_l+24, -1, zo, 1, n, 25);
        } else if (cfg == 3) {
            float he2r[25], ho2r[24];
            for (int j=0;j<25;j++) he2r[j]=he2[24-j];
            for (int j=0;j<24;j++) ho2r[j]=ho2[23-j];
            vDSP_conv(pad1, 1, he2r, +1, ze, 1, n, 25);
            vDSP_conv(pad1+1, 1, ho2r, +1, zo, 1, n, 24);
        } else if (cfg == 4) {
            float he2r[25], ho2r[25];
            for (int j=0;j<25;j++) { he2r[j]=he2[24-j]; ho2r[j]=ho2[24-j]; }
            vDSP_conv(pad1, 1, he2r, +1, ze, 1, n, 25);
            vDSP_conv(pad1, 1, ho2r, +1, zo, 1, n, 25);
        } else if (cfg == 5) {
            /* P=25+24 with [0, ho] padded to 28? No, test P=26+26! */
            float he26[26]={0}, ho26[26]={0};
            for (int j=0;j<25;j++) he26[j]=he2[j];
            for (int j=0;j<24;j++) ho26[j]=ho2[j];
            vDSP_conv(pad1, 1, he26+24, -1, ze, 1, n, 25);
            vDSP_conv(pad1+1, 1, ho26+23, -1, zo, 1, n, 24);
        } else {
            float he28[28]={0}, ho28[28]={0};
            for (int j=0;j<25;j++) he28[j]=he2[j];
            for (int j=0;j<24;j++) ho28[j]=ho2[j];
            vDSP_conv(pad1, 1, he28+27, -1, ze, 1, n, 28);
            vDSP_conv(pad1+1, 1, ho28+27, -1, zo, 1, n, 28);
        }
        memcpy(pade, heh, (size_t)H*4); memcpy(pade+H, ze, (size_t)n*4); memcpy(heh, pade+n, (size_t)H*4);
        memcpy(pado, hoh, (size_t)H*4); memcpy(pado+H, zo, (size_t)n*4); memcpy(hoh, pado+n, (size_t)H*4);
        if (cfg == 0 || cfg == 5) {
            vDSP_conv(pade, 1, he+24, -1, ye, 1, n, 25);
            vDSP_conv(pado, 1, ho+23, -1, yo, 1, n, 24);
        } else if (cfg == 1) {
            vDSP_conv(pade, 1, he+24, -1, ye, 1, n, 25);
            vDSP_conv(pado, 1, ho_l+24, -1, yo, 1, n, 25);
        } else if (cfg == 2) {
            vDSP_conv(pade, 1, he+24, -1, ye, 1, n, 25);
            vDSP_conv(pado, 1, ho+24, -1, yo, 1, n, 25);
        } else if (cfg == 3) {
            float her[25], hor[24];
            for (int j=0;j<25;j++) her[j]=he[24-j];
            for (int j=0;j<24;j++) hor[j]=ho[23-j];
            vDSP_conv(pade, 1, her, +1, ye, 1, n, 25);
            vDSP_conv(pado, 1, hor, +1, yo, 1, n, 24);
        } else if (cfg == 4) {
            float her[25], hor[25];
            for (int j=0;j<25;j++) { her[j]=he[24-j]; hor[j]=ho_l[24-j]; }
            vDSP_conv(pade, 1, her, +1, ye, 1, n, 25);
            vDSP_conv(pado, 1, hor, +1, yo, 1, n, 25);
        } else {
            float he28[28]={0}, ho28[28]={0};
            for (int j=0;j<25;j++) he28[j]=he[j];
            for (int j=0;j<24;j++) ho28[j+1]=ho[j];
            vDSP_conv(pade, 1, he28+27, -1, ye, 1, n, 28);
            vDSP_conv(pado, 1, ho28+27, -1, yo, 1, n, 28);
        }
        vDSP_vadd(ye, 1, yo, 1, y+pos, 1, n);
    }
}

int main(void) {
    /* Load oracle 10kHz sine outputs at bs=1, bs=4, bs=512 from cache */
    FILE *f1 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_10k_bs1.f32", "rb");
    FILE *f4 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_10k_bs4.f32", "rb");
    FILE *f5 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_10k_bs512.f32", "rb");
    float o1[512], o4[512], o5[512];
    fread(o1, 4, 512, f1); fread(o4, 4, 512, f4); fread(o5, 4, 512, f5);
    fclose(f1); fclose(f4); fclose(f5);

    float x[512];
    for (int i=0;i<512;i++) x[i] = 0.25f * sinf(2.0f*(float)M_PI*10000.0f*i/48000.0f);

    const char *names[] = {"0: 25+24 F=-1", "1: 25+25[ho,0] F=-1", "2: 25+25[0,ho] F=-1", "3: 25+24 F=+1", "4: 25+25[ho,0] F=+1", "5: 25+24 dup", "6: 28+28"};
    for (int cfg = 0; cfg < 7; cfg++) {
        float y1[512], y4[512], y5[512];
        run_os_cfg(cfg, x, 512, 1, y1);
        run_os_cfg(cfg, x, 512, 4, y4);
        run_os_cfg(cfg, x, 512, 512, y5);
        /* Compute correlation of (y5 - y1) with (o5 - o1), and (y4 - y1) with (o4 - o1) on n=48..511! */
        double c15_xy=0, c15_xx=0, c15_yy=0, c14_xy=0, c14_xx=0, c14_yy=0;
        int ex1=0, ex5=0;
        for (int i=48;i<512;i++) {
            double dm5 = (double)y5[i] - (double)y1[i], do5 = (double)o5[i] - (double)o1[i];
            double dm4 = (double)y4[i] - (double)y1[i], do4 = (double)o4[i] - (double)o1[i];
            c15_xy += dm5*do5; c15_xx += dm5*dm5; c15_yy += do5*do5;
            c14_xy += dm4*do4; c14_xx += dm4*dm4; c14_yy += do4*do4;
            if (f2u(y1[i])==f2u(o1[i])) ex1++;
            if (f2u(y5[i])==f2u(o5[i])) ex5++;
        }
        double r15 = c15_xy / sqrt((c15_xx + 1e-30)*(c15_yy + 1e-30));
        double r14 = c14_xy / sqrt((c14_xx + 1e-30)*(c14_yy + 1e-30));
        printf("%-22s | corr(512-1)=%+.4f  corr(4-1)=%+.4f | ex1=%3d/464 ex5=%3d/464\n",
               names[cfg], r15, r14, ex1, ex5);
    }
    return 0;
}
