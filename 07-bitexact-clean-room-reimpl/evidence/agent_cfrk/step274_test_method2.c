#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387,  1.72e-20
};

static void run_method2(const float *x, int N, int bs, float *out, int dn_mode) {
    // dn_mode: 0 = vDSP_conv(IA=2, P=49), 1 = vDSP_dotpr(P=49), 2 = vDSP_conv(IA=1, Pe=25, Po=24)
    float hf[49], he[25], ho[24], he2[25], ho2[24];
    for (int k = 0; k < 49; k++) hf[k] = (float)OS1_HALF[abs(k - 24)];
    for (int j = 0; j < 25; j++) { he[j] = hf[2*j]; he2[j] = 2.0f * hf[2*j]; }
    for (int j = 0; j < 24; j++) { ho[j] = hf[2*j+1]; ho2[j] = 2.0f * hf[2*j+1]; }

    float xh[32] = {0}, z2h[64] = {0}, zeh[32] = {0}, zoh[32] = {0};
    for (int pos = 0; pos < N; pos += bs) {
        int n = (pos + bs <= N) ? bs : (N - pos);
        float px[600] = {0}, ze[512], zo[512];
        memcpy(px, xh, 24 * 4);
        memcpy(px + 24, x + pos, n * 4);
        memcpy(xh, px + n, 24 * 4);

        vDSP_conv(px, 1, he2 + 24, -1, ze, 1, n, 25);
        vDSP_conv(px + 1, 1, ho2 + 23, -1, zo, 1, n, 24);

        if (dn_mode == 0 || dn_mode == 1) {
            float pz[1200] = {0};
            memcpy(pz, z2h, 48 * 4);
            for (int i = 0; i < n; i++) {
                pz[48 + 2*i] = ze[i];
                pz[48 + 2*i + 1] = zo[i];
            }
            memcpy(z2h, pz + 2*n, 48 * 4);
            if (dn_mode == 0) {
                vDSP_conv(pz, 2, hf + 48, -1, out + pos, 1, n, 49);
            } else {
                for (int i = 0; i < n; i++)
                    vDSP_dotpr(pz + 2*i, 1, hf, 1, out + pos + i, 49);
            }
        } else {
            float pe[600] = {0}, po[600] = {0}, ye[512], yo[512];
            memcpy(pe, zeh, 24 * 4); memcpy(pe + 24, ze, n * 4); memcpy(zeh, pe + n, 24 * 4);
            memcpy(po, zoh, 24 * 4); memcpy(po + 24, zo, n * 4); memcpy(zoh, po + n, 24 * 4);
            vDSP_conv(pe, 1, he + 24, -1, ye, 1, n, 25);
            vDSP_conv(po, 1, ho + 23, -1, yo, 1, n, 24);
            for (int i = 0; i < n; i++) out[pos + i] = ye[i] + yo[i];
        }
    }
}

int main(void) {
    float x1[256] = {0}; x1[100] = 1.0f;
    float x2[256] = {0}; x2[100] = 1.0f; x2[101] = 0.5f;
    float x4[256] = {0}; x4[100] = 1.0f; x4[101] = 0.5f; x4[102] = -0.75f; x4[103] = 0.25f;
    float xb[512];
    for (int i = 0; i < 512; i++)
        xb[i] = (float)(0.2*sin(2*M_PI*1000.0*i/48000.0) + 0.15*sin(2*M_PI*7321.0*i/48000.0) + 0.1*cos(2*M_PI*15111.0*i/48000.0));

    const char *mnames[] = {"up=conv(25,24) dn=conv(IA=2,P=49)", "up=conv(25,24) dn=dotpr(P=49)", "up=conv(25,24) dn=conv(25,24)"};
    for (int m = 0; m < 3; m++) {
        printf("=== %s ===\n", mnames[m]);
        float y1[512], y4[512], y16[512], y256[512];
        // 1-imp
        run_method2(x1, 256, 1, y1, m); run_method2(x1, 256, 4, y4, m); run_method2(x1, 256, 16, y16, m); run_method2(x1, 256, 256, y256, m);
        int d1_4=0, d1_16=0, d1_256=0;
        for(int i=0;i<256;i++){ if(f2u(y4[i])!=f2u(y1[i])) d1_4++; if(f2u(y16[i])!=f2u(y1[i])) d1_16++; if(f2u(y256[i])!=f2u(y1[i])) d1_256++; }
        printf("  1-imp: bs4=%d bs16=%d bs256=%d\n", d1_4, d1_16, d1_256);
        // 2-imp
        run_method2(x2, 256, 1, y1, m); run_method2(x2, 256, 4, y4, m); run_method2(x2, 256, 16, y16, m); run_method2(x2, 256, 256, y256, m);
        d1_4=0; d1_16=0; d1_256=0;
        for(int i=0;i<256;i++){ if(f2u(y4[i])!=f2u(y1[i])) d1_4++; if(f2u(y16[i])!=f2u(y1[i])) d1_16++; if(f2u(y256[i])!=f2u(y1[i])) d1_256++; }
        printf("  2-imp: bs4=%d bs16=%d bs256=%d\n", d1_4, d1_16, d1_256);
        // 4-imp
        run_method2(x4, 256, 1, y1, m); run_method2(x4, 256, 4, y4, m); run_method2(x4, 256, 16, y16, m); run_method2(x4, 256, 256, y256, m);
        d1_4=0; d1_16=0; d1_256=0;
        for(int i=0;i<256;i++){ if(f2u(y4[i])!=f2u(y1[i])) d1_4++; if(f2u(y16[i])!=f2u(y1[i])) d1_16++; if(f2u(y256[i])!=f2u(y1[i])) d1_256++; }
        printf("  4-imp: bs4=%d bs16=%d bs256=%d\n", d1_4, d1_16, d1_256);
        // broadband
        float y7[512], y15[512], y512[512];
        run_method2(xb, 512, 1, y1, m); run_method2(xb, 512, 4, y4, m); run_method2(xb, 512, 7, y7, m); run_method2(xb, 512, 15, y15, m); run_method2(xb, 512, 16, y16, m); run_method2(xb, 512, 512, y512, m);
        int db4=0, db7=0, db15=0, db16=0, db512=0, db16_512=0;
        for(int i=0;i<512;i++){
            if(f2u(y4[i])!=f2u(y1[i])) db4++;
            if(f2u(y7[i])!=f2u(y1[i])) db7++;
            if(f2u(y15[i])!=f2u(y1[i])) db15++;
            if(f2u(y16[i])!=f2u(y1[i])) db16++;
            if(f2u(y512[i])!=f2u(y1[i])) db512++;
            if(f2u(y512[i])!=f2u(y16[i])) db16_512++;
        }
        printf("  broad: bs4=%d bs7=%d bs15=%d bs16=%d bs512=%d (vs16=%d)\n", db4, db7, db15, db16, db512, db16_512);
    }
    return 0;
}
