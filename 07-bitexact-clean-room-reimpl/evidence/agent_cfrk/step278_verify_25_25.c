#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387,  1.72e-20
};

static void run_25_25(const float *x, int N, int bs, float *out) {
    float hf[50] = {0}, he2[25] = {0}, ho2[25] = {0};
    for (int k = 0; k < 49; k++) hf[k] = (float)OS1_HALF[abs(k - 24)];
    for (int j = 0; j < 25; j++) { he2[j] = 2.0f * hf[2*j]; ho2[j] = 2.0f * hf[2*j+1]; } // ho2[24] = 0.0f!

    float xh[32] = {0}, z2h[64] = {0};
    for (int pos = 0; pos < N; pos += bs) {
        int n = (pos + bs <= N) ? bs : (N - pos);
        float px[600] = {0}, ze[512], zo[512];
        memcpy(px, xh, 24 * 4);
        memcpy(px + 24, x + pos, n * 4);
        memcpy(xh, px + n, 24 * 4);

        vDSP_conv(px, 1, he2 + 24, -1, ze, 1, n, 25);
        vDSP_conv(px, 1, ho2 + 24, -1, zo, 1, n, 25);

        float pz[1200] = {0};
        memcpy(pz, z2h, 48 * 4);
        for (int i = 0; i < n; i++) {
            pz[48 + 2*i] = ze[i];
            pz[48 + 2*i + 1] = zo[i];
        }
        memcpy(z2h, pz + 2*n, 48 * 4);
        for (int i = 0; i < n; i++)
            vDSP_dotpr(pz + 2*i, 1, hf, 1, out + pos + i, 49);
    }
}

int main(void) {
    int nimps[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 25, 32, 64};
    for (int ni = 0; ni < 17; ni++) {
        int n_imp = nimps[ni];
        float x[256] = {0};
        for (int k = 0; k < n_imp; k++)
            x[100 + k] = (float)(0.2 * sin(1.7 * (k + 1)) + 0.1 * cos(2.9 * (k + 1)));
        float y1[256], y4[256], y8[256], y16[256];
        run_25_25(x, 256, 1, y1);
        run_25_25(x, 256, 4, y4);
        run_25_25(x, 256, 8, y8);
        run_25_25(x, 256, 16, y16);
        int d4 = 0, d8 = 0, d16 = 0, f4 = -1, f16 = -1;
        for (int i = 0; i < 256; i++) {
            if (f2u(y4[i]) != f2u(y1[i])) { if (f4 < 0) f4 = i; d4++; }
            if (f2u(y8[i]) != f2u(y4[i])) d8++;
            if (f2u(y16[i]) != f2u(y1[i])) { if (f16 < 0) f16 = i; d16++; }
        }
        printf("n_imp=%2d: bs4_vs_1=%3d (first=%3d) | bs8_vs_4=%2d | bs16_vs_1=%3d (first=%3d)\n",
               n_imp, d4, f4, d8, d16, f16);
    }
    // broadband
    float xb[512];
    for (int i = 0; i < 512; i++)
        xb[i] = (float)(0.2*sin(2*M_PI*1000.0*i/48000.0) + 0.15*sin(2*M_PI*7321.0*i/48000.0) + 0.1*cos(2*M_PI*15111.0*i/48000.0));
    float y1[512], y2[512], y3[512], y4[512], y7[512], y8[512], y15[512], y16[512], y512[512];
    run_25_25(xb, 512, 1, y1); run_25_25(xb, 512, 2, y2); run_25_25(xb, 512, 3, y3);
    run_25_25(xb, 512, 4, y4); run_25_25(xb, 512, 7, y7); run_25_25(xb, 512, 8, y8);
    run_25_25(xb, 512, 15, y15); run_25_25(xb, 512, 16, y16); run_25_25(xb, 512, 512, y512);
    int c[8] = {0};
    for (int i = 0; i < 512; i++) {
        if (f2u(y2[i]) != f2u(y1[i])) c[0]++;
        if (f2u(y3[i]) != f2u(y1[i])) c[1]++;
        if (f2u(y4[i]) != f2u(y1[i])) c[2]++;
        if (f2u(y7[i]) != f2u(y1[i])) c[3]++;
        if (f2u(y8[i]) != f2u(y4[i])) c[4]++;
        if (f2u(y15[i]) != f2u(y1[i])) c[5]++;
        if (f2u(y16[i]) != f2u(y1[i])) c[6]++;
        if (f2u(y512[i]) != f2u(y16[i])) c[7]++;
    }
    printf("broad: d2=%d d3=%d d4=%d d7=%d d8_4=%d d15=%d d16=%d d512_16=%d\n",
           c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    return 0;
}
