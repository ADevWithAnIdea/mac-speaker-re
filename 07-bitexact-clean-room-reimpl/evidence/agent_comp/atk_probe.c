
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
void get_gf_gs(const float *g_in_full, float *gf_out, float *gs_out, int N) {
    float w48[48], w48_rev[48];
    for (int i = 0; i < 48; i++) w48[i] = (float)sin(M_PI * (double)(i + 1) / 49.0);
    float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    for (int i = 0; i < 48; i++) w48_rev[47 - i] = w48[i];
    float hist[47 + 512];
    for (int i = 0; i < 47; i++) hist[i] = 1.0f;
    double k50 = tan(M_PI * 50.0 / 48000.0);
    float b0 = (float)(k50 / (1.0 + k50));
    float a1 = (float)((k50 - 1.0) / (1.0 + k50));
    double hd[8], C1d[8]; double z1d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b0 * xi - (double)a1 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0; for (int i = 1; i < 8; i++) C1d[i] = -(double)a1 * C1d[i-1];
    float H[8], C1[8];
    for (int i = 0; i < 8; i++) { H[i] = (float)hd[i]; C1[i] = (float)C1d[i]; }
    float z1 = 0.0f;
    for (int pos = 0; pos < N; pos += 512) {
        memcpy(hist + 47, g_in_full + pos, 512 * sizeof(float));
        vDSP_conv(hist, 1, w48_rev, 1, gf_out + pos, 1, 512, 48);
        memcpy(hist, hist + 512, 47 * sizeof(float));
        // vec3t 8-wide
        for (int i = 0; i < 512; i += 8) {
            const float *xb = gf_out + pos + i;
            float *yb = gs_out + pos + i;
            for (int k = 0; k < 4; k++) {
                float acc = H[k] * xb[0];
                for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], xb[j], acc);
                yb[k] = fmaf(C1[k], z1, acc);
            }
            for (int k = 4; k < 8; k++) {
                float A = H[k] * xb[0];
                A = fmaf(H[k-1], xb[1], A); A = fmaf(H[k-2], xb[2], A); A = fmaf(H[k-3], xb[3], A);
                A = fmaf(C1[k], z1, A);
                float B = H[k-4] * xb[4];
                if (k >= 5) B = fmaf(H[k-5], xb[5], B);
                if (k >= 6) B = fmaf(H[k-6], xb[6], B);
                if (k >= 7) B = fmaf(H[k-7], xb[7], B);
                yb[k] = A + B;
            }
            z1 = fmaf(-a1, yb[7], b0 * xb[7]);
        }
    }
}
