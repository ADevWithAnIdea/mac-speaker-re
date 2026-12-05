
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int test_w48_mode(const float *g_ref, int s, float mk_db, int wmode, int mkm, int cmode) {
    float w48[48], w48_rev[48];
    const float PIf = 3.14159265358979323846f;
    if (wmode == 0) {
        for (int i = 0; i < 48; i++) w48[i] = (float)sin(M_PI * (double)(i + 1) / 49.0);
        float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    } else if (wmode == 1) {
        for (int i = 0; i < 48; i++) w48[i] = sinf(PIf * (float)(i + 1) / 49.0f);
        float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    } else if (wmode == 2) {
        double wd[48], sw = 0.0;
        for (int i = 0; i < 48; i++) { wd[i] = sin(M_PI * (double)(i + 1) / 49.0); sw += wd[i]; }
        for (int i = 0; i < 48; i++) w48[i] = (float)(wd[i] / sw);
    } else if (wmode == 3) {
        for (int i = 0; i < 48; i++) w48[i] = sinf(PIf * (float)(i + 1) / 49.0f);
        float sw = 0.0f; for (int i = 0; i < 48; i++) sw += w48[i];
        float inv = 1.0f / sw;
        for (int i = 0; i < 48; i++) w48[i] *= inv;
    } else if (wmode == 4) {
        // sin(pi * (i+0.5)/48)
        for (int i = 0; i < 48; i++) w48[i] = (float)sin(M_PI * ((double)i + 0.5) / 48.0);
        float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    } else {
        // Hanning / raised cosine? No, try sinf with vDSP_vsmul(1/sw)
        for (int i = 0; i < 48; i++) w48[i] = (float)sin(M_PI * (double)(i + 1) / 49.0);
        float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); float inv = 1.0f / sw;
        vDSP_vsmul(w48, 1, &inv, w48, 1, 48);
    }
    for (int i = 0; i < 48; i++) w48_rev[47 - i] = w48[i];

    float mk;
    if (mkm == 0) mk = (float)pow(10.0, (double)mk_db / 20.0);
    else if (mkm == 1) mk = powf(10.0f, mk_db / 20.0f);
    else mk = powf(10.0f, mk_db * 0.05f);

    float hist[47 + 512], gf[512], gs[512];
    for (int i = 0; i < 47; i++) hist[i] = 1.0f;
    for (int i = 0; i < 512; i++) hist[47 + i] = mk;
    for (int sub = 0; sub < s; sub++) {
        float frac = (float)(sub + 1) / (float)s;
        hist[47 + sub] = 1.0f + frac * (mk - 1.0f);
    }
    if (cmode == 0) {
        vDSP_conv(hist, 1, w48_rev, 1, gf, 1, 512, 48);
    } else {
        for (int i = 0; i < 512; i++) {
            float acc = 0.0f;
            for (int j = 0; j < 48; j++) acc = fmaf(hist[47 + i - j], w48[j], acc);
            gf[i] = acc;
        }
    }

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
    for (int i = 0; i < 512; i += 8) {
        const float *xb = gf + i;
        float *yb = gs + i;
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
    int diffs = 0;
    for (int i = 0; i < 512; i++) if (f2u(gs[i]) != f2u(g_ref[i])) diffs++;
    return diffs;
}
