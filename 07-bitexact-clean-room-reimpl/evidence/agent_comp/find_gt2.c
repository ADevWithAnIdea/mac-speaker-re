
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

uint32_t find_gt_exact(const float *y_ref, float mpk, float gt_lo, float gt_approx, int N, int *out_diffs) {
    float w48[48], w48_rev[48];
    for (int i = 0; i < 48; i++) w48[i] = (float)sin(M_PI * (double)(i + 1) / 49.0);
    float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    for (int i = 0; i < 48; i++) w48_rev[47 - i] = w48[i];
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

    float *g_in = (float*)malloc(N * sizeof(float));
    float *gf = (float*)malloc(N * sizeof(float));
    float *gs = (float*)malloc(N * sizeof(float));
    uint32_t hi_u = f2u(gt_approx);
    int best_d = 999999, best_du = 0;
    for (int du = -20; du <= 20; du++) {
        float gt_hi = u2f(hi_u + du);
        for (int i = 0; i < 2048; i++) g_in[i] = gt_lo;
        for (int i = 2048; i < N; i++) g_in[i] = gt_hi;
        float hist[47 + 512];
        for (int i = 0; i < 47; i++) hist[i] = 1.0f;
        float z1 = 0.0f;
        for (int pos = 0; pos < N; pos += 512) {
            memcpy(hist + 47, g_in + pos, 512 * sizeof(float));
            vDSP_conv(hist, 1, w48_rev, 1, gf + pos, 1, 512, 48);
            memcpy(hist, hist + 512, 47 * sizeof(float));
            for (int i = 0; i < 512; i += 8) {
                const float *xb = gf + pos + i;
                float *yb = gs + pos + i;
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
        int diffs = 0;
        for (int i = 2048; i < N; i++) {
            float f = gf[i], s = gs[i], y;
            if (f < s) { float r = f / s; float w = 1.0f - r * r; y = w * (mpk * f) + (1.0f - w) * (mpk * s); }
            else y = mpk * s;
            if (f2u(y) != f2u(y_ref[i])) diffs++;
        }
        if (diffs < best_d) { best_d = diffs; best_du = du; }
    }
    *out_diffs = best_d;
    free(g_in); free(gf); free(gs);
    return hi_u + best_du;
}

float eval_our_gt(float mpk) {
    float thr = -34.837528228759766f, rat = 4.5f, gr = -20.546785354614258f, mk = 2.200002670288086f;
    double slope_d = 1.0 - 1.0 / (double)rat;
    float kf[11];
    for (int j = 0; j < 11; j++) {
        double xdb_d = -100.0 + 12.0 * j;
        double gdb_d = (xdb_d > (double)thr) ? fmax(-slope_d * (xdb_d - (double)thr), (double)gr) : 0.0;
        kf[j] = (float)pow(10.0, (gdb_d + (double)mk) / 20.0);
    }
    float one = 1.0f, db;
    vDSP_vdbcon(&mpk, 1, &one, &db, 1, 1, 1);
    if (db < -100.0f) db = -100.0f; if (db > 20.0f) db = 20.0f;
    float t = (db + 100.0f) * (1.0f / 12.0f);
    int k = (int)floorf(t); if (k < 0) k = 0; if (k >= 10) k = 9;
    float u = t - (float)k;
    int i0 = k > 0 ? k - 1 : 0, i1 = k, i2 = k + 1, i3 = k + 2 <= 10 ? k + 2 : 10;
    float c0=kf[i0], c1=kf[i1], c2=kf[i2], c3=kf[i3];
    float a3 = ((c3 - c0) + 3.0f*(c1 - c2)) / 6.0f;
    float a2 = 0.5f * (c0 - 2.0f*c1 + c2);
    float a1 = 0.5f * (c2 - c0);
    float a0 = (c0 + 4.0f*c1 + c2) / 6.0f;
    return fmaf(fmaf(fmaf(a3, u, a2), u, a1), u, a0);
}
