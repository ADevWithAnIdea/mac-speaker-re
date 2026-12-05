
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

void sweep_atk(const float *g_ref, float gt_base, int N) {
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

    uint32_t base_u = f2u(gt_base);
    int best_diffs = 999999, best_du = 0, best_qm = 0;
    for (int du = -5; du <= 40; du++) {
        float gt = u2f(base_u + du);
        for (int i = 0; i < 2048; i++) g_in[i] = 1.0f;
        for (int i = 2048; i < N; i++) g_in[i] = gt;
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
        for (int qm = 0; qm < 8; qm++) {
            int diffs = 0, mx = 0;
            for (int i = 2048; i < N; i++) {
                float f = gf[i], s = gs[i], g;
                if (f < s) {
                    float r = f / s, r2 = r * r;
                    if (qm == 0) g = fmaf(r2, s - f, f);
                    else if (qm == 1) g = f + r2 * (s - f);
                    else if (qm == 2) g = (1.0f - r2) * f + r2 * s;
                    else if (qm == 3) g = fmaf(r2, s, (1.0f - r2) * f);
                    else if (qm == 4) g = fmaf(1.0f - r2, f, r2 * s);
                    else if (qm == 5) g = s - (1.0f - r2) * (s - f);
                    else if (qm == 6) g = fmaf(-(1.0f - r2), s - f, s);
                    else g = fmaf(r2, s, fmaf(-r2, f, f));
                } else g = s;
                int d = (int)(f2u(g) - f2u(g_ref[i]));
                if (d != 0) { diffs++; int ad = d < 0 ? -d : d; if (ad > mx) mx = ad; }
            }
            if (diffs < best_diffs || diffs < 100) {
                if (diffs < best_diffs) { best_diffs = diffs; best_du = du; best_qm = qm; }
                if (diffs < 100) printf("du=%+3d (gt=0x%08x) qm=%d: diffs=%4d/%d max_ulp=%d\n", du, base_u+du, qm, diffs, N-2048, mx);
            }
        }
    }
    printf("BEST: du=%+d (gt=0x%08x) qm=%d diffs=%d/%d\n", best_du, base_u+best_du, best_qm, best_diffs, N-2048);
    free(g_in); free(gf); free(gs);
}
