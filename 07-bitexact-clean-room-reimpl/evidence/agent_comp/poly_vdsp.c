
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

void test_poly_vdsp(const char *label, const float *g_ref, int s, float mk_db) {
    // 1) Compute w48
    float w48[48];
    for (int i = 0; i < 48; i++) w48[i] = (float)sin(M_PI * (double)(i + 1) / 49.0);
    float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);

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

    float mk = powf(10.0f, mk_db / 20.0f);

    // Wait: what if `vDSP_conv` is called on DECIMATED g_dec (length N/s) with a DECIMATED w(48/s) FIR?
    // NO, we saw gf[0] = (1/s) * w48[0]!
    // Wait: HOW does a polyphase filter give gf[0] = (1/s) * w48[0]?
    // Let h_poly = conv(w48, tri_s), length = 48 + 2s - 2.
    // Phase p has taps h_p[k] = h_poly[k*s + p] for k = 0..K-1 where K = 48/s + 2!
    int Lp = 48 + 2 * s - 2;
    int K = (Lp + s - 1) / s; // for s=2: Lp=50 -> K=25; for s=4: Lp=54 -> K=14!
    for (int norm_mode = 0; norm_mode < 3; norm_mode++) {
        float h_poly[80] = {0};
        for (int i = 0; i < 48; i++) {
            for (int t = 0; t < 2 * s - 1; t++) {
                float tri = (t < s) ? (float)(t + 1) / (float)s : (float)(2 * s - 1 - t) / (float)s;
                h_poly[i + t] += w48[i] * tri;
            }
        }
        float g_dec[64 + 512];
        for (int i = 0; i < K - 1; i++) g_dec[i] = 1.0f;
        for (int i = 0; i < 512 / s; i++) g_dec[K - 1 + i] = mk;
        float gf[512], gs[512];
        for (int p = 0; p < s; p++) {
            float hp[32] = {0}, hp_rev[32] = {0};
            for (int k = 0; k < K; k++) {
                int idx = k * s + p;
                hp[k] = (idx < Lp) ? h_poly[idx] : 0.0f;
            }
            if (norm_mode == 1) {
                float sp = 0.0f; vDSP_sve(hp, 1, &sp, K); vDSP_vsdiv(hp, 1, &sp, hp, 1, K);
            } else if (norm_mode == 2) {
                // Convolve in double first
                double hpd[80] = {0};
                double w48d[48], swd = 0.0;
                for (int i = 0; i < 48; i++) { w48d[i] = sin(M_PI * (double)(i + 1) / 49.0); swd += w48d[i]; }
                for (int i = 0; i < 48; i++) w48d[i] /= swd;
                for (int i = 0; i < 48; i++)
                    for (int t = 0; t < 2 * s - 1; t++) {
                        double tri = (t < s) ? (double)(t + 1) / s : (double)(2 * s - 1 - t) / s;
                        hpd[i + t] += w48d[i] * tri;
                    }
                for (int k = 0; k < K; k++) { int idx = k * s + p; hp[k] = (idx < Lp) ? (float)hpd[idx] : 0.0f; }
            }
            for (int k = 0; k < K; k++) hp_rev[K - 1 - k] = hp[k];
            vDSP_conv(g_dec, 1, hp_rev, 1, gf + p, s, 512 / s, K);
        }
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
        int diffs = 0, mx = 0;
        for (int i = 0; i < 512; i++) {
            int d = (int)(f2u(gs[i]) - f2u(g_ref[i]));
            if (d != 0) { diffs++; int ad = d < 0 ? -d : d; if (ad > mx) mx = ad; }
        }
        printf("  %-7s poly_vdsp norm=%d: diffs=%3d/512 max_ulp=%d\n", label, norm_mode, diffs, mx);
    }
}
