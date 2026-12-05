
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

void sweep_rel(const char *label, const float *g_ref, int s, float mk_db, int N) {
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

    float mk = powf(10.0f, mk_db / 20.0f);
    float tau0 = (50.0f * 0.001f * 48000.0f) / (float)s;
    float ra0 = expf(-1.0f / tau0);
    uint32_t ra0_u = f2u(ra0);

    // Also print candidate rel_a values:
    float ra_s1 = expf(-1.0f / (50.0f * 0.001f * 48000.0f));
    float ra_pows = powf(ra_s1, (float)s);
    float ra_d = (float)exp(-(double)s / (50.0 * 0.001 * 48000.0));
    float ra_mul = (s == 2) ? (ra_s1 * ra_s1) : ((ra_s1 * ra_s1) * (ra_s1 * ra_s1));
    printf("\n=== %s (s=%d) ra0=0x%08x ra_d=0x%08x ra_pows=0x%08x ra_mul=0x%08x ===\n",
           label, s, ra0_u, f2u(ra_d), f2u(ra_pows), f2u(ra_mul));

    float *g_in = (float*)malloc((47 + N) * sizeof(float));
    float *gf = (float*)malloc(N * sizeof(float));
    float *gs = (float*)malloc(N * sizeof(float));

    for (int dra = -5; dra <= 5; dra++) {
        float ra = u2f(ra0_u + dra);
        float rb = 1.0f - ra;
        for (int rmode = 0; rmode < 4; rmode++) {
            for (int i = 0; i < 47; i++) g_in[i] = 1.0f;
            float g_rel = 1.0f, g_prev = 1.0f;
            for (int i = 0; i < N; i++) {
                int sub = i % s;
                if (sub == 0) {
                    g_prev = g_rel;
                    if (rmode == 0) g_rel = fmaf(ra, g_rel, rb * mk);
                    else if (rmode == 1) g_rel = ra * g_rel + rb * mk;
                    else if (rmode == 2) g_rel = fmaf(ra, g_rel - mk, mk);
                    else g_rel = mk + ra * (g_rel - mk);
                }
                float frac = (float)(sub + 1) / (float)s;
                g_in[47 + i] = g_prev + frac * (g_rel - g_prev);
            }
            for (int pos = 0; pos < N; pos += 512) {
                vDSP_conv(g_in + pos, 1, w48_rev, 1, gf + pos, 1, 512, 48);
            }
            float z1 = 0.0f;
            for (int i = 0; i < N; i += 8) {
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
            for (int i = 0; i < N; i++) {
                int d = (int)(f2u(gs[i]) - f2u(g_ref[i]));
                if (d != 0) { diffs++; int ad = d < 0 ? -d : d; if (ad > mx) mx = ad; }
            }
            if (diffs < 1000) {
                printf("  dra=%+2d (0x%08x) rmode=%d: diffs=%4d/%d max_ulp=%d\n", dra, ra0_u+dra, rmode, diffs, N, mx);
            }
        }
    }
    free(g_in); free(gf); free(gs);
}
