
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

void inspect_atk(const float *g_ref, uint32_t gt_u, int N) {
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
    float gt = u2f(gt_u);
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

    // Test MANY blend expressions (including vDSP_vdiv / vDSP_vsq / vDSP_vmsa / reciprocal / f*(1-r2)+s*r2 / etc!)
    const char *names[] = {
        "fmaf(r2, s-f, f)",
        "f + r2*(s-f)",
        "(1-r2)*f + r2*s",
        "fmaf(r2, s, (1-r2)*f)",
        "fmaf(1-r2, f, r2*s)",
        "s - (1-r2)*(s-f)",
        "fmaf(-(1-r2), s-f, s)",
        "fmaf(r2, s, fmaf(-r2, f, f))",
        "f*1 + r2*(s-f) via f*(f/s)*(f/s)?? no: (f*f)/(s*s) fmaf",
        "(f*f)/(s*s) non-fma: f + ((f*f)/(s*s))*(s-f)",
        "r=f/s; (1-r*r)*f + (r*r)*s (same as 2)",
        "r=f/s; r2=r*r; (f*f)*(s-f)/(s*s) + f",
        "r=f/s; r2=r*r; g = f + (s-f)*r*r",
        "r=f/s; g = f + (s-f)*r*r (fmaf)",
        "r=f*(1.0f/s); r2=r*r; fmaf(r2, s-f, f)",
        "r=f*(1.0f/s); r2=r*r; (1-r2)*f + r2*s",
        "g = (f*f*s + (s*s - f*f)*f) / (s*s)",
        "vDSP: r=f/s, r2=r*r, d=s-f, f+r2*d (vec)",
    };
    for (int m = 0; m < 17; m++) {
        int diffs = 0, mx = 0, d_early = 0, d_late = 0;
        for (int i = 2048; i < N; i++) {
            float f = gf[i], s = gs[i], g = s;
            if (f < s) {
                float r = f / s, r2 = r * r;
                if (m == 0) g = fmaf(r2, s - f, f);
                else if (m == 1) g = f + r2 * (s - f);
                else if (m == 2) g = (1.0f - r2) * f + r2 * s;
                else if (m == 3) g = fmaf(r2, s, (1.0f - r2) * f);
                else if (m == 4) g = fmaf(1.0f - r2, f, r2 * s);
                else if (m == 5) g = s - (1.0f - r2) * (s - f);
                else if (m == 6) g = fmaf(-(1.0f - r2), s - f, s);
                else if (m == 7) g = fmaf(r2, s, fmaf(-r2, f, f));
                else if (m == 8) { float q = (f*f)/(s*s); g = fmaf(q, s - f, f); }
                else if (m == 9) { float q = (f*f)/(s*s); g = f + q * (s - f); }
                else if (m == 10) { float q = (f*f)/(s*s); g = (1.0f - q)*f + q*s; }
                else if (m == 11) g = f + ((f*f) * (s - f)) / (s * s);
                else if (m == 12) g = f + ((s - f) * r) * r;
                else if (m == 13) g = fmaf((s - f) * r, r, f);
                else if (m == 14) { float ri = f * (1.0f / s); g = fmaf(ri*ri, s - f, f); }
                else if (m == 15) { float ri = f * (1.0f / s); float ri2 = ri*ri; g = (1.0f - ri2)*f + ri2*s; }
                else if (m == 16) g = (f*f*s + (s*s - f*f)*f) / (s*s);
            }
            int d = (int)(f2u(g) - f2u(g_ref[i]));
            if (d != 0) {
                diffs++;
                int ad = d < 0 ? -d : d; if (ad > mx) mx = ad;
                if (i < 2200) d_early++; else d_late++;
            }
        }
        printf("m=%2d %-45s: diffs=%4d (early=%3d late=%4d) max_ulp=%d\n", m, names[m], diffs, d_early, d_late, mx);
    }
    // Print first 20 diffs for best mode (m=2)
    printf("\nFirst 20 diffs for m=2 ((1-r2)*f + r2*s):\n");
    int shown = 0;
    for (int i = 2048; i < N && shown < 20; i++) {
        float f = gf[i], s = gs[i];
        float r = f / s, r2 = r * r;
        float g = (f < s) ? ((1.0f - r2) * f + r2 * s) : s;
        int d = (int)(f2u(g) - f2u(g_ref[i]));
        if (d != 0) {
            printf("  i=%4d f=%.8f s=%.8f g_got=%.8f g_ref=%.8f dUlp=%+d\n", i, f, s, g, g_ref[i], d);
            shown++;
        }
    }
    free(g_in); free(gf); free(gs);
}
