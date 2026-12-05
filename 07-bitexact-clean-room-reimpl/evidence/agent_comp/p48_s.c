
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

void test_p48_over_s(const char *label, const float *g_ref, int s, float mk_db) {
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
    int P = 48 / s; // 24 for s=2, 12 for s=4
    int Nd = 512 / s;

    // WAIT A SECOND!
    // Method A: Convolve g_dec (length Nd) with w_{48/s}?! No, check!
    // Method B: Split g_in (length 512) into s streams of length Nd, convolve with s sub-filters of length P = 48/s!
    //   For output phase q in 0..s-1:
    //   gf[m*s + q] = sum_{j=0}^{47} w48[j] * g_in[m*s + q - j]
    //   Let j = k*s + r (k=0..P-1, r=0..s-1):
    //   gf[m*s + q] = sum_{r=0}^{s-1} sum_{k=0}^{P-1} w48[k*s + r] * g_in[(m*s + q - r) - k*s]
    // Method C: WHAT IF IT'S `vDSP_conv(g_dec, 1, wP_rev, 1, gf_dec, 1, Nd, P)` WITH A DIFFERENT wP,
    //   THEN linear upsample gf_dec -> gf?
    //   WAIT: what if wP = (w48 convolved with something) -> NO! Check if Method B hits 0/512!
    // Method D: WHAT IF IT'S `vDSP_conv(g_dec, 1, h_box_P, 1, gf_dec, 1, Nd, P)` -> NO!
    // Method E: WHAT IF `g_dec` IS CONVOLVED WITH `P = 48 / s` TAPS OF `w48`... WAIT:
    //   For s=2: w24_halfsine[k] = sin(pi*(k+1)/25) normalized:
    //   Remember for B2 (s=4): vDSP_conv(P=12, IC=1, N=Nd) had N2=e, N4=d, N8=d, N12=d, N16=e!
    //   CHECK Method B (exact sum of s vDSP_conv calls with P=48/s, IC=1, N=Nd)!
    float hist[47 + 512];
    for (int i = 0; i < 47; i++) hist[i] = 1.0f;
    for (int i = 0; i < 512; i++) hist[47 + i] = mk;
    for (int sub = 0; sub < s; sub++) hist[47 + sub] = 1.0f + ((float)(sub + 1) / (float)s) * (mk - 1.0f);

    // Also test: Method B2 = vDSP_conv on g_dec (length Nd) with P = 48/s+1 taps (polyphase of w48*tri_s) with IC=1 into tmp, then scatter!
    // Wait: why did poly_vdsp.c use IC=s earlier?! Because we wrote gf + p with stride s!
    // WITH IC=1 into tmp[Nd], THEN scatter to gf[m*s + p] = tmp[m]:
    // THAT CALLS vDSP_conv WITH IC=1, N=Nd!!
    for (int method = 0; method < 4; method++) {
        float gf[512] = {0}, gs[512];
        if (method == 0) {
            // Method B: exact decomposition of w48 into s calls of P=48/s, IC=1
            float stream[64 + 512], wp_rev[48], tmp[512];
            for (int q = 0; q < s; q++) {
                float acc[512] = {0};
                for (int r = 0; r < s; r++) {
                    for (int k = 0; k < P; k++) wp_rev[P - 1 - k] = w48[k * s + r];
                    // stream[idx] = hist[47 + (idx - (P-1))*s + q - r]
                    for (int idx = 0; idx < P - 1 + Nd; idx++) {
                        int hi = 47 + (idx - (P - 1)) * s + q - r;
                        stream[idx] = (hi >= 0) ? hist[hi] : 1.0f;
                    }
                    vDSP_conv(stream, 1, wp_rev, 1, tmp, 1, Nd, P);
                    vDSP_vadd(acc, 1, tmp, 1, acc, 1, Nd);
                }
                for (int m = 0; m < Nd; m++) gf[m * s + q] = acc[m];
            }
        } else if (method == 1) {
            // Method C: polyphase of (w48 * tri_s) with IC=1 into tmp[Nd], then scatter!
            int Lp = 48 + 2 * s - 2;
            int K = (Lp + s - 1) / s;
            double hpd[80] = {0};
            double w48d[48], swd = 0.0;
            for (int i = 0; i < 48; i++) { w48d[i] = sin(M_PI * (double)(i + 1) / 49.0); swd += w48d[i]; }
            for (int i = 0; i < 48; i++) w48d[i] /= swd;
            for (int i = 0; i < 48; i++)
                for (int t = 0; t < 2 * s - 1; t++) {
                    double tri = (t < s) ? (double)(t + 1) / s : (double)(2 * s - 1 - t) / s;
                    hpd[i + t] += w48d[i] * tri;
                }
            float g_dec[64 + 512], tmp[512];
            for (int i = 0; i < K - 1; i++) g_dec[i] = 1.0f;
            for (int i = 0; i < Nd; i++) g_dec[K - 1 + i] = mk;
            for (int p = 0; p < s; p++) {
                float hp_rev[32] = {0};
                for (int k = 0; k < K; k++) { int idx = k * s + p; hp_rev[K - 1 - k] = (idx < Lp) ? (float)hpd[idx] : 0.0f; }
                vDSP_conv(g_dec, 1, hp_rev, 1, tmp, 1, Nd, K);
                for (int m = 0; m < Nd; m++) gf[m * s + p] = tmp[m];
            }
        } else if (method == 2) {
            // WAIT A SECOND!
            // WHAT IF `g_dec` (Nd samples) IS CONVOLVED WITH `P = 48 / s` TAPS OF HALF-SINE *TWICE*?!
            // NO! What is the convolution of TWO boxcars / half-sines?
            // WAIT: WHAT IF `g_dec` IS ZERO-STUFFED -> NO!
            // WHAT IF `g_dec` IS CONVOLVED WITH `P = 48 / s` TAPS OF `sin(pi*(i+1)/(P+1))`, AND THEN...
            // No, check what `vDSP_conv(g_dec, 1, wP_rev, 1, gf_dec, 1, Nd, P)` + linear upsample gives!
            float wP[48], wP_rev[48], g_dec[64 + 512], gf_dec[512];
            for (int i = 0; i < P; i++) wP[i] = (float)sin(M_PI * (double)(i + 1) / (double)(P + 1));
            float swp = 0; vDSP_sve(wP, 1, &swp, P); vDSP_vsdiv(wP, 1, &swp, wP, 1, P);
            for (int i = 0; i < P; i++) wP_rev[P - 1 - i] = wP[i];
            for (int i = 0; i < P - 1; i++) g_dec[i] = 1.0f;
            for (int i = 0; i < Nd; i++) g_dec[P - 1 + i] = mk;
            vDSP_conv(g_dec, 1, wP_rev, 1, gf_dec, 1, Nd, P);
            float prev = 1.0f;
            for (int m = 0; m < Nd; m++) {
                float cur = gf_dec[m];
                for (int sub = 0; sub < s; sub++)
                    gf[m * s + sub] = prev + ((float)(sub + 1) / (float)s) * (cur - prev);
                prev = cur;
            }
        } else {
            // WAIT A SECOND!!
            // CHECK `vDSP_conv` WITH `P = 48 / s` TAPS OF `sin(pi*(i+1)/(P+1))` WHERE `P = 12` (s=4) OR `P = 24` (s=2)
            // WITH `prev` STARTING AT `1.0f`, NO — WHAT IF `wP` IS `sin(pi*(i+0.5)/P)`?
            float wP[48], wP_rev[48], g_dec[64 + 512], gf_dec[512];
            for (int i = 0; i < P; i++) wP[i] = (float)sin(M_PI * ((double)i + 0.5) / (double)P);
            float swp = 0; vDSP_sve(wP, 1, &swp, P); vDSP_vsdiv(wP, 1, &swp, wP, 1, P);
            for (int i = 0; i < P; i++) wP_rev[P - 1 - i] = wP[i];
            for (int i = 0; i < P - 1; i++) g_dec[i] = 1.0f;
            for (int i = 0; i < Nd; i++) g_dec[P - 1 + i] = mk;
            vDSP_conv(g_dec, 1, wP_rev, 1, gf_dec, 1, Nd, P);
            float prev = 1.0f;
            for (int m = 0; m < Nd; m++) {
                float cur = gf_dec[m];
                for (int sub = 0; sub < s; sub++)
                    gf[m * s + sub] = prev + ((float)(sub + 1) / (float)s) * (cur - prev);
                prev = cur;
            }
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
        printf("  %-7s method=%d: diffs=%3d/512 max_ulp=%d\n", label, method, diffs, mx);
    }
}
