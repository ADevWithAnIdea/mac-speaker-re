
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

void test_upsample_variants(const char *label, const float *g_ref, int s, float mk_db) {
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

    // Wait: what if `vDSP_vlint` is used to upsample g_dec -> g_in, OR what if
    // w48 is applied BEFORE linear upsampling (i.e. a 48/s tap FIR at decimated rate?! NO, we checked w24 earlier:
    // wait: WHAT ABOUT 48/s = 24 tap FIR at decimated rate WITH DIFFERENT WINDOW?!
    // Wait: for s=2, earlier gf[0] was 1.0030625 = 1 + 0.5*(mk-1)*w48[0]!
    // Wait: WHAT IS w48[0] vs w24[0]? Let's check exact gf[0..5] of Oracle vs our gf[0..5]!)
    // Actually: test:
    // m=0: linear upsample + vDSP_conv(w48_rev)
    // m=1: vDSP_vlint upsample + vDSP_conv(w48_rev)
    // m=2: linear upsample with g_in[0] shifted by du=-5..+5?
    // m=3: polyphase FIR (convolve w48 with linear interp kernel [1/s..1..1/s], then apply per phase via vDSP_conv!)
    // m=4: ZOH upsample by s -> 2-tap / s-tap boxcar -> w48? (Same as linear upsample!)
    // m=5: 1-sample boxcar (s-tap moving average) AFTER vDSP_conv(w48) on ZOH!
    //      WAIT A SECOND!! STOP!!
    //      ZOH(g_dec) -> vDSP_conv(w48) -> s-tap boxcar == linear_upsample(g_dec) -> vDSP_conv(w48)!!
    //      AND WHAT ABOUT: ZOH(g_dec) -> vDSP_conv(w48_convolved_with_box_s)?!
    //      CHECK THAT! Convolving w48 (48 taps) with [0.5, 0.5] gives 49 taps!
    //      Convolving w48 (48 taps) with [0.25, 0.25, 0.25, 0.25] gives 51 taps!
    for (int mode = 0; mode < 6; mode++) {
        float gf[512], gs[512];
        if (mode == 0) {
            float hist[47 + 512];
            for (int i = 0; i < 47; i++) hist[i] = 1.0f;
            for (int i = 0; i < 512; i++) hist[47 + i] = mk;
            for (int sub = 0; sub < s; sub++) hist[47 + sub] = 1.0f + ((float)(sub + 1) / (float)s) * (mk - 1.0f);
            vDSP_conv(hist, 1, w48_rev, 1, gf, 1, 512, 48);
        } else if (mode == 1) {
            // ZOH(g_dec) -> vDSP_conv(w48) -> s-tap boxcar!
            // Note: for s=2, g_zoh = [1.0]*48 + [mk]*512; conv with w48 -> gf_zoh[0..512]; then 0.5*(gf_zoh[i]+gf_zoh[i-1])!
            float hist[47 + s + 512], gz[s + 512];
            for (int i = 0; i < 47 + s - 1; i++) hist[i] = 1.0f;
            for (int i = 0; i < 512 + 1; i++) hist[47 + s - 1 + i] = mk;
            vDSP_conv(hist, 1, w48_rev, 1, gz, 1, 512 + s - 1, 48);
            for (int i = 0; i < 512; i++) {
                float acc = 0.0f;
                for (int j = 0; j < s; j++) acc += gz[i + j];
                gf[i] = acc / (float)s;
            }
        } else if (mode == 2) {
            // ZOH(g_dec) -> conv with (w48 * box_s) of length 48 + s - 1!
            int L = 48 + s - 1;
            float hk[64] = {0}, hk_rev[64];
            for (int i = 0; i < 48; i++)
                for (int j = 0; j < s; j++) hk[i + j] += w48[i] / (float)s;
            for (int i = 0; i < L; i++) hk_rev[L - 1 - i] = hk[i];
            float hist[64 + 512];
            for (int i = 0; i < L - 1; i++) hist[i] = 1.0f;
            for (int i = 0; i < 512; i++) hist[L - 1 + i] = mk;
            vDSP_conv(hist, 1, hk_rev, 1, gf, 1, 512, L);
        } else if (mode == 3) {
            // Polyphase FIR of (w48 * tri_s) directly on decimated g_dec!
            // g_dec[k] = 1.0 for k < 0, mk for k >= 0.
            // Linear upsample g_in[n] = (1 - (sub+1)/s)*g_dec[k-1] + ((sub+1)/s)*g_dec[k] where n = k*s + sub.
            // Equivalently, impulse at k=0 produces tri(n) = (n+1)/s for n=0..s-1, (2s-1-n)/s for n=s..2s-2.
            // Convolve tri(0..2s-2) with w48(0..47) -> kernel h_poly of length 48 + 2s - 2!
            // Wait: output at phase p (n = m*s + p) = sum_k g_dec[m - k] * h_poly[k*s + p]!
            int Lp = 48 + 2 * s - 2;
            double hp[80] = {0};
            for (int i = 0; i < 48; i++) {
                for (int t = 0; t < 2 * s - 1; t++) {
                    double tri = (t < s) ? (double)(t + 1) / s : (double)(2 * s - 1 - t) / s;
                    hp[i + t] += (double)w48[i] * tri;
                }
            }
            for (int n = 0; n < 512; n++) {
                int m = n / s, p = n % s;
                float acc = 0.0f;
                for (int k = 0; k * s + p < Lp; k++) {
                    float gd = (m - k >= 0) ? mk : 1.0f;
                    acc = fmaf((float)hp[k * s + p], gd, acc);
                }
                gf[n] = acc;
            }
        } else if (mode == 4) {
            // Wait: what if `w48` is NOT 48 taps for s=2 and s=4?!
            // Check 48-tap half-sine with (i + 0.5)/48 vs (i + 1)/49? No, B0 was 0/512 with (i+1)/49!
            // Wait: what if `hist` is `48` taps initialized to `1.0f`, and `w48` is applied in DOUBLE?
            float hist[47 + 512];
            for (int i = 0; i < 47; i++) hist[i] = 1.0f;
            for (int i = 0; i < 512; i++) hist[47 + i] = mk;
            for (int sub = 0; sub < s; sub++) hist[47 + sub] = 1.0f + ((float)(sub + 1) / (float)s) * (mk - 1.0f);
            for (int i = 0; i < 512; i++) {
                double acc = 0.0;
                for (int j = 0; j < 48; j++) acc += (double)hist[47 + i - j] * (double)w48[j];
                gf[i] = (float)acc;
            }
        } else {
            // Check: what if linear upsampling is done via vDSP_vlint on g_dec = [1.0, mk, mk, ...]?
            float g_dec[512 + 2];
            g_dec[0] = 1.0f;
            for (int i = 1; i < 512 + 2; i++) g_dec[i] = mk;
            float idx[512], up[512];
            for (int i = 0; i < 512; i++) idx[i] = (float)(i + 1) / (float)s;
            vDSP_vlint(g_dec, idx, 1, up, 1, 512, 514);
            float hist[47 + 512];
            for (int i = 0; i < 47; i++) hist[i] = 1.0f;
            memcpy(hist + 47, up, 512 * sizeof(float));
            vDSP_conv(hist, 1, w48_rev, 1, gf, 1, 512, 48);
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
        printf("  %-7s mode=%d: diffs=%3d/512 max_ulp=%d\n", label, mode, diffs, mx);
    }
}
