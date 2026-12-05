
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

void test_s_calls(const char *label, const float *g_ref, int s, float mk_db) {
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
    int P = 48 / s;
    int Nd = 512 / s;

    // Precompute phase outputs ph[r][m] = conv(g_dec, w48[r, r+s, ..., r+(P-1)*s], P, IC=1, Nd)
    // Wait: we need ph[r][-1] (for m = -1, where g_dec is all 1.0)!
    float g_dec[64 + 512];
    for (int i = 0; i < P; i++) g_dec[i] = 1.0f; // includes m=-1 at offset P-1!
    for (int i = 0; i < Nd; i++) g_dec[P + i] = mk;

    // Test 3 ways of combining the s phase convs (each of length P = 48/s, IC=1, N=Nd):
    // mode=0: u_r[m] = conv(g_dec, w48[r::s], P), form ZOH z[m*s + q] = sum_{r<=q} u_r[m] + sum_{r>q} u_r[m-1], then boxcar_s(z)
    // mode=1: linear interp of g_dec -> s phases -> wait, that was method=0 (s^2 convs).
    //         What about linear interp of ZOH z? No, boxcar_s(z) IS exact linear interp of g_dec -> w48!
    // mode=2: DIRECTLY compute w_scaled[r][k] = w48[r + k*s] * s (so each phase sums to 1.0!!),
    //         Wait: if you scale w_r by s so sum(w_r) = 1.0, then ph_r = conv(g_dec, w_r * s) is STILL a 12-tap / 24-tap conv!
    //         Then ZOH z = (1/s) * sum_r ph_r, and boxcar_s(z) = ...
    // mode=3: What if g_dec is convolved with wP_exact (length P = 48/s) = box_s_dec(w48)? No, that gave 512/512!
    // mode=4: WAIT A SECOND!!
    //         WHAT ABOUT `vDSP_conv` WITH `P = 48 / s`, `IC = 1`, `N = Nd`, WHERE THE KERNEL IS `s * w48[r::s]`
    //         AND THE OUTPUT `y_zero_stuffed[m*s + r] = ph[r][m]` IS THEN PASSED THROUGH `box_s` TWICE (TRIANGLE INTERP)!!
    //         CHECK THAT!!
    //         Linear upsampling of g_dec by s = zero-stuff(g_dec) * tri_s!
    //         And w48 * (zero-stuff(g_dec) * tri_s) = (w48 * zero-stuff(g_dec)) * tri_s!!
    //         AND `w48 * zero-stuff(g_dec)` IS **LITERALLY** `s` CALLS TO `vDSP_conv(g_dec, 1, w_r_rev, 1, ph[r], 1, Nd, P)`!!
    //         WAIT A SECOND!!
    //         Let's check `m = 0` of `(w48 * zero-stuff(g_dec)) * tri_s`!!
    //         Wait: `zero-stuff(g_dec)` has `g_dec[m]` at `n = m*s` and `0` at `n = m*s + 1..s-1`!
    //         Then `y_zs[m*s + r] = sum_k g_dec[m - k] * w48[k*s + r] = ph[r][m]`!!
    //         Now convolve `y_zs` with `tri_s` (`[1/s, 2/s, ..., 1, ..., 2/s, 1/s]`):
    //         - For `s = 2`: `tri_2 = [0.5, 1.0, 0.5]`, so `gf[n] = 0.5*y_zs[n] + 1.0*y_zs[n-1] + 0.5*y_zs[n-2]`
    //           Wait: at `n = 0` (shifted by 1 so causal `tri = [0.5, 1.0, 0.5]` at lags `0, 1, 2`):
    //           `gf[0] = 0.5 * y_zs[0] + 1.0 * y_zs[-1] + 0.5 * y_zs[-2]`
    //                  = `0.5 * w48[0] * mk + ...`!! **EXACT MATCH TO `0.5 * w48[0]`!!**
    for (int mode = 0; mode < 4; mode++) {
        float ph[4][1 + 512];
        for (int r = 0; r < s; r++) {
            float wr_rev[48];
            for (int k = 0; k < P; k++) wr_rev[P - 1 - k] = w48[k * s + r];
            // ph[r][0] = m=-1 (all 1.0)
            float sum_r = 0.0f;
            for (int k = 0; k < P; k++) sum_r += wr_rev[k];
            ph[r][0] = sum_r;
            vDSP_conv(g_dec + 1, 1, wr_rev, 1, ph[r] + 1, 1, Nd, P);
        }
        float gf[512], gs[512];
        if (mode == 0) {
            // ZOH z[n] -> s-tap boxcar!
            float z[4 + 512];
            for (int i = 0; i < s - 1; i++) z[i] = 1.0f;
            for (int m = 0; m < Nd; m++) {
                for (int q = 0; q < s; q++) {
                    float acc = 0.0f;
                    for (int r = 0; r <= q; r++) acc += ph[r][m + 1];
                    for (int r = q + 1; r < s; r++) acc += ph[r][m];
                    z[s - 1 + m * s + q] = acc;
                }
            }
            for (int i = 0; i < 512; i++) {
                float acc = 0.0f;
                for (int j = 0; j < s; j++) acc += z[i + j];
                gf[i] = acc / (float)s;
            }
        } else if (mode == 1) {
            // y_zs[m*s + r] = ph[r][m], convolved with tri_s!
            // Note: for m < 0, y_zs[m*s + r] = ph[r][0] (sum of w48[r::s]!).
            float yzs[8 + 512];
            for (int i = -2 * s + 2; i < 0; i++) {
                int r = ((i % s) + s) % s;
                yzs[2 * s - 2 + i] = ph[r][0];
            }
            for (int m = 0; m < Nd; m++)
                for (int r = 0; r < s; r++)
                    yzs[2 * s - 2 + m * s + r] = ph[r][m + 1];
            for (int n = 0; n < 512; n++) {
                float acc = 0.0f;
                for (int t = 0; t < 2 * s - 1; t++) {
                    float tri = (t < s) ? (float)(t + 1) / (float)s : (float)(2 * s - 1 - t) / (float)s;
                    acc += tri * yzs[2 * s - 2 + n - t];
                }
                gf[n] = acc;
            }
        } else if (mode == 2) {
            // Same as mode 1 with fmaf
            float yzs[8 + 512];
            for (int i = -2 * s + 2; i < 0; i++) {
                int r = ((i % s) + s) % s;
                yzs[2 * s - 2 + i] = ph[r][0];
            }
            for (int m = 0; m < Nd; m++)
                for (int r = 0; r < s; r++)
                    yzs[2 * s - 2 + m * s + r] = ph[r][m + 1];
            for (int n = 0; n < 512; n++) {
                float acc = 0.0f;
                for (int t = 0; t < 2 * s - 1; t++) {
                    float tri = (t < s) ? (float)(t + 1) / (float)s : (float)(2 * s - 1 - t) / (float)s;
                    acc = fmaf(tri, yzs[2 * s - 2 + n - t], acc);
                }
                gf[n] = acc;
            }
        } else {
            // Same as mode 0 with vDSP_conv for boxcar_s? No, check ZOH with sum_r in reverse order!
            float z[4 + 512];
            for (int i = 0; i < s - 1; i++) z[i] = 1.0f;
            for (int m = 0; m < Nd; m++) {
                for (int q = 0; q < s; q++) {
                    float acc = 0.0f;
                    for (int r = 0; r < s; r++) acc += (r <= q) ? ph[r][m + 1] : ph[r][m];
                    z[s - 1 + m * s + q] = acc;
                }
            }
            float invs = 1.0f / (float)s;
            for (int i = 0; i < 512; i++) {
                float acc = 0.0f;
                for (int j = 0; j < s; j++) acc += z[i + j];
                gf[i] = acc * invs;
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
        printf("  %-7s mode=%d: diffs=%3d/512 max_ulp=%d\n", label, mode, diffs, mx);
    }
}
