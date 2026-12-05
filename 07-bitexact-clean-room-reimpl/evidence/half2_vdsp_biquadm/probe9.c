#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

static void fill_coeffs(double *coeffs, size_t n_sec, size_t n_ch, uint32_t seed) {
    uint32_t st = seed;
    for (size_t s = 0; s < n_sec; s++) {
        for (size_t c = 0; c < n_ch; c++) {
            st = st * 1664525u + 1013904223u;
            double r1 = (double)(st & 0xffffu) / 65536.0;
            st = st * 1664525u + 1013904223u;
            double r2 = (double)(st & 0xffffu) / 65536.0;
            double f0 = 80.0 + 3000.0 * r1 * r1;
            double fs = 48000.0;
            double w0 = 2.0 * M_PI * f0 / fs;
            double Q = 1.0 + 8.0 * r2;
            double A = 0.6 + 1.4 * ((double)((s + c) % 5) / 4.0);
            double alpha = sin(w0) / (2.0 * Q);
            double a0 = 1.0 + alpha / A;
            double *dst = coeffs + (s * n_ch + c) * 5;
            dst[0] = (1.0 + alpha * A) / a0;
            dst[1] = (-2.0 * cos(w0)) / a0;
            dst[2] = (1.0 - alpha * A) / a0;
            dst[3] = (-2.0 * cos(w0)) / a0;
            dst[4] = (1.0 - alpha / A) / a0;
        }
    }
}

int main(void) {
    printf("=== 1. SetTargets full biquad probe (C=1, 2, 4, S=2) ===\n");
    {
        double c_init[2 * 4 * 5], c_targ[2 * 4 * 5];
        fill_coeffs(c_init, 2, 4, 111);
        fill_coeffs(c_targ, 2, 4, 222);
        float in4[4][128], ref4[4][128];
        for (int c = 0; c < 4; c++) gen_audio(in4[c], 128, 300 + c);

        /* Test exact ramping on C=2, S=1, N=128 with rate=0.8f, thresh=0.005f */
        float rate = 0.8f, thresh = 0.005f;
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c_init, 1, 2);
        vDSP_biquadm_SetTargetsDouble(st, c_targ, rate, thresh, 0, 0, 1, 2);
        const float *ins[2] = {in4[0], in4[1]};
        float *outs[2] = {ref4[0], ref4[1]};
        vDSP_biquadm(st, ins, 1, outs, 1, 128);
        vDSP_biquadm_DestroySetup(st);

        /* Also test bs=1 vs bs=128 while ramping! */
        float ref_bs1[2][128];
        st = vDSP_biquadm_CreateSetup(c_init, 1, 2);
        vDSP_biquadm_SetTargetsDouble(st, c_targ, rate, thresh, 0, 0, 1, 2);
        for (int i = 0; i < 128; i++) {
            const float *pi[2] = {in4[0] + i, in4[1] + i};
            float *po[2] = {ref_bs1[0] + i, ref_bs1[1] + i};
            vDSP_biquadm(st, pi, 1, po, 1, 1);
        }
        vDSP_biquadm_DestroySetup(st);
        int d_bs1 = 0;
        for (int c = 0; c < 2; c++)
            for (int i = 0; i < 128; i++)
                if (f2u(ref4[c][i]) != f2u(ref_bs1[c][i])) d_bs1++;
        printf("C=2 S=1 ramping: bs=128 vs bs=1 diffs = %d\n", d_bs1);

        /* Test candidate ramping models:
         * Test s2_v1 in {0, 1}, coeff update in double (fma vs no-fma), threshold per-coeff vs max-coeff-per-section!
         */
        for (int s2v = 0; s2v <= 1; s2v++) {
            for (int upd = 0; upd < 4; upd++) {
                for (int thr_mode = 0; thr_mode < 3; thr_mode++) {
                    double cur[2][5], targ[2][5];
                    float z1[2] = {0, 0}, z2[2] = {0, 0};
                    for (int c = 0; c < 2; c++) {
                        for (int k = 0; k < 5; k++) {
                            cur[c][k] = c_init[c * 5 + k];
                            targ[c][k] = c_targ[c * 5 + k];
                        }
                    }
                    int diffs = 0;
                    int first_diff = -1;
                    for (int i = 0; i < 128; i++) {
                        for (int c = 0; c < 2; c++) {
                            float b0 = (float)cur[c][0], b1 = (float)cur[c][1], b2 = (float)cur[c][2];
                            float a1 = (float)cur[c][3], a2 = (float)cur[c][4];
                            float x = in4[c][i];
                            float y = fmaf(b0, x, z1[c]);
                            z1[c] = fmaf(-a1, y, fmaf(b1, x, z2[c]));
                            z2[c] = s2v ? fmaf(b2, x, -a2 * y) : fmaf(-a2, y, b2 * x);
                            if (f2u(y) != f2u(ref4[c][i])) {
                                diffs++;
                                if (first_diff < 0) first_diff = i;
                            }
                            /* Update cur */
                            double r = (double)rate;
                            double th = (double)thresh;
                            int all_close = 1;
                            for (int k = 0; k < 5; k++) {
                                double next;
                                if (upd == 0) next = cur[c][k] + (1.0 - r) * (targ[c][k] - cur[c][k]);
                                else if (upd == 1) next = r * cur[c][k] + (1.0 - r) * targ[c][k];
                                else if (upd == 2) next = fma(1.0 - r, targ[c][k] - cur[c][k], cur[c][k]);
                                else next = fma(r, cur[c][k] - targ[c][k], targ[c][k]);
                                if (thr_mode == 0) {
                                    /* snap per coeff if |next - targ| < th */
                                    cur[c][k] = (fabs(targ[c][k] - next) < th) ? targ[c][k] : next;
                                } else if (thr_mode == 1) {
                                    /* snap per coeff if |next - targ| <= th */
                                    cur[c][k] = (fabs(targ[c][k] - next) <= th) ? targ[c][k] : next;
                                } else {
                                    cur[c][k] = next;
                                    if (fabs(targ[c][k] - next) >= th) all_close = 0;
                                }
                            }
                            if (thr_mode == 2 && all_close) {
                                for (int k = 0; k < 5; k++) cur[c][k] = targ[c][k];
                            }
                        }
                    }
                    if (diffs == 0) {
                        printf("  RAMP EXACT MATCH: s2v=%d upd=%d thr_mode=%d\n", s2v, upd, thr_mode);
                    } else if (diffs < 10) {
                        printf("  RAMP NEAR MATCH:  s2v=%d upd=%d thr_mode=%d diffs=%d first=%d\n",
                               s2v, upd, thr_mode, diffs, first_diff);
                    }
                }
            }
        }
    }

    printf("\n=== 2. Check SetTargets convergence -> post-convergence fast path (C=1 & C=2) ===\n");
    {
        double c_init[10], c_targ[10];
        fill_coeffs(c_init, 1, 2, 111);
        fill_coeffs(c_targ, 1, 2, 222);
        float in2[2][256], out_ramp[2][256], out_ref[2][256];
        gen_audio(in2[0], 256, 333);
        gen_audio(in2[1], 256, 444);

        /* Ramp with rate=0.0f, thresh=1e-6f: should snap immediately on sample 1! */
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c_init, 1, 2);
        vDSP_biquadm_SetTargetsDouble(st, c_targ, 0.0f, 1e-6f, 0, 0, 1, 2);
        const float *ins[2] = {in2[0], in2[1]};
        float *outs[2] = {out_ramp[0], out_ramp[1]};
        /* Call 1: 16 samples (converges during call 1) */
        vDSP_biquadm(st, ins, 1, outs, 1, 16);
        /* Call 2: 240 samples (already converged!) */
        const float *ins2[2] = {in2[0]+16, in2[1]+16};
        float *outs2[2] = {out_ramp[0]+16, out_ramp[1]+16};
        vDSP_biquadm(st, ins2, 1, outs2, 1, 240);
        vDSP_biquadm_DestroySetup(st);

        /* Also test same with C=1 */
        vDSP_biquadm_Setup st1 = vDSP_biquadm_CreateSetup(c_init, 1, 1);
        vDSP_biquadm_SetTargetsDouble(st1, c_targ, 0.0f, 1e-6f, 0, 0, 1, 1);
        const float *i1a[1] = {in2[0]}, *i1b[1] = {in2[0]+16};
        float o1[256];
        float *o1a[1] = {o1}, *o1b[1] = {o1+16};
        vDSP_biquadm(st1, i1a, 1, o1a, 1, 16);
        vDSP_biquadm(st1, i1b, 1, o1b, 1, 240);
        vDSP_biquadm_DestroySetup(st1);

        /* Compare call 2 of C=2 against s2v=0 vs s2v=1 (starting from same state at sample 16) */
        vDSP_biquadm_Setup st_chk = vDSP_biquadm_CreateSetup(c_init, 1, 2);
        vDSP_biquadm_SetTargetsDouble(st_chk, c_targ, 0.0f, 1e-6f, 0, 0, 1, 2);
        vDSP_biquadm(st_chk, ins, 1, (float *[]){out_ref[0], out_ref[1]}, 1, 16);
        /* Run call 2 at bs=1 */
        for (int i = 16; i < 256; i++) {
            const float *pi[2] = {in2[0]+i, in2[1]+i};
            float *po[2] = {out_ref[0]+i, out_ref[1]+i};
            vDSP_biquadm(st_chk, pi, 1, po, 1, 1);
        }
        vDSP_biquadm_DestroySetup(st_chk);
        int d_post = 0;
        for (int c = 0; c < 2; c++)
            for (int i = 16; i < 256; i++)
                if (f2u(out_ramp[c][i]) != f2u(out_ref[c][i])) d_post++;
        printf("C=2 post-convergence call2 (bs=240 vs bs=1): %d diffs (0=>still scalar, >0=>back to fast v0!)\n", d_post);
    }

    printf("\n=== 3. Check in-place & cross-channel aliasing (X[0]==Y[1], X[1]==Y[0]) ===\n");
    {
        double c2[4 * 2 * 5];
        fill_coeffs(c2, 4, 2, 888);
        float a[2][64], ref[2][64];
        gen_audio(a[0], 64, 1); gen_audio(a[1], 64, 2);
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c2, 4, 2);
        const float *ins[2] = {a[0], a[1]};
        float *outs[2] = {ref[0], ref[1]};
        vDSP_biquadm(st, ins, 1, outs, 1, 64);
        vDSP_biquadm_DestroySetup(st);

        /* Swapped alias: Y[0] = a[1], Y[1] = a[0] */
        float b[2][64];
        memcpy(b, a, sizeof(a));
        st = vDSP_biquadm_CreateSetup(c2, 4, 2);
        const float *ins_sw[2] = {b[0], b[1]};
        float *outs_sw[2] = {b[1], b[0]};
        vDSP_biquadm(st, ins_sw, 1, outs_sw, 1, 64);
        vDSP_biquadm_DestroySetup(st);
        int d_sw = 0;
        for (int i = 0; i < 64; i++) {
            if (f2u(b[1][i]) != f2u(ref[0][i])) d_sw++;
            if (f2u(b[0][i]) != f2u(ref[1][i])) d_sw++;
        }
        printf("C=2 swapped alias (Y[0]=X[1], Y[1]=X[0]): %d diffs\n", d_sw);
    }

    printf("\n=== 4. Check CopyState & ResetState ===\n");
    {
        double c4[4 * 4 * 5];
        fill_coeffs(c4, 4, 4, 999);
        float in4[4][64], oA[4][64], oB[4][64];
        for (int c = 0; c < 4; c++) gen_audio(in4[c], 64, 50 + c);

        vDSP_biquadm_Setup s1 = vDSP_biquadm_CreateSetup(c4, 4, 4);
        vDSP_biquadm_Setup s2 = vDSP_biquadm_CreateSetup(c4, 4, 4);
        const float *i0[4] = {in4[0], in4[1], in4[2], in4[3]};
        const float *i1[4] = {in4[0]+32, in4[1]+32, in4[2]+32, in4[3]+32};
        float *pA0[4] = {oA[0], oA[1], oA[2], oA[3]};
        float *pA1[4] = {oA[0]+32, oA[1]+32, oA[2]+32, oA[3]+32};
        float *pB1[4] = {oB[0]+32, oB[1]+32, oB[2]+32, oB[3]+32};
        vDSP_biquadm(s1, i0, 1, pA0, 1, 32);
        vDSP_biquadm_CopyState(s2, s1);
        vDSP_biquadm(s1, i1, 1, pA1, 1, 32);
        vDSP_biquadm(s2, i1, 1, pB1, 1, 32);
        int d_cp = 0;
        for (int c = 0; c < 4; c++)
            for (int i = 32; i < 64; i++)
                if (f2u(oA[c][i]) != f2u(oB[c][i])) d_cp++;
        vDSP_biquadm_ResetState(s2);
        vDSP_biquadm(s2, i0, 1, pB1, 1, 32);
        int d_rs = 0;
        for (int c = 0; c < 4; c++)
            for (int i = 0; i < 32; i++)
                if (f2u(oA[c][i]) != f2u(oB[c][i + 32])) d_rs++;
        vDSP_biquadm_DestroySetup(s1);
        vDSP_biquadm_DestroySetup(s2);
        printf("CopyState diffs=%d, ResetState diffs=%d\n", d_cp, d_rs);
    }

    return 0;
}
