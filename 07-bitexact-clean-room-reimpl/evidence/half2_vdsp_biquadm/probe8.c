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
            double f0 = 20.0 + 18000.0 * r1 * r1;
            double fs = 48000.0;
            double w0 = 2.0 * M_PI * f0 / fs;
            double Q = 0.5 + 25.0 * r2;
            double A = 0.25 + 2.5 * ((double)((s * 3 + c * 7 + (st >> 16)) % 100) / 100.0);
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

/* Stress test 1000 random C=1 filters to see if H/C1/C2 double computation ever has a 1-ULP mismatch */
static void compute_tier3_tables(const double *p, float H[8], float C1[8], float C2[8], int mode) {
    double b0 = p[0], b1 = p[1], b2 = p[2], a1 = p[3], a2 = p[4];
    double hd[8], c1[8], c2[8];
    if (mode == 0) {
        /* non-FMA TDF2 */
        double z1 = 0.0, z2 = 0.0;
        for (int i = 0; i < 8; i++) {
            double xi = (i == 0) ? 1.0 : 0.0;
            double out = b0 * xi + z1;
            z1 = b1 * xi - a1 * out + z2;
            z2 = b2 * xi - a2 * out;
            hd[i] = out;
        }
        c1[0] = 1.0; c1[1] = -a1;
        c2[0] = 0.0; c2[1] = 1.0;
        for (int i = 2; i < 8; i++) {
            c1[i] = -a1 * c1[i - 1] - a2 * c1[i - 2];
            c2[i] = -a1 * c2[i - 1] - a2 * c2[i - 2];
        }
    } else if (mode == 1) {
        /* FMA TDF2 */
        double z1 = 0.0, z2 = 0.0;
        for (int i = 0; i < 8; i++) {
            double xi = (i == 0) ? 1.0 : 0.0;
            double out = fma(b0, xi, z1);
            z1 = fma(-a1, out, fma(b1, xi, z2));
            z2 = fma(-a2, out, b2 * xi);
            hd[i] = out;
        }
        c1[0] = 1.0; c1[1] = -a1;
        c2[0] = 0.0; c2[1] = 1.0;
        for (int i = 2; i < 8; i++) {
            c1[i] = fma(-a1, c1[i - 1], -a2 * c1[i - 2]);
            c2[i] = fma(-a1, c2[i - 1], -a2 * c2[i - 2]);
        }
    } else {
        /* Explicit closed-form / recurrence using fma(-a2, ..., -a1*...) */
        hd[0] = b0;
        hd[1] = b1 - a1 * hd[0];
        hd[2] = b2 - a1 * hd[1] - a2 * hd[0];
        for (int i = 3; i < 8; i++) hd[i] = -a1 * hd[i - 1] - a2 * hd[i - 2];
        c1[0] = 1.0; c1[1] = -a1;
        c2[0] = 0.0; c2[1] = 1.0;
        for (int i = 2; i < 8; i++) {
            c1[i] = fma(-a2, c1[i - 2], -a1 * c1[i - 1]);
            c2[i] = fma(-a2, c2[i - 2], -a1 * c2[i - 1]);
        }
    }
    for (int i = 0; i < 8; i++) {
        H[i] = (float)hd[i];
        C1[i] = (float)c1[i];
        C2[i] = (float)c2[i];
    }
}

static void run_tier3_1ch(const double *p, const float *x, float *y, size_t n, int mode) {
    float b0 = (float)p[0], b1 = (float)p[1], b2 = (float)p[2], a1 = (float)p[3], a2 = (float)p[4];
    float H[8], C1[8], C2[8];
    compute_tier3_tables(p, H, C1, C2, mode);
    float z1 = 0, z2 = 0;
    size_t i = 0;
    while (i + 8 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * xb[0];
            A = fmaf(H[k - 1], xb[1], A);
            A = fmaf(H[k - 2], xb[2], A);
            A = fmaf(H[k - 3], xb[3], A);
            A = fmaf(C1[k], z1, A);
            float B = H[k - 4] * xb[4];
            B = fmaf(C2[k], z2, B);
            if (k >= 5) B = fmaf(H[k - 5], xb[5], B);
            if (k >= 6) B = fmaf(H[k - 6], xb[6], B);
            if (k >= 7) B = fmaf(H[k - 7], xb[7], B);
            yb[k] = A + B;
        }
        z1 = fmaf(-a1, yb[7], fmaf(-a2, yb[6], fmaf(b1, xb[7], b2 * xb[6])));
        z2 = fmaf(-a2, yb[7], b2 * xb[7]);
        i += 8;
    }
    while (i + 4 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
        z2 = fmaf(-a2, yb[3], b2 * xb[3]);
        i += 4;
    }
    for (; i < n; i++) {
        float xi = x[i];
        float yi = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * yi);
        y[i] = yi;
    }
}

int main(void) {
    printf("=== 1. Stress test 2000 random filters on C=1 S=1 N=64 (modes 0,1,2) ===\n");
    float x64[64], ref64[64], my64[64];
    gen_audio(x64, 64, 424242);
    int fails[3] = {0, 0, 0};
    for (uint32_t trial = 0; trial < 2000; trial++) {
        double c5[5];
        fill_coeffs(c5, 1, 1, 10000 + trial * 17);
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c5, 1, 1);
        const float *ins[1] = {x64};
        float *outs[1] = {ref64};
        vDSP_biquadm(st, ins, 1, outs, 1, 64);
        vDSP_biquadm_DestroySetup(st);
        for (int mode = 0; mode < 3; mode++) {
            run_tier3_1ch(c5, x64, my64, 64, mode);
            for (int i = 0; i < 64; i++) {
                if (f2u(ref64[i]) != f2u(my64[i])) {
                    fails[mode]++;
                    break;
                }
            }
        }
    }
    printf("2000 trials fails: mode0(noFMA)=%d, mode1(FMA)=%d, mode2(closed)=%d\n",
           fails[0], fails[1], fails[2]);

    printf("\n=== 2. Subnormals & -0.0f probe (C=1, 2, 4 at bs=1, 4, 8, 16) ===\n");
    {
        float special[16] = {
            0.0f, -0.0f, 1e-40f, -1e-40f, 1e-38f, -1e-38f, 1e-44f, -1e-44f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        };
        double c_pass[20];
        /* Scale by 0.5 and pole at 0.5 so subnormals stay subnormal */
        for (int c = 0; c < 4; c++) {
            c_pass[c*5+0] = 0.5; c_pass[c*5+1] = 0.0; c_pass[c*5+2] = 0.0;
            c_pass[c*5+3] = -0.5; c_pass[c*5+4] = 0.0;
        }
        size_t cs[3] = {1, 2, 4};
        for (int ci = 0; ci < 3; ci++) {
            size_t C = cs[ci];
            float out[4][16];
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c_pass, 1, C);
            const float *ins[4] = {special, special, special, special};
            float *outs[4] = {out[0], out[1], out[2], out[3]};
            vDSP_biquadm(st, ins, 1, outs, 1, 16);
            vDSP_biquadm_DestroySetup(st);
            printf("C=%zu special[0..7]: ", C);
            for (int i = 0; i < 8; i++) printf("0x%08x ", f2u(out[0][i]));
            printf("\n");
        }
    }

    printf("\n=== 3. SetActiveFilters exact behavior (S=4, C=4 and C=1) ===\n");
    {
        double c4[4 * 4 * 5];
        fill_coeffs(c4, 4, 4, 555);
        float in4[4][64], out_mask[4][64], out_sub[4][64];
        for (int c = 0; c < 4; c++) gen_audio(in4[c], 64, 100 + c);

        /* Active sections: {true, false, true, false} -> should equal 2-section filter with sec 0 and sec 2? */
        bool mask[4] = {true, false, true, false};
        vDSP_biquadm_Setup st1 = vDSP_biquadm_CreateSetup(c4, 4, 4);
        vDSP_biquadm_SetActiveFilters(st1, mask);
        const float *ins[4] = {in4[0], in4[1], in4[2], in4[3]};
        float *o1[4] = {out_mask[0], out_mask[1], out_mask[2], out_mask[3]};
        vDSP_biquadm(st1, ins, 1, o1, 1, 64);
        vDSP_biquadm_DestroySetup(st1);

        double c2[2 * 4 * 5];
        memcpy(c2, c4 + 0 * 20, 20 * sizeof(double));
        memcpy(c2 + 20, c4 + 2 * 20, 20 * sizeof(double));
        vDSP_biquadm_Setup st2 = vDSP_biquadm_CreateSetup(c2, 2, 4);
        float *o2[4] = {out_sub[0], out_sub[1], out_sub[2], out_sub[3]};
        vDSP_biquadm(st2, ins, 1, o2, 1, 64);
        vDSP_biquadm_DestroySetup(st2);

        int d = 0;
        for (int c = 0; c < 4; c++)
            for (int i = 0; i < 64; i++)
                if (f2u(out_mask[c][i]) != f2u(out_sub[c][i])) d++;
        printf("SetActiveFilters {1,0,1,0} vs 2-sec {sec0,sec2} (C=4): %d diffs\n", d);

        /* Also test toggling active off then back on: does it preserve state or reset state? */
        vDSP_biquadm_Setup st3 = vDSP_biquadm_CreateSetup(c4, 4, 4);
        bool all_on[4] = {true, true, true, true};
        bool s1_off[4] = {true, false, true, true};
        float tmp[4][64], resA[4][64], resB[4][64];
        float *ot[4] = {tmp[0], tmp[1], tmp[2], tmp[3]};
        float *oa[4] = {resA[0], resA[1], resA[2], resA[3]};
        float *ob[4] = {resB[0], resB[1], resB[2], resB[3]};
        /* Run 32 samples all on, then 16 with s1 off, then 16 all on */
        vDSP_biquadm(st3, ins, 1, ot, 1, 32);
        vDSP_biquadm_SetActiveFilters(st3, s1_off);
        const float *ins_m[4] = {in4[0]+32, in4[1]+32, in4[2]+32, in4[3]+32};
        vDSP_biquadm(st3, ins_m, 1, ot, 1, 16);
        vDSP_biquadm_SetActiveFilters(st3, all_on);
        const float *ins_e[4] = {in4[0]+48, in4[1]+48, in4[2]+48, in4[3]+48};
        vDSP_biquadm(st3, ins_e, 1, oa, 1, 16);
        vDSP_biquadm_DestroySetup(st3);

        /* Compare vs keeping s1 state frozen while off vs zeroing s1 state when toggled */
        float s1[4][4] = {{0}}, s2[4][4] = {{0}};
        for (int reset_when_off = 0; reset_when_off <= 1; reset_when_off++) {
            memset(s1, 0, sizeof(s1)); memset(s2, 0, sizeof(s2));
            for (int i = 0; i < 64; i++) {
                for (int c = 0; c < 4; c++) {
                    float x = in4[c][i];
                    for (int s = 0; s < 4; s++) {
                        if (i >= 32 && i < 48 && s == 1) {
                            if (reset_when_off) { s1[s][c] = 0; s2[s][c] = 0; }
                            continue;
                        }
                        const double *p = c4 + (s * 4 + c) * 5;
                        float y = fmaf((float)p[0], x, s1[s][c]);
                        s1[s][c] = fmaf(-(float)p[3], y, fmaf((float)p[1], x, s2[s][c]));
                        s2[s][c] = fmaf(-(float)p[4], y, (float)p[2] * x);
                        x = y;
                    }
                    if (i >= 48) resB[c][i - 48] = x;
                }
            }
            int dm = 0;
            for (int c = 0; c < 4; c++)
                for (int i = 0; i < 16; i++)
                    if (f2u(resA[c][i]) != f2u(resB[c][i])) dm++;
            printf("  Toggle s1 off->on (reset=%d): %d diffs\n", reset_when_off, dm);
        }
    }

    printf("\n=== 4. SetTargets exact formula & FMA order probe ===\n");
    {
        double c_init[10], c_targ[10];
        fill_coeffs(c_init, 1, 2, 111);
        fill_coeffs(c_targ, 1, 2, 222);
        float in2[2][64], out2[2][64];
        gen_audio(in2[0], 64, 333);
        gen_audio(in2[1], 64, 444);

        /* First test pure gain with non-dyadic rate=0.9f and thresh=0.001f to check exact coeff update rounding */
        double g_init[10] = { 0.3, 0, 0, 0, 0,  0.3, 0, 0, 0, 0 };
        double g_targ[10] = { 1.7, 0, 0, 0, 0,  1.7, 0, 0, 0, 0 };
        float ones[64], gout[2][64];
        for (int i = 0; i < 64; i++) ones[i] = 1.0f;

        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(g_init, 1, 2);
        float rate = 0.9f, thresh = 0.01f;
        vDSP_biquadm_SetTargetsDouble(st, g_targ, rate, thresh, 0, 0, 1, 2);
        const float *ins[2] = {ones, ones};
        float *outs[2] = {gout[0], gout[1]};
        vDSP_biquadm(st, ins, 1, outs, 1, 64);
        vDSP_biquadm_DestroySetup(st);

        /* Test candidate coeff update formulas:
         * A: c = c + (1-rate)*(t - c) [no fma / fma]
         * B: c = fmaf(rate, c, (1-rate)*t)
         * C: c = t + rate*(c - t) = fmaf(rate, c - t, t)
         * D: double precision update
         */
        float cur[4] = {(float)g_init[0], (float)g_init[0], (float)g_init[0], (float)g_init[0]};
        double curd = g_init[0];
        float targ = (float)g_targ[0];
        int diff_m[6] = {0};
        float cur4 = (float)g_init[0], cur5 = (float)g_init[0];
        for (int i = 0; i < 64; i++) {
            float ref = gout[0][i];
            if (f2u(cur[0]) != f2u(ref)) diff_m[0]++;
            if (f2u(cur[1]) != f2u(ref)) diff_m[1]++;
            if (f2u(cur[2]) != f2u(ref)) diff_m[2]++;
            if (f2u(cur[3]) != f2u(ref)) diff_m[3]++;
            if (f2u(cur4)   != f2u(ref)) diff_m[4]++;
            if (f2u((float)curd) != f2u(ref)) diff_m[5]++;

            /* Check threshold on diff = |t - c| or |next - t|? Print around convergence! */
            if (i < 5 || (i >= 44 && i <= 54)) {
                printf("  i=%2d ref=%.9g (0x%08x) | A=%.9g(0x%08x) B=%.9g(0x%08x) C=%.9g(0x%08x) D=%.9g(0x%08x)\n",
                       i, ref, f2u(ref),
                       cur[0], f2u(cur[0]), cur[1], f2u(cur[1]), cur[2], f2u(cur[2]), cur[3], f2u(cur[3]));
            }
            /* A: fmaf(1-rate, targ-c, c) */
            cur[0] = (fabsf(targ - cur[0]) < thresh) ? targ : fmaf(1.0f - rate, targ - cur[0], cur[0]);
            /* B: fmaf(rate, c, (1-rate)*targ) */
            cur[1] = (fabsf(targ - cur[1]) < thresh) ? targ : fmaf(rate, cur[1], (1.0f - rate) * targ);
            /* C: fmaf(rate, c - targ, targ) */
            cur[2] = (fabsf(targ - cur[2]) < thresh) ? targ : fmaf(rate, cur[2] - targ, targ);
            /* D: c + (1-rate)*(targ - c) no fma */
            cur[3] = (fabsf(targ - cur[3]) < thresh) ? targ : (cur[3] + (1.0f - rate) * (targ - cur[3]));
            /* E: rate*c + (1-rate)*targ no fma */
            cur4   = (fabsf(targ - cur4)   < thresh) ? targ : (rate * cur4 + (1.0f - rate) * targ);
            /* F: double */
            curd   = (fabs(g_targ[0] - curd) < (double)thresh) ? g_targ[0] : (curd + (1.0 - (double)rate) * (g_targ[0] - curd));
        }
        printf("  SetTargets 1D gain diffs: A=%d B=%d C=%d D=%d E=%d F=%d\n",
               diff_m[0], diff_m[1], diff_m[2], diff_m[3], diff_m[4], diff_m[5]);
        (void)cur5; (void)in2; (void)out2; (void)c_init; (void)c_targ;
    }

    return 0;
}
