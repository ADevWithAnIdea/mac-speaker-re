#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double ss_vdsp(const double c[5], float val, int bs, int warm1, int n_samp) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in}; float *outs[1] = {out};
    if (warm1) {
        for (int i = 0; i < bs; i++) in[i] = 1.0f;
        for (int b = 0; b < 4096 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
    }
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = n_samp / bs;
    double acc = 0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk*5)/6) { for (int i = 0; i < bs; i++) acc += out[i]; cnt += bs; }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    /* Exact oracle targets measured at bs=1, 4, 8:
     *   g= 0.00 (1.0000000): bs4=1.0040147, bs8=1.0136600
     *   g=-0.50 (0.9440609): bs8=0.9527703
     *   g=-1.00 (0.8912509): bs8=0.9048570
     *   g=-2.00 (0.7943282): bs8=0.8053578
     *   g=-3.00 (0.7079458): bs8=0.7140024
     *   g=-3.80 (0.6456542): bs8=0.6400880   <-- HUGE CLIFF (-0.86%!!)
     *   g=-4.00 (0.6309573): bs8=0.6329065
     *   g=-4.20 (0.6165950): bs8=0.6269387   <-- HUGE JUMP (+1.68%!!)
     *   g=-6.00 (0.5011872): bs8=0.5079982
     * Note: first check BOTH sum=114*2^-24 AND f64 bilinear LP2 for Q = 0.25..2.0, fc = 15..25 Hz!
     */
    const float gs[8]   = {1.0f, 0.9440609f, 0.8912509f, 0.7943282f, 0.7079458f, 0.6456542f, 0.6309573f, 0.6165950f};
    const double t8[8]  = {1.0136600, 0.9527703, 0.9048570, 0.8053578, 0.7140024, 0.6400880, 0.6329065, 0.6269387};

    /* 1. Wide f64 bilinear LP2 scan: fc = 19.5..20.5 (step 0.01), Q = 0.45..0.90 (step 0.002) */
    printf("=== 1. Wide f64 bilinear LP2 scan (fc=19.5..20.5, Q=0.45..0.90, exact f64 coeffs) ===\n");
    double best = 1e9;
    for (int ifc = 1950; ifc <= 2050; ifc++) {
        double fc = ifc * 0.01;
        double K = tan(M_PI * fc / 48000.0);
        for (int iq = 450; iq <= 900; iq += 2) {
            double Q = iq * 0.001;
            double d = 1.0 + K/Q + K*K;
            double c[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
            int s_ulp = (int)llround((1.0 + (double)(float)c[3] + (double)(float)c[4]) * ldexp(1.0, 24));
            if (s_ulp != 114) continue;
            /* Fast filter on g=1.0 bs8 and g=-3.8 bs8 */
            double y0 = ss_vdsp(c, gs[0], 8, 1, 12288);
            if (fabs(y0 - t8[0]) > 0.0020) continue;
            double y5 = ss_vdsp(c, gs[5], 8, 1, 12288);
            if (fabs(y5 - t8[5]) > 0.0030) continue;
            double y4 = ss_vdsp(c, 1.0f, 4, 1, 12288);
            double err = fabs(y4 - 1.0040147) + fabs(y0 - t8[0]) + fabs(y5 - t8[5]);
            for (int k = 1; k < 8; k++) {
                if (k == 5) continue;
                err += fabs(ss_vdsp(c, gs[k], 8, 1, 12288) - t8[k]);
            }
            if (err < best) {
                best = err;
                printf("  F64 BEST err9=%.6f | fc=%.2f Q=%.3f | bs4=%.7f bs8(1)=%.7f bs8(-3.8)=%.7f bs8(-4.2)=%.7f\n",
                       err, fc, Q, y4, y0, y5, ss_vdsp(c, gs[7], 8, 1, 12288));
            }
        }
    }

    /* 2. Wide f32-quantized scan across ALL a1 in [-1.9985, -1.9920] with sum=114*2^-24! */
    printf("\n=== 2. Wide f32-quantized scan a1 in [-1.9985, -1.9920] (Q=0.35..1.8!) ===\n");
    double best32 = 1e9;
    float a1_start = -1.9985f;
    uint32_t u0; memcpy(&u0, &a1_start, 4);
    /* Step through float32 values from -1.9985 to -1.9920 (~55000 ULPs -> step by 10 first, then refine!) */
    for (int step_idx = 0; step_idx < 55000; step_idx += 10) {
        uint32_t u = u0 - (uint32_t)step_idx;
        float a1; memcpy(&a1, &u, 4);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        /* Nominal b0 = 0.25*(1+a1+a2) * 1.0067 = 1.710e-6 (since bs8/Gin=1.01366 requires b0 ~ 1.710e-6 or 1.6987e-6) */
        float b0s[3] = {1.6987324e-6f, 1.705e-6f, 1.710e-6f};
        for (int ib = 0; ib < 3; ib++) {
            double c[5] = {b0s[ib], 2*b0s[ib], b0s[ib], a1, a2};
            double y0 = ss_vdsp(c, gs[0], 8, 1, 12288);
            if (fabs(y0 - t8[0]) > 0.0020) continue;
            double y5 = ss_vdsp(c, gs[5], 8, 1, 12288);
            if (fabs(y5 - t8[5]) > 0.0030) continue;
            double y4 = ss_vdsp(c, 1.0f, 4, 1, 12288);
            double err = fabs(y4 - 1.0040147) + fabs(y0 - t8[0]) + fabs(y5 - t8[5]);
            for (int k = 1; k < 8; k++) {
                if (k == 5) continue;
                err += fabs(ss_vdsp(c, gs[k], 8, 1, 12288) - t8[k]);
            }
            if (err < best32) {
                best32 = err;
                printf("  F32 BEST err9=%.6f | a1=%.9f a2=%.9f b0=%.7e | bs4=%.7f bs8(1)=%.7f bs8(-3.8)=%.7f\n",
                       err, a1, a2, b0s[ib], y4, y0, y5);
            }
        }
    }
    printf("Done (best_f64=%.6f, best_f32=%.6f).\n", best, best32);
    return 0;
}
