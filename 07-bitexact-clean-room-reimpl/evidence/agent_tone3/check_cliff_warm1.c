#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if (x >= 0.0f) u = (uint32_t)((int32_t)u + d);
    else u = (uint32_t)((int32_t)u - d);
    float r; memcpy(&r, &u, 4);
    return r;
}

static double ss_vdsp(const double c[5], float val, int bs, int warm1) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[512], out[512];
    const float *ins[1] = {in}; float *outs[1] = {out};
    if (warm1) {
        for (int i = 0; i < bs; i++) in[i] = 1.0f;
        for (int b = 0; b < 4096 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
    }
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = 24576 / bs;
    double acc = 0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk*5)/6) { for (int i = 0; i < bs; i++) acc += out[i]; cnt += bs; }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    double K = tan(M_PI*20.0/48000.0), d = 1 + K/0.642 + K*K;
    double c642[5] = {(float)(K*K/d), (float)(2*K*K/d), (float)(K*K/d), (float)(2*(K*K-1)/d), (float)((1-K/0.642+K*K)/d)};
    double d2 = 1 + K/0.651 + K*K;
    double c651[5] = {(float)(K*K/d2), (float)(2*K*K/d2), (float)(K*K/d2), (float)(2*(K*K-1)/d2), (float)((1-K/0.651+K*K)/d2)};

    printf("=== Compare warm0 vs warm1 on Q=0.642 and Q=0.651 around -18 dB ===\n");
    double lvls[5] = {-19.0, -18.5, -18.0, -17.5, -17.0};
    double oras[5] = {0.6830790, 0.6594899, 0.6353350, 0.6314657, 0.6138242};
    for (int i = 0; i < 5; i++) {
        float gt = (float)pow(10.0, -0.5*(lvls[i] + 25.7483)/20.0);
        printf("lvl=%5.1f gt=%.7f | ora=%.7f | 642(w0=%.7f w1=%.7f) | 651(w0=%.7f w1=%.7f)\n",
               lvls[i], gt, oras[i],
               ss_vdsp(c642, gt, 512, 0), ss_vdsp(c642, gt, 512, 1),
               ss_vdsp(c651, gt, 512, 0), ss_vdsp(c651, gt, 512, 1));
    }

    /* Now scan Q = 0.50..0.75 (step 0.0005, both f32 and f64, bilinear & RBJ) at fc=20.0 Hz for G(-18.0) ~ 0.6353350 AND G(0dB, bs8) ~ 1.0136605! */
    printf("\n=== Scan fc=19.8..20.2 (step 0.02), Q=0.55..0.75 (step 0.001) for G(-18)=0.635335 & G(0)=1.013661 ===\n");
    float gt18 = (float)pow(10.0, -0.5*(-18.0 + 25.7483)/20.0);
    float gt175 = (float)pow(10.0, -0.5*(-17.5 + 25.7483)/20.0);
    double best = 1e9;
    for (int ifc = 1980; ifc <= 2020; ifc += 2) {
        double fc = ifc * 0.01;
        for (int iq = 550; iq <= 750; iq++) {
            double Q = iq * 0.001;
            double Kf = tan(M_PI*fc/48000.0), df = 1 + Kf/Q + Kf*Kf;
            double c64[5] = {Kf*Kf/df, 2*Kf*Kf/df, Kf*Kf/df, 2*(Kf*Kf-1)/df, (1-Kf/Q+Kf*Kf)/df};
            double c32[5] = {(float)c64[0], (float)c64[1], (float)c64[2], (float)c64[3], (float)c64[4]};
            for (int is32 = 0; is32 <= 1; is32++) {
                const double *c = is32 ? c32 : c64;
                double g18 = ss_vdsp(c, gt18, 512, 0);
                if (fabs(g18 - 0.6353350) > 0.0015) continue;
                double g0_8 = ss_vdsp(c, 1.0f, 8, 0);
                if (fabs(g0_8 - 1.0136605) > 0.0015) continue;
                double g0_4 = ss_vdsp(c, 1.0f, 4, 0);
                double g175 = ss_vdsp(c, gt175, 512, 0);
                double e = fabs(g18-0.6353350) + fabs(g0_8-1.0136605) + fabs(g0_4-1.0040133) + fabs(g175-0.6314657);
                if (e < best) {
                    best = e;
                    printf("  MATCH e=%.6f | fc=%.2f Q=%.3f %s | g18=%.7f g175=%.7f bs4=%.7f bs8=%.7f\n",
                           e, fc, Q, is32?"f32":"f64", g18, g175, g0_4, g0_8);
                }
            }
        }
    }
    return 0;
}
