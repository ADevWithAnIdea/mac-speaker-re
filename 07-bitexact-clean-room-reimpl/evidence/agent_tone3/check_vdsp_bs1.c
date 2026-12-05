#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void test_vdsp_tri(const double c[5], const char *label) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in = 1.0f, out = 0.0f;
    const float *ins[1] = {&in};
    float *outs[1] = {&out};
    for (int i = 0; i < 8192; i++) vDSP_biquadm(st, ins, 1, outs, 1, 1);
    float y_before = out;
    in = 0.251188643150958f;
    for (int i = 0; i < 16384; i++) vDSP_biquadm(st, ins, 1, outs, 1, 1);
    float y_mid = out;
    in = 1.0f;
    for (int i = 0; i < 4500; i++) vDSP_biquadm(st, ins, 1, outs, 1, 1);
    double mn = 1e9, mx = -1e9;
    float prev = out;
    int hist[64] = {0};
    for (int i = 0; i < 12000; i++) {
        vDSP_biquadm(st, ins, 1, outs, 1, 1);
        if (out < mn) mn = out;
        if (out > mx) mx = out;
        int d = (int)llround(fabs((double)out - (double)prev) * ldexp(1.0, 24));
        if (d >= 0 && d < 64) hist[d]++;
        prev = out;
    }
    int best_d = 0;
    for (int d = 1; d < 64; d++) if (hist[d] > hist[best_d]) best_d = d;
    vDSP_biquadm_DestroySetup(st);
    printf("%-22s: before=%.8f mid=%.8f tri_slope=%2d*2^-24 max=%.8f min=%.8f\n",
           label, y_before, y_mid, best_d, mx, mn);
}

int main(void) {
    /* Compare vDSP_biquadm bs=1 (both f64 c and f32 c) on Q=0.642..0.654, 20 Hz! */
    double qs[] = {0.642, 0.643, 0.646, 0.648, 0.649, 0.650, 0.651, 0.652, 0.653, 0.654};
    for (int i = 0; i < 10; i++) {
        double Q = qs[i];
        double K = tan(M_PI * 20.0 / 48000.0), d = 1.0 + K/Q + K*K;
        double c64[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
        double c32[5] = {(float)c64[0], (float)c64[1], (float)c64[2], (float)c64[3], (float)c64[4]};
        char buf[64];
        snprintf(buf, sizeof(buf), "Q=%.3f f32", Q);
        test_vdsp_tri(c32, buf);
    }
    /* Also check if vDSP_biquadm bs=1 differs from fmaf on g=-7dB (0.44668359f)! */
    double K = tan(M_PI * 20.0 / 48000.0), d = 1.0 + K/0.642 + K*K;
    float b0 = (float)(K*K/d), a1 = (float)(2*(K*K-1)/d), a2 = (float)((1-K/0.642+K*K)/d);
    double c32[5] = {b0, 2*b0, b0, a1, a2};
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c32, 1, 1);
    float in = 0.44668359f, out = 0;
    const float *ins[1] = {&in}; float *outs[1] = {&out};
    for (int i = 0; i < 24576; i++) vDSP_biquadm(st, ins, 1, outs, 1, 1);
    vDSP_biquadm_DestroySetup(st);
    /* Non-FMA scalar TDF-II */
    float z1=0, z2=0, y=0;
    for (int i = 0; i < 24576; i++) {
        y = b0*in + z1;
        z1 = (2*b0)*in - a1*y + z2;
        z2 = b0*in - a2*y;
    }
    printf("Q=0.642 -7dB: vdsp_bs1=%.8f  non-fma=%.8f\n", out, y);
    return 0;
}
