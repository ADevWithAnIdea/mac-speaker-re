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

/* Exact steady state of vDSP_biquadm starting from 0 vs starting from 1.0 (running 24576 samples at val) */
static double ss_vdsp(const double c[5], float val, int bs, int warm_from_one) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in};
    float *outs[1] = {out};
    if (warm_from_one) {
        for (int i = 0; i < bs; i++) in[i] = 1.0f;
        for (int b = 0; b < 8192 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
    }
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = 24576 / bs;
    double acc = 0.0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk * 5) / 6) {
            for (int i = 0; i < bs; i++) acc += out[i];
            cnt += bs;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

static float ss_bs1_exact(float b0, float b1, float b2, float a1, float a2, float val) {
    float z1 = 1.0f * (1.0f - b0), z2 = 1.0f * (b2 - a2);
    float y = 1.0f;
    for (int i = 0; i < 24576; i++) {
        y = fmaf(b0, val, z1);
        z1 = fmaf(-a1, y, fmaf(b1, val, z2));
        z2 = fmaf(b2, val, -a2 * y);
    }
    return y;
}

int main(void) {
    /* First test Q=0.642 20Hz with 24576 samples vs 6000 samples, and warm_from_one=0 vs 1! */
    double K = tan(M_PI * 20.0 / 48000.0), d = 1.0 + K/0.642 + K*K;
    float b0c = (float)(K*K/d), a1c = (float)(2*(K*K-1)/d), a2c = (float)((1-K/0.642+K*K)/d);
    double cf[5] = {b0c, 2*b0c, b0c, a1c, a2c};
    printf("Check 24576 iters on Q=0.642 20Hz (f32 c) for g=-7dB (ora 0.4519655) and g=-12dB (ora 0.2510067):\n");
    printf("  bs1_exact -7dB: %.8f | vdsp(warm0)=%.8f vdsp(warm1)=%.8f\n",
           ss_bs1_exact(b0c, 2*b0c, b0c, a1c, a2c, 0.44668359f),
           ss_vdsp(cf, 0.44668359f, 1, 0), ss_vdsp(cf, 0.44668359f, 1, 1));
    printf("  bs1_exact -12dB: %.8f | vdsp(warm0)=%.8f vdsp(warm1)=%.8f\n",
           ss_bs1_exact(b0c, 2*b0c, b0c, a1c, a2c, 0.25118864f),
           ss_vdsp(cf, 0.25118864f, 1, 0), ss_vdsp(cf, 0.25118864f, 1, 1));

    /* Check DOUBLE (non-quantized) analytical bilinear LP2 over fc=19.5..20.5 (step 0.02), Q=0.630..0.660 (step 0.0005)! */
    printf("\n=== Checking analytical f64 & f32 bilinear LP2 (fc=19.8..20.2, Q=0.635..0.655) ===\n");
    double best_f64 = 1e9, best_f32 = 1e9;
    for (int ifc = 1980; ifc <= 2020; ifc += 2) {
        double fc = ifc * 0.01;
        for (int iq = 6350; iq <= 6550; iq += 5) {
            double Q = iq * 0.0001;
            double K = tan(M_PI * fc / 48000.0), d = 1.0 + K/Q + K*K;
            double c64[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
            double c32[5] = {(float)c64[0], (float)c64[1], (float)c64[2], (float)c64[3], (float)c64[4]};
            /* Fast check bs1 at -7dB and -5dB and -12dB! */
            float y7_32 = ss_bs1_exact((float)c32[0], (float)c32[1], (float)c32[2], (float)c32[3], (float)c32[4], 0.44668359f);
            float y12_32 = ss_bs1_exact((float)c32[0], (float)c32[1], (float)c32[2], (float)c32[3], (float)c32[4], 0.25118864f);
            double e32_fast = fabs(y7_32 - 0.45196554) + fabs(y12_32 - 0.25100670);
            if (e32_fast < 0.00015) {
                double s4 = ss_vdsp(c32, 1.0f, 4, 0), s8 = ss_vdsp(c32, 1.0f, 8, 0);
                double s8_6 = ss_vdsp(c32, 0.50118723f, 8, 0), s8_10 = ss_vdsp(c32, 0.31622777f, 8, 0);
                double err = e32_fast + fabs(s4-1.00401329) + fabs(s8-1.01366052) + fabs(s8_6-0.50793962) + fabs(s8_10-0.31734941);
                if (err < best_f32 || err < 0.0005) {
                    if (err < best_f32) best_f32 = err;
                    printf("F32 err=%.7f | fc=%.2f Q=%.4f | b0=%.9e a1=%.9f a2=%.9f | -7:%.7f -12:%.7f bs4:%.7f bs8:%.7f -6_8:%.7f -10_8:%.7f\n",
                           err, fc, Q, c32[0], c32[3], c32[4], y7_32, y12_32, s4, s8, s8_6, s8_10);
                }
            }
            /* Also check f64 passed straight to vDSP_biquadm (bs8 at 1.0)! */
            if (iq % 20 == 0 && ifc % 10 == 0) {
                double s8_64 = ss_vdsp(c64, 1.0f, 8, 0);
                if (fabs(s8_64 - 1.01366052) < 0.001) {
                    double s4_64 = ss_vdsp(c64, 1.0f, 4, 0);
                    double err = fabs(s4_64-1.00401329) + fabs(s8_64-1.01366052);
                    if (err < best_f64) {
                        best_f64 = err;
                        printf("F64 err=%.7f | fc=%.2f Q=%.4f | bs4=%.7f bs8=%.7f\n", err, fc, Q, s4_64, s8_64);
                    }
                }
            }
        }
    }
    return 0;
}
