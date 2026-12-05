#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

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

static void check_cand(const char *label, const double c[5]) {
    const float gs[11] = {1.0f, 0.9440609f, 0.8912509f, 0.7943282f, 0.7079458f, 0.6683439f, 0.6456542f, 0.6309573f, 0.6165950f, 0.5623413f, 0.5011872f};
    const double t8[11]= {1.0136600, 0.9527703, 0.9048570, 0.8053578, 0.7140024, 0.6735521, 0.6400880, 0.6329065, 0.6269387, 0.5671400, 0.5079982};
    const double t4[11]= {1.0040147, 0.9475221, 0.8937997, 0.7968073, 0.7101536, 0.6697950, 0.6476761, 0.6327396, 0.6188187, 0.5641183, 0.5029977};
    const double t1[11]= {1.0000000, 0.9473775, 0.9035587, 0.8070060, 0.7106761, 0.6666790, 0.6578901, 0.6315973, 0.6228009, 0.5613893, 0.5019873};

    int s_ulp = (int)llround((1.0 + (double)(float)c[3] + (double)(float)c[4]) * ldexp(1.0, 24));
    double y4 = ss_vdsp(c, 1.0f, 4, 1, 16384);
    double y8 = ss_vdsp(c, 1.0f, 8, 1, 16384);
    double d6 = ss_vdsp(c, gs[6], 8, 1, 16384);
    double e8 = 0, e4 = 0, e1 = 0;
    for (int k = 0; k < 11; k++) {
        e8 += fabs(ss_vdsp(c, gs[k], 8, 1, 16384) - t8[k]);
        e4 += fabs(ss_vdsp(c, gs[k], 4, 1, 16384) - t4[k]);
        e1 += fabs(ss_vdsp(c, gs[k], 1, 1, 16384) - t1[k]);
    }
    if (e8 < 0.03 || s_ulp == 114) {
        printf("%-30s | sum=%3d | bs4=%.7f bs8=%.7f d6=%.7f | e8=%.6f e4=%.6f e1=%.6f\n",
               label, s_ulp, y4, y8, d6, e8, e4, e1);
    }
}

int main(void) {
    /* Test ALL clean analytical LP2 formulas in BOTH float32 AND float64 across standard Qs and fc = 15..25 Hz! */
    float fs = 48000.0f;
    double Qs[] = {0.5, 0.5773502691896257, 0.6, 0.642, 0.65, 0.651, 0.6666666667, 0.7071067811865476, 0.75, 0.8, 1.0};
    double fcs[] = {15.0, 16.0, 18.0, 19.0, 19.9, 20.0, 20.1, 21.0, 22.0, 24.0, 25.0};
    char buf[64];

    for (int ifc = 0; ifc < 11; ifc++) {
        for (int iq = 0; iq < 11; iq++) {
            float fc = (float)fcs[ifc], Q = (float)Qs[iq];
            /* 1. RBJ float32 */
            {
                float w0 = 2.0f * (float)M_PI * fc / fs;
                float cs = cosf(w0), sn = sinf(w0);
                float alpha = sn / (2.0f * Q);
                float a0 = 1.0f + alpha;
                float b0 = ((1.0f - cs) * 0.5f) / a0;
                float b1 = (1.0f - cs) / a0;
                float b2 = b0;
                float a1 = (-2.0f * cs) / a0;
                float a2 = (1.0f - alpha) / a0;
                double c[5] = {b0, b1, b2, a1, a2};
                snprintf(buf, 64, "RBJ_f32 fc=%.1f Q=%.4f", fc, Q);
                check_cand(buf, c);
            }
            /* 2. Bilinear float32 */
            {
                float K = tanf((float)M_PI * fc / fs);
                float d = 1.0f + K / Q + K * K;
                float b0 = (K * K) / d;
                float b1 = 2.0f * b0;
                float b2 = b0;
                float a1 = 2.0f * (K * K - 1.0f) / d;
                float a2 = (1.0f - K / Q + K * K) / d;
                double c[5] = {b0, b1, b2, a1, a2};
                snprintf(buf, 64, "BIL_f32 fc=%.1f Q=%.4f", fc, Q);
                check_cand(buf, c);
            }
            /* 3. Bilinear float64 -> passed as double */
            {
                double K = tan(M_PI * fcs[ifc] / 48000.0);
                double d = 1.0 + K / Qs[iq] + K * K;
                double c[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Qs[iq]+K*K)/d};
                snprintf(buf, 64, "BIL_f64 fc=%.1f Q=%.4f", fcs[ifc], Qs[iq]);
                check_cand(buf, c);
            }
            /* 4. RBJ float64 -> passed as double */
            {
                double w0 = 2.0 * M_PI * fcs[ifc] / 48000.0;
                double cs = cos(w0), sn = sin(w0), alpha = sn / (2.0 * Qs[iq]), a0 = 1.0 + alpha;
                double c[5] = {(1-cs)/(2*a0), (1-cs)/a0, (1-cs)/(2*a0), -2*cs/a0, (1-alpha)/a0};
                snprintf(buf, 64, "RBJ_f64 fc=%.1f Q=%.4f", fcs[ifc], Qs[iq]);
                check_cand(buf, c);
            }
            /* 5. Bilinear f64 -> cast to f32 -> passed to vDSP */
            {
                double K = tan(M_PI * fcs[ifc] / 48000.0);
                double d = 1.0 + K / Qs[iq] + K * K;
                double c[5] = {(float)(K*K/d), (float)(2*K*K/d), (float)(K*K/d), (float)(2*(K*K-1)/d), (float)((1-K/Qs[iq]+K*K)/d)};
                snprintf(buf, 64, "BIL_f64_32 fc=%.1f Q=%.4f", fcs[ifc], Qs[iq]);
                check_cand(buf, c);
            }
        }
    }
    /* 6. Also check Apple's Tone3 Butterworth LP2 design (design_butterworth(fc, 2, 0, fs)) at fc = 15..25 Hz! */
    /* Wait: design_butterworth IS BIL_f64 with Q = 1/sqrt(2), plus check Tone3's exact f32/f64 rounding! */
    /* 7. Also check 2x cascaded 1-pole exponential smoother: (1-a)^2 / (1 - a z^-1)^2! */
    for (int it = 50; it <= 150; it++) {
        double tau = it * 0.0001; /* 5..15 ms */
        double a = exp(-1.0 / (tau * 48000.0));
        double b0 = (1-a)*(1-a);
        /* (1-a)^2 * 0.25*(1+z^-1)^2 vs (1-a)^2 */
        double c1[5] = {0.25*b0, 0.5*b0, 0.25*b0, -2*a, a*a};
        int s1 = (int)llround((1.0 + (double)(float)c1[3] + (double)(float)c1[4]) * ldexp(1.0, 24));
        if (s1 == 114) {
            snprintf(buf, 64, "EXP2_f64 tau=%.2fms", tau*1000);
            check_cand(buf, c1);
        }
        float af = (float)a, b0f = (1-af)*(1-af);
        double c2[5] = {0.25f*b0f, 0.5f*b0f, 0.25f*b0f, -2.0f*af, af*af};
        int s2 = (int)llround((1.0 + (double)(float)c2[3] + (double)(float)c2[4]) * ldexp(1.0, 24));
        if (s2 == 114) {
            snprintf(buf, 64, "EXP2_f32 tau=%.2fms", tau*1000);
            check_cand(buf, c2);
        }
    }
    return 0;
}
