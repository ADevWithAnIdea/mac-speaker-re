#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const double PId = 3.14159265358979323846;

/* Measure steady-state output of native 1-ch 1-sec vDSP_biquadm (AND 2-ch vDSP_biquadm!) at bs = 1, 4, 8 */
static double ss_biquadm(const double c[5], float val, int bs) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float *in = malloc(bs * sizeof(float)), *out = malloc(bs * sizeof(float));
    for (int i = 0; i < bs; i++) in[i] = val;
    const float *ins[1] = {in};
    float *outs[1] = {out};
    int nblk = 24576 / bs;
    double acc = 0.0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk * 2) / 3) {
            for (int i = 0; i < bs; i++) acc += out[i];
            cnt += bs;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    free(in); free(out);
    return acc / cnt;
}

static void make_lp2(double fc, double Q, double fs, int mode, double c[5]) {
    if (mode == 0) { /* bilinear f64 */
        double K = tan(PId * fc / fs), d = 1.0 + K/Q + K*K;
        c[0] = (K*K)/d; c[1] = 2.0*c[0]; c[2] = c[0];
        c[3] = 2.0*(K*K - 1.0)/d; c[4] = (1.0 - K/Q + K*K)/d;
    } else if (mode == 1) { /* bilinear f32 -> f64 */
        float K = tanf((float)PId * (float)fc / (float)fs), d = 1.0f + K/(float)Q + K*K;
        float b0 = (K*K)/d;
        c[0] = b0; c[1] = 2.0f*b0; c[2] = b0;
        c[3] = 2.0f*(K*K - 1.0f)/d; c[4] = (1.0f - K/(float)Q + K*K)/d;
    } else if (mode == 2) { /* RBJ f64 */
        double w = 2.0*PId*fc/fs, cw = cos(w), sw = sin(w), al = sw/(2.0*Q), a0 = 1.0 + al;
        c[0] = (1.0 - cw)*0.5/a0; c[1] = (1.0 - cw)/a0; c[2] = c[0];
        c[3] = (-2.0*cw)/a0; c[4] = (1.0 - al)/a0;
    } else if (mode == 3) { /* RBJ f32 -> f64 */
        float w = 2.0f*(float)PId*(float)fc/(float)fs, cw = cosf(w), sw = sinf(w), al = sw/(2.0f*(float)Q), a0 = 1.0f + al;
        float b0 = (1.0f - cw)*0.5f/a0;
        c[0] = b0; c[1] = (1.0f - cw)/a0; c[2] = b0;
        c[3] = (-2.0f*cw)/a0; c[4] = (1.0f - al)/a0;
    } else if (mode == 4) { /* Proakis/Mitra Butterworth (Q=1/sqrt(2)) f32 -> f64 */
        float w = (float)(2.0*PId*fc/fs), cc = cosf(w), ss = sinf(w);
        float sv = sinf((float)PId * 0.25f), d = sv * ss;
        float beta = 0.5f * ((1.0f - d)/(1.0f + d)), gamma = (0.5f + beta) * cc;
        float a1 = -2.0f * gamma, a2 = 2.0f * beta, b0 = ((1.0f + a2) + a1) * 0.25f;
        c[0] = b0; c[1] = 2.0f*b0; c[2] = b0; c[3] = a1; c[4] = a2;
    } else if (mode == 5) { /* bilinear f64 quantized to f32 */
        double K = tan(PId * fc / fs), d = 1.0 + K/Q + K*K;
        c[0] = (float)((K*K)/d); c[1] = (float)(2.0*(K*K)/d); c[2] = c[0];
        c[3] = (float)(2.0*(K*K - 1.0)/d); c[4] = (float)((1.0 - K/Q + K*K)/d);
    }
}

int main(void) {
    const double fs = 48000.0;
    const double t4_1 = 1.00401386, t8_1 = 1.01366058, t4_g = 1.50144047, t8_g = 1.50478159;

    /* 1. First verify whether vDSP_biquadm (1 ch, 1 sec) changes between bs=1, 4, 8! */
    printf("=== Sanity check: vDSP_biquadm (1 ch, 1 sec) at fc=20.0 Hz ===\n");
    double test_qs[] = {0.5, 0.5773502691896258, 0.642, 0.65, 0.651, 0.654, 0.7071067811865476};
    for (int qi = 0; qi < 7; qi++) {
        for (int m = 0; m < 6; m++) {
            if (m == 4 && qi != 6) continue;
            double c[5]; make_lp2(20.0, test_qs[qi], fs, m, c);
            double s1 = ss_biquadm(c, 1.0f, 1);
            double s4 = ss_biquadm(c, 1.0f, 4);
            double s8 = ss_biquadm(c, 1.0f, 8);
            if (qi == 3 || qi == 4 || qi == 6 || fabs(s8 - t8_1) < 0.005) {
                printf("  Q=%.4f m=%d: bs1=%.7f bs4=%.7f bs8=%.7f\n", test_qs[qi], m, s1, s4, s8);
            }
        }
    }

    /* 2. Sweep clean analytical (fc, Q) across fc=15..25 step 0.5, Q={0.5, 1/sqrt(3), 0.6..0.75} and modes 0..5! */
    printf("\n=== Sweep clean (fc, Q) with native vDSP_biquadm ===\n");
    double best = 1e9;
    for (int ifc = 30; ifc <= 50; ifc++) {
        double fc = ifc * 0.5;
        double qlist[] = {0.5, 0.5773502691896258, 0.60, 0.625, 0.64, 0.642, 0.645, 0.65, 0.651, 0.654, 0.66, 0.6666666667, 0.68, 0.70, 0.7071067811865476, 0.75};
        for (int qi = 0; qi < 16; qi++) {
            double Q = qlist[qi];
            for (int m = 0; m < 6; m++) {
                if (m == 4 && qi != 14) continue;
                double c[5]; make_lp2(fc, Q, fs, m, c);
                double s8_1 = ss_biquadm(c, 1.0f, 8);
                if (fabs(s8_1 - t8_1) > 0.002) continue;
                double s4_1 = ss_biquadm(c, 1.0f, 4);
                double s8_g = ss_biquadm(c, 1.49109988f, 8);
                double s4_g = ss_biquadm(c, 1.49109988f, 4);
                double err = fabs(s4_1-t4_1) + fabs(s8_1-t8_1) + fabs(s4_g-t4_g) + fabs(s8_g-t8_g);
                if (err < best || err < 0.003) {
                    if (err < best) best = err;
                    printf("  MATCH err=%.6f | fc=%5.1f Q=%.6f m=%d | 1.0:(%.7f,%.7f) 1.491:(%.7f,%.7f)\n",
                           err, fc, Q, m, s4_1, s8_1, s4_g, s8_g);
                }
            }
        }
    }
    return 0;
}
