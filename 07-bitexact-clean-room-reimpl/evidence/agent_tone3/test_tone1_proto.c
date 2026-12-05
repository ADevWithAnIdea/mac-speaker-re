#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double PId = 3.14159265358979323846;

typedef struct {
    double b0, b1, b2, a1, a2;
    double z1, z2;
} Bq;

static inline double bq_step(Bq *f, double x) {
    double y = f->b0 * x + f->z1;
    f->z1 = f->b1 * x - f->a1 * y + f->z2;
    f->z2 = f->b2 * x - f->a2 * y;
    return y;
}

static void make_bp(Bq *f, double f0, double Q, double fs) {
    // Standard bilinear 2nd-order constant-0dB-peak bandpass:
    // H(s) = (s*w0/Q) / (s^2 + s*w0/Q + w0^2)
    double K = tan(PId * f0 / fs);
    double d = 1.0 + K / Q + K * K;
    f->b0 = (K / Q) / d;
    f->b1 = 0.0;
    f->b2 = -(K / Q) / d;
    f->a1 = 2.0 * (K * K - 1.0) / d;
    f->a2 = (1.0 - K / Q + K * K) / d;
    f->z1 = f->z2 = 0.0;
}

static void make_lp2(Bq *f, double fc, double fs) {
    double K = tan(PId * fc / fs);
    double c = sqrt(2.0);
    double d = 1.0 + c * K + K * K;
    f->b0 = (K * K) / d;
    f->b1 = 2.0 * f->b0;
    f->b2 = f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d;
    f->a2 = (1.0 - c * K + K * K) / d;
    f->z1 = f->z2 = 0.0;
}

static double soft_knee(double u, double W) {
    if (W <= 0.0) return u > 0.0 ? u : 0.0;
    if (u <= -0.5 * W) return 0.0;
    if (u >=  0.5 * W) return u;
    double t = u + 0.5 * W;
    return (t * t) / (2.0 * W);
}

// Test Tone1 prototype with configurable detector/smoother params!
void run_tone1_proto(const float *in2, float *out2, size_t n_frames,
                     double fc_lpf, double att_ms, double rel_ms,
                     double cal_db, double knee_w, double g_off_db,
                     int det_mode, int ar_rate) {
    double fs = 48000.0;
    // 1. Slot 0: HP3 @ 90 Hz via 2-ch vDSP_biquadm
    double K = tan(PId * 90.0 / fs);
    double d2 = 1.0 + K + K * K, d1 = 1.0 + K;
    float a1_2 = (float)(2.0 * (K * K - 1.0) / d2);
    float a2_2 = (float)((1.0 - K + K * K) / d2);
    float b0_2 = ((1.0f + a2_2) - a1_2) * 0.25f;
    float a1_1 = (float)((K - 1.0) / d1);
    float b0_1 = (1.0f - a1_1) * 0.5f;
    double c2[20];
    for (int ch = 0; ch < 2; ch++) {
        c2[0 + ch*5 + 0] = b0_2; c2[0 + ch*5 + 1] = -2.0f*b0_2; c2[0 + ch*5 + 2] = b0_2; c2[0 + ch*5 + 3] = a1_2; c2[0 + ch*5 + 4] = a2_2;
        c2[10+ ch*5 + 0] = b0_1; c2[10+ ch*5 + 1] = -b0_1;      c2[10+ ch*5 + 2] = 0.0;  c2[10+ ch*5 + 3] = a1_1; c2[10+ ch*5 + 4] = 0.0;
    }
    float *inL = (float*)malloc(n_frames * sizeof(float));
    float *inR = (float*)malloc(n_frames * sizeof(float));
    float *hpL = (float*)malloc(n_frames * sizeof(float));
    float *hpR = (float*)malloc(n_frames * sizeof(float));
    for (size_t i = 0; i < n_frames; i++) { inL[i] = in2[2*i]; inR[i] = in2[2*i+1]; }

    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c2, 2, 2);
    const float *ins[2] = {inL, inR};
    float *outs[2] = {hpL, hpR};
    vDSP_biquadm(s, ins, 1, outs, 1, n_frames);
    vDSP_biquadm_DestroySetup(s);

    // 2. Slot 1: Dynamic Peaking (type=15): f0=574.7650146484375, Q=1.6, g=-6.0, R=2.0, T=-25.7483
    double f0 = 574.7650146484375, Q = 1.6, g_max = -6.0, R = 2.0, T = -25.7483;
    Bq bp_sc, bp_L, bp_R, lpf;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    make_lp2(&lpf, fc_lpf, fs);

    double dt = (ar_rate > 0) ? ((double)ar_rate / fs) : (1.0 / fs);
    double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
    double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;
    double env = 0.0;
    double gain_lin = pow(10.0, g_off_db / 20.0);

    for (size_t i = 0; i < n_frames; i++) {
        double xL = hpL[i], xR = hpR[i];
        double sc = bq_step(&bp_sc, xL + xR);
        double det_in = (det_mode == 0) ? fabs(sc) : (sc * sc);
        double lpf_out = bq_step(&lpf, det_in);
        if (lpf_out < 0.0) lpf_out = 0.0;

        if (ar_rate <= 1 || (i % (size_t)ar_rate == 0)) {
            if (lpf_out > env) env = a_att * env + (1.0 - a_att) * lpf_out;
            else               env = a_rel * env + (1.0 - a_rel) * lpf_out;

            double lvl_db = (det_mode == 0)
                ? (20.0 * log10(env + 1e-30) + cal_db)
                : (10.0 * log10(env + 1e-30) + cal_db);
            double slope = 1.0 - 1.0 / R;
            double cut = slope * soft_knee(lvl_db - T, knee_w);
            // Soft clamp at |g_max| = 6.0
            double max_cut = fabs(g_max);
            double clamped = max_cut - soft_knee(max_cut - cut, knee_w * slope);
            double g_db = -clamped + g_off_db;
            gain_lin = pow(10.0, g_db / 20.0);
        }

        double yL = xL + (gain_lin - 1.0) * bq_step(&bp_L, xL);
        double yR = xR + (gain_lin - 1.0) * bq_step(&bp_R, xR);
        out2[2*i]   = (float)yL;
        out2[2*i+1] = (float)yR;
    }

    free(inL); free(inR); free(hpL); free(hpR);
}
