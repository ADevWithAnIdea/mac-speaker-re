#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const double PId = 3.14159265358979323846;
typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static inline double bq_step(Bq *f, double x) {
    double y = f->b0 * x + f->z1;
    f->z1 = f->b1 * x - f->a1 * y + f->z2;
    f->z2 = f->b2 * x - f->a2 * y;
    return y;
}
static void make_lp2(Bq *f, double fc, double Q, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K / Q + K * K;
    f->b0 = (K * K) / d; f->b1 = 2.0 * f->b0; f->b2 = f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d; f->a2 = (1.0 - K / Q + K * K) / d;
    f->z1 = f->z2 = 0.0;
}
static double soft_knee(double u, double W) {
    if (W <= 0.0) return u > 0.0 ? u : 0.0;
    if (u <= -0.5 * W) return 0.0;
    if (u >=  0.5 * W) return u;
    double t = u + 0.5 * W;
    return (t * t) / (2.0 * W);
}

// Parallel 1st-order LP model for type=17:
//   y = x + (G_fast - 1) * LP1(f_p = 2*f0 / G_pole)(x)
// where G_fast is smoothed by LP2(18.5 Hz), and LP1 coeffs (b0=b1=Kp/(1+Kp), a1=(Kp-1)/(1+Kp))
// are smoothed by a 1-pole (or block-rate) smoother with tau_p_ms!
// p_mode: 0 = 1-pole per-sample on G_pole (dB), 1 = 1-pole per-sample on Kp,
//         2 = 1-pole per-block(512) on LP1 coeffs (simulating vDSP_biquadm_SetTargets!),
//         3 = 1-pole per-sample on LP1 coeffs (a1, b0) updated from target at block(512) rate!
double eval_s8_par(const float *in2, const float *ref2, size_t n_frames,
                   double f0, double g_max, double ratio, double thresh_db,
                   double det_tau, double fc_g, double tau_p_ms, int p_mode, float *mx_out) {
    double fs = 48000.0;
    Bq sc_lp, lp_g;
    make_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    double g_off = 0.05;
    double init_g = g_max + g_off;
    make_lp2(&lp_g, fc_g, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * init_g;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * init_g;

    double K = 2.0 * tan(PId * f0 / fs);
    double G_init = pow(10.0, init_g / 20.0);
    double Kp_init = K / G_init;
    double cur_b0 = Kp_init / (1.0 + Kp_init);
    double cur_a1 = (Kp_init - 1.0) / (1.0 + Kp_init);
    double cur_gp = init_g;
    double cur_Kp = Kp_init;

    double a_det = exp(-1.0 / (fs * det_tau * 1e-3));
    double a_p_samp = (tau_p_ms > 0.0) ? exp(-1.0 / (fs * tau_p_ms * 1e-3)) : 0.0;
    double a_p_blk  = (tau_p_ms > 0.0) ? exp(-512.0 / (fs * tau_p_ms * 1e-3)) : 0.0;

    double slope = 1.0 - 1.0 / ratio;
    double zL = 0.0, zR = 0.0, pwr = 0.0;
    double sig_e = 0.0, err_e = 0.0, mx = 0.0;
    double tgt_b0 = cur_b0, tgt_a1 = cur_a1;

    for (size_t i = 0; i < n_frames; i++) {
        double xL = in2[2*i], xR = in2[2*i+1];
        double sc = bq_step(&sc_lp, xL + xR);
        pwr = a_det * pwr + (1.0 - a_det) * (sc * sc);
        double lvl_db = 10.0 * log10(pwr + 1e-30) - 3.010299956639812;
        double boost = slope * soft_knee(thresh_db - lvl_db, 4.0);
        double clamped = g_max - soft_knee(g_max - boost, 2.0);
        double g_db = clamped + g_off;
        double gd = bq_step(&lp_g, g_db);
        double G_fast = pow(10.0, gd / 20.0);

        double b0, a1;
        if (p_mode == 0) {
            cur_gp = a_p_samp * cur_gp + (1.0 - a_p_samp) * gd;
            double Kp = K / pow(10.0, cur_gp / 20.0);
            b0 = Kp / (1.0 + Kp); a1 = (Kp - 1.0) / (1.0 + Kp);
        } else if (p_mode == 1) {
            double Kp_t = K / G_fast;
            cur_Kp = a_p_samp * cur_Kp + (1.0 - a_p_samp) * Kp_t;
            b0 = cur_Kp / (1.0 + cur_Kp); a1 = (cur_Kp - 1.0) / (1.0 + cur_Kp);
        } else if (p_mode == 2) {
            if ((i & 511) == 0) {
                double Kp_t = K / G_fast;
                tgt_b0 = Kp_t / (1.0 + Kp_t);
                tgt_a1 = (Kp_t - 1.0) / (1.0 + Kp_t);
                cur_b0 = a_p_blk * cur_b0 + (1.0 - a_p_blk) * tgt_b0;
                cur_a1 = a_p_blk * cur_a1 + (1.0 - a_p_blk) * tgt_a1;
            }
            b0 = cur_b0; a1 = cur_a1;
        } else { // p_mode == 3: SetTargets at block boundary, 1-pole smooth per sample!
            if ((i & 511) == 0) {
                double Kp_t = K / G_fast;
                tgt_b0 = Kp_t / (1.0 + Kp_t);
                tgt_a1 = (Kp_t - 1.0) / (1.0 + Kp_t);
            }
            cur_b0 = a_p_samp * cur_b0 + (1.0 - a_p_samp) * tgt_b0;
            cur_a1 = a_p_samp * cur_a1 + (1.0 - a_p_samp) * tgt_a1;
            b0 = cur_b0; a1 = cur_a1;
        }

        // Parallel 1st-order LP: lp_out = LP1(x); y = x + (G_fast - 1) * lp_out
        double lpL = b0 * xL + zL; zL = b0 * xL - a1 * lpL;
        double lpR = b0 * xR + zR; zR = b0 * xR - a1 * lpR;
        double yL = xL + (G_fast - 1.0) * lpL;
        double yR = xR + (G_fast - 1.0) * lpR;
        if (i >= 4096) {
            double eL = (float)yL - ref2[2*i], eR = (float)yR - ref2[2*i+1];
            sig_e += ref2[2*i]*ref2[2*i] + ref2[2*i+1]*ref2[2*i+1];
            err_e += eL*eL + eR*eR;
            if (fabs(eL) > mx) mx = fabs(eL);
            if (fabs(eR) > mx) mx = fabs(eR);
        }
    }
    *mx_out = (float)mx;
    return 10.0 * log10(sig_e / (err_e + 1e-30));
}
