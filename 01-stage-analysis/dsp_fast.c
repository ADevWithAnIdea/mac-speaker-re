#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// Direct Form II Transposed biquad filter (in-place or out-of-place)
void biquad_run(const double *in, double *out, int n,
                double b0, double b1, double b2, double a1, double a2) {
    double z1 = 0.0, z2 = 0.0;
    for (int i = 0; i < n; i++) {
        double x = in[i];
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        out[i] = y;
    }
}

// Time-varying RBJ peaking biquad driven by per-sample gain_db[i]
void dyn_peaking_run(const double *inL, const double *inR,
                     double *outL, double *outR,
                     const double *gain_db, int n,
                     double f0, double Q, double sr) {
    double w0 = 2.0 * M_PI * f0 / sr;
    double sw = sin(w0);
    double cw = cos(w0);
    double alpha = sw / (2.0 * Q);
    double z1L = 0.0, z2L = 0.0, z1R = 0.0, z2R = 0.0;
    for (int i = 0; i < n; i++) {
        double A = pow(10.0, gain_db[i] * 0.025); // 10^(g/40)
        double a0 = 1.0 + alpha / A;
        double inv_a0 = 1.0 / a0;
        double b0 = (1.0 + alpha * A) * inv_a0;
        double b1 = (-2.0 * cw) * inv_a0;
        double b2 = (1.0 - alpha * A) * inv_a0;
        double a1 = b1;
        double a2 = (1.0 - alpha / A) * inv_a0;

        double xL = inL[i];
        double yL = b0 * xL + z1L;
        z1L = b1 * xL - a1 * yL + z2L;
        z2L = b2 * xL - a2 * yL;
        outL[i] = yL;

        double xR = inR[i];
        double yR = b0 * xR + z1R;
        z1R = b1 * xR - a1 * yR + z2R;
        z2R = b2 * xR - a2 * yR;
        outR[i] = yR;
    }
}

// Stereo-linked attack/release RMS envelope follower (returns dBFS per sample)
void env_rms_ar_db(const double *xL, const double *xR, double *env_db, int n,
                   double atk_ms, double rel_ms, double sr, double init_sq) {
    double ca = (atk_ms > 1e-4) ? exp(-1.0 / (atk_ms * 0.001 * sr)) : 0.0;
    double cr = (rel_ms > 1e-4) ? exp(-1.0 / (rel_ms * 0.001 * sr)) : 0.0;
    double s = init_sq;
    for (int i = 0; i < n; i++) {
        double p = 0.5 * (xL[i] * xL[i] + xR[i] * xR[i]);
        double c = (p > s) ? ca : cr;
        s = c * s + (1.0 - c) * p;
        env_db[i] = 10.0 * log10(s + 1e-18);
    }
}

// Time-varying RBJ low-shelf biquad driven by per-sample gain_db[i] (for Tone2 Slot 8 type=17)
void dyn_lowshelf_run(const double *inL, const double *inR,
                      double *outL, double *outR,
                      const double *gain_db, int n,
                      double f0, double Q, double sr) {
    double w0 = 2.0 * M_PI * f0 / sr;
    double sw = sin(w0);
    double cw = cos(w0);
    double alpha = sw / (2.0 * Q);
    double z1L = 0.0, z2L = 0.0, z1R = 0.0, z2R = 0.0;
    for (int i = 0; i < n; i++) {
        double A = pow(10.0, gain_db[i] * 0.025);
        double sqA = 2.0 * sqrt(A) * alpha;
        double a0 = (A + 1.0) + (A - 1.0) * cw + sqA;
        double inv_a0 = 1.0 / a0;
        double b0 = A * ((A + 1.0) - (A - 1.0) * cw + sqA) * inv_a0;
        double b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw) * inv_a0;
        double b2 = A * ((A + 1.0) - (A - 1.0) * cw - sqA) * inv_a0;
        double a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw) * inv_a0;
        double a2 = ((A + 1.0) + (A - 1.0) * cw - sqA) * inv_a0;

        double xL = inL[i];
        double yL = b0 * xL + z1L;
        z1L = b1 * xL - a1 * yL + z2L;
        z2L = b2 * xL - a2 * yL;
        outL[i] = yL;

        double xR = inR[i];
        double yR = b0 * xR + z1R;
        z1R = b1 * xR - a1 * yR + z2R;
        z2R = b2 * xR - a2 * yR;
        outR[i] = yR;
    }
}

// Norm loudness normalizer gain computer (dual-speed loudness integrator + gated hold)
void norm_gain_db(const double *hpL, const double *hpR, double *gain_out_db, int n,
                  double sr,
                  const double *lut_in_db, const double *lut_gain_db, int lut_len) {
    // Expected loudness after reset = -18 dBFS; starts at +3.54 dB
    // Calibrated strictly from Norm_steady_curve & Norm step_transients probes
    double c_fast = exp(-1.0 / (0.040 * sr));
    double c_slow_up = exp(-1.0 / (0.45 * sr));
    double c_slow_dn = exp(-1.0 / (2.50 * sr));
    double c_smooth_atk = exp(-1.0 / (0.030 * sr));
    double c_smooth_rel = exp(-1.0 / (0.40 * sr));

    double p_fast = pow(10.0, -18.0 / 10.0);
    double L_est = -22.5; // LUT(-22.5) ~= +3.54 dB at startup
    double g_cur = 3.54;

    for (int i = 0; i < n; i++) {
        double p = 0.5 * (hpL[i] * hpL[i] + hpR[i] * hpR[i]);
        p_fast = c_fast * p_fast + (1.0 - c_fast) * p;
        double L_inst = 10.0 * log10(p_fast + 1e-18);

        // Loudness gate: hold when instantaneous level drops far below current estimate
        if (L_inst > L_est) {
            L_est = c_slow_up * L_est + (1.0 - c_slow_up) * L_inst;
        } else if (L_inst > -60.0 && (L_inst > L_est - 20.0)) {
            L_est = c_slow_dn * L_est + (1.0 - c_slow_dn) * L_inst;
        }

        // Piecewise-linear LUT lookup for steady-state target gain(L_est)
        double g_tgt;
        if (L_est <= lut_in_db[0]) {
            g_tgt = lut_gain_db[0];
        } else if (L_est >= lut_in_db[lut_len - 1]) {
            double slope = (lut_gain_db[lut_len - 1] - lut_gain_db[lut_len - 2]) /
                           (lut_in_db[lut_len - 1] - lut_in_db[lut_len - 2]);
            g_tgt = lut_gain_db[lut_len - 1] + slope * (L_est - lut_in_db[lut_len - 1]);
        } else {
            g_tgt = lut_gain_db[0];
            for (int k = 0; k < lut_len - 1; k++) {
                if (L_est >= lut_in_db[k] && L_est <= lut_in_db[k + 1]) {
                    double t = (L_est - lut_in_db[k]) / (lut_in_db[k + 1] - lut_in_db[k]);
                    g_tgt = lut_gain_db[k] + t * (lut_gain_db[k + 1] - lut_gain_db[k]);
                    break;
                }
            }
        }
        if (g_tgt > 8.0) g_tgt = 8.0;
        if (g_tgt < -10.0) g_tgt = -10.0;

        double cs = (g_tgt < g_cur) ? c_smooth_atk : c_smooth_rel;
        g_cur = cs * g_cur + (1.0 - cs) * g_tgt;
        gain_out_db[i] = g_cur;
    }
}

// Lookahead stereo-linked peak limiter (ControlFreakLF / HF)
void lookahead_limiter_run(const double *inL, const double *inR,
                           double *outL, double *outR, int n,
                           int lookahead, double thresh_lin,
                           double rel_ms, double sr) {
    // Sliding-window maximum over lookahead samples, smoothed with lookahead attack & fast release
    double *pk = (double *)calloc((size_t)n, sizeof(double));
    for (int i = 0; i < n; i++) {
        double a = fabs(inL[i]);
        double b = fabs(inR[i]);
        pk[i] = (a > b) ? a : b;
    }
    double *g_req = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        double m = pk[i];
        int end = i + lookahead;
        if (end > n) end = n;
        for (int j = i + 1; j < end; j++) {
            if (pk[j] > m) m = pk[j];
        }
        g_req[i] = (m > thresh_lin) ? (thresh_lin / m) : 1.0;
    }
    // Smooth gain with attack ~ lookahead/2 and release = rel_ms
    double ca = exp(-1.0 / (0.35 * (double)lookahead));
    double cr = exp(-1.0 / (rel_ms * 0.001 * sr));
    double g = 1.0;
    for (int i = 0; i < n; i++) {
        double gt = g_req[i];
        if (gt < g) {
            g = ca * g + (1.0 - ca) * gt;
            if (gt < g) {
                // Hard-enforce peak safety on the delayed sample
                int src = i - lookahead;
                if (src >= 0 && pk[src] * g > thresh_lin) {
                    g = thresh_lin / pk[src];
                }
            }
        } else {
            g = cr * g + (1.0 - cr) * gt;
        }
        int src = i - lookahead;
        if (src >= 0) {
            outL[i] = inL[src] * g;
            outR[i] = inR[src] * g;
        } else {
            outL[i] = 0.0;
            outR[i] = 0.0;
        }
    }
    free(pk);
    free(g_req);
}
