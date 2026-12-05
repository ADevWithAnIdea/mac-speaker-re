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
static void make_bp(Bq *f, double f0, double Q, double fs) {
    double K = tan(PId * f0 / fs), d = 1.0 + K / Q + K * K;
    f->b0 = (K / Q) / d; f->b1 = 0.0; f->b2 = -f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d; f->a2 = (1.0 - K / Q + K * K) / d;
    f->z1 = f->z2 = 0.0;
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

// Test noAR: per-8-sample RMS (or per-sample x^2 -> LP2) -> dB -> gain -> LP2(fc)!
double eval_noar(const float *hpL, const float *hpR, const float *ref2, size_t n_frames,
                 int mode, double fc_env, double fc_g, double kw_lo, double kw_hi, double g_off, float *mx_out) {
    double fs = 48000.0, f0 = 574.7650146484375, Q = 1.6, g_max = -6.0, R = 2.0, T = -25.7483;
    Bq bp_sc, bp_L, bp_R, lp_env, lp_g;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    make_lp2(&lp_env, fc_env, 0.7071067811865476, fs);
    make_lp2(&lp_g,   fc_g,   0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * g_off;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * g_off;

    double slope = 1.0 - 1.0 / R, max_cut = fabs(g_max);
    double sig_e = 0.0, err_e = 0.0, mx = 0.0;

    if (mode == 0) {
        // sc^2 -> LP2(fc_env) -> sqrt -> dB -> gain -> (optional LP2(fc_g)) -> parallel BP
        for (size_t i = 0; i < n_frames; i++) {
            double xL = hpL[i], xR = hpR[i];
            double sc = bq_step(&bp_sc, xL + xR);
            double p = bq_step(&lp_env, sc * sc);
            if (p < 0.0) p = 0.0;
            double lvl_db = 10.0 * log10(p + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - T, kw_lo);
            double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
            double g_db = -clamped + g_off;
            double gd = (fc_g > 0.0) ? bq_step(&lp_g, g_db) : g_db;
            double gl = pow(10.0, gd / 20.0);
            float yL = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
            float yR = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            if (i >= 2048) {
                double eL = yL - ref2[2*i], eR = yR - ref2[2*i+1];
                sig_e += ref2[2*i]*ref2[2*i] + ref2[2*i+1]*ref2[2*i+1];
                err_e += eL*eL + eR*eR;
                if (fabs(eL) > mx) mx = fabs(eL);
                if (fabs(eR) > mx) mx = fabs(eR);
            }
        }
    } else {
        // 8-sample RMS -> dB -> gain -> LP2(fc_g)
        for (size_t pos = 0; pos < n_frames; pos += 8) {
            size_t m = (pos + 8 <= n_frames) ? 8 : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)hpL[pos+k] + (double)hpR[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            double e = (fc_env > 0.0) ? bq_step(&lp_env, rms) : rms;
            if (e < 0.0) e = 0.0;
            double lvl_db = 20.0 * log10(e + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - T, kw_lo);
            double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
            double g_db = -clamped + g_off;
            for (size_t k = 0; k < m; k++) {
                double gd = (fc_g > 0.0) ? bq_step(&lp_g, g_db) : g_db;
                double gl = pow(10.0, gd / 20.0);
                double xL = hpL[pos+k], xR = hpR[pos+k];
                float yL = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                float yR = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
                if (pos + k >= 2048) {
                    double eL = yL - ref2[2*(pos+k)], eR = yR - ref2[2*(pos+k)+1];
                    sig_e += ref2[2*(pos+k)]*ref2[2*(pos+k)] + ref2[2*(pos+k)+1]*ref2[2*(pos+k)+1];
                    err_e += eL*eL + eR*eR;
                    if (fabs(eL) > mx) mx = fabs(eL);
                    if (fabs(eR) > mx) mx = fabs(eR);
                }
            }
        }
    }
    *mx_out = (float)mx;
    return 10.0 * log10(sig_e / (err_e + 1e-30));
}
