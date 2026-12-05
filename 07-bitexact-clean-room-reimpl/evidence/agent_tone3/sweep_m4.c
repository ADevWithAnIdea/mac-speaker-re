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

// smooth_where: 0=on gain_lin, 1=on g_db, 2=on env (before dB), 3=on target_lin with 1-blk delay, 4=on g_db with 1-blk delay
// ar_mode: 0=exp(-dt/tau) on linear RMS, 1=exp(-dt/tau) on RMS^2 (power!), 2=exp(-dt/tau) on dB!
double eval_m4(const float *hpL, const float *hpR, const float *ref2, size_t n_frames,
               double fc, double Q_lp, double cal_db, double kw_lo, double kw_hi, double g_off,
               double att_scale, double rel_scale, int smooth_where, int ar_mode, int bp_mode,
               float *max_abs_out) {
    double fs = 48000.0, f0 = 574.7650146484375, Q = 1.6, g_max = -6.0, R = 2.0, T = -25.7483;
    Bq bp_sc, bp_L, bp_R, lpf;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    make_lp2(&lpf, fc, Q_lp, fs);

    // Initialize LP2 steady state!
    double init_val = (smooth_where == 0 || smooth_where == 3) ? pow(10.0, g_off / 20.0) :
                      (smooth_where == 1 || smooth_where == 4) ? g_off : 0.0;
    // For TDF-II with DC gain = 1: steady state for constant x0 is y = x0, z2 = (b2 - a2)*x0, z1 = (1 - b0)*x0
    lpf.z1 = (1.0 - lpf.b0) * init_val;
    lpf.z2 = (lpf.b2 - lpf.a2) * init_val;

    int blk_sz = 512;
    double dt = (double)blk_sz / fs;
    double a_att = exp(-dt / (0.100 * att_scale));
    double a_rel = exp(-dt / (0.200 * rel_scale));
    double env = (ar_mode == 2) ? -200.0 : 0.0;
    double slope = 1.0 - 1.0 / R;
    double max_cut = fabs(g_max);
    double prev_target = init_val;

    double sig_e = 0.0, err_e = 0.0, mx = 0.0;
    for (size_t pos = 0; pos < n_frames; pos += (size_t)blk_sz) {
        size_t m = (pos + (size_t)blk_sz <= n_frames) ? (size_t)blk_sz : (n_frames - pos);
        double acc = 0.0;
        for (size_t k = 0; k < m; k++) {
            double sc = bq_step(&bp_sc, (double)hpL[pos+k] + (double)hpR[pos+k]);
            acc += sc * sc;
        }
        double pwr = acc / (double)m;
        double rms = sqrt(pwr);

        double lvl_db;
        if (ar_mode == 0) {
            if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
            else           env = a_rel * env + (1.0 - a_rel) * rms;
            lvl_db = 20.0 * log10(env + 1e-30) + cal_db;
        } else if (ar_mode == 1) {
            if (pwr > env) env = a_att * env + (1.0 - a_att) * pwr;
            else           env = a_rel * env + (1.0 - a_rel) * pwr;
            lvl_db = 10.0 * log10(env + 1e-30) + cal_db;
        } else {
            double d = 20.0 * log10(rms + 1e-30) + cal_db;
            if (d > env) env = a_att * env + (1.0 - a_att) * d;
            else         env = a_rel * env + (1.0 - a_rel) * d;
            lvl_db = env;
        }

        double cut = slope * soft_knee(lvl_db - T, kw_lo);
        double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
        double g_db = -clamped + g_off;
        double target_lin = pow(10.0, g_db / 20.0);

        double use_t = (smooth_where == 3) ? prev_target :
                       (smooth_where == 4) ? prev_target :
                       (smooth_where == 1) ? g_db : target_lin;
        prev_target = (smooth_where == 4) ? g_db : target_lin;

        for (size_t k = 0; k < m; k++) {
            double gl;
            if (smooth_where == 0 || smooth_where == 3) {
                gl = bq_step(&lpf, use_t);
            } else if (smooth_where == 1 || smooth_where == 4) {
                double gd = bq_step(&lpf, use_t);
                gl = pow(10.0, gd / 20.0);
            } else {
                double e_s = bq_step(&lpf, env);
                if (e_s < 0.0) e_s = 0.0;
                double ld = 20.0 * log10(e_s + 1e-30) + cal_db;
                double c_ = slope * soft_knee(ld - T, kw_lo);
                double cl_ = max_cut - soft_knee(max_cut - c_, kw_hi);
                gl = pow(10.0, (-cl_ + g_off) / 20.0);
            }
            double xL = hpL[pos+k], xR = hpR[pos+k];
            float yL = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
            float yR = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            if (pos + k >= 2048) {
                double rL = ref2[2*(pos+k)], rR = ref2[2*(pos+k)+1];
                double eL = yL - rL, eR = yR - rR;
                sig_e += rL*rL + rR*rR;
                err_e += eL*eL + eR*eR;
                if (fabs(eL) > mx) mx = fabs(eL);
                if (fabs(eR) > mx) mx = fabs(eR);
            }
        }
    }
    *max_abs_out = (float)mx;
    return 10.0 * log10(sig_e / (err_e + 1e-30));
}
