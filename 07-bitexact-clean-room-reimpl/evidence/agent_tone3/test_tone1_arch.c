#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

// arch_mode:
//   0: |sc| -> LP2(fc, Q_lp) -> env_AR(att, rel) -> dB -> gain -> parallel BP
//   1: |sc| -> env_AR(att, rel) -> LP2(fc, Q_lp) -> dB -> gain -> parallel BP
//   2: |sc| -> LP2(fc, Q_lp) -> dB -> gain -> gain_dB_AR(att, rel) -> parallel BP
//   3: |sc| -> block_mean_abs(bs) -> env_AR(bs) -> dB -> gain -> LP2 -> parallel BP
//   4: |sc| -> block_rms(bs) -> env_AR(bs) -> dB -> gain -> parallel BP
//   5: |sc| -> env_AR(att, rel) (no LP2) -> dB -> gain -> parallel BP (with LP2 on gain_lin!)
//   6: |sc| -> LP2(fc, Q_lp) -> dB -> gain -> gain_lin_AR(att, rel) -> parallel BP
void run_arch(const float *hpL, const float *hpR, float *out2, size_t n_frames,
              int arch_mode, double fc, double Q_lp, double att_ms, double rel_ms,
              double cal_db, double knee_w, double g_off_db, int blk_sz) {
    double fs = 48000.0, f0 = 574.7650146484375, Q = 1.6, g_max = -6.0, R = 2.0, T = -25.7483;
    Bq bp_sc, bp_L, bp_R, lpf;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    make_lp2(&lpf, fc, Q_lp, fs);

    double dt = (arch_mode == 3 || arch_mode == 4) ? ((double)blk_sz / fs) : (1.0 / fs);
    double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
    double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;
    double env = 0.0;
    double g_state = 0.0; // dB cut (positive) or lin gain
    double gain_lin = pow(10.0, g_off_db / 20.0);
    double slope = 1.0 - 1.0 / R;
    double max_cut = fabs(g_max);

    if (arch_mode == 3 || arch_mode == 4) {
        // Block-rate detector
        for (size_t pos = 0; pos < n_frames; pos += (size_t)blk_sz) {
            size_t m = (pos + (size_t)blk_sz <= n_frames) ? (size_t)blk_sz : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)hpL[pos+k] + (double)hpR[pos+k]);
                acc += (arch_mode == 3) ? fabs(sc) : (sc * sc);
            }
            double det = (arch_mode == 3) ? (acc / (double)m) : sqrt(acc / (double)m);
            if (det > env) env = a_att * env + (1.0 - a_att) * det;
            else           env = a_rel * env + (1.0 - a_rel) * det;
            double lvl_db = 20.0 * log10(env + 1e-30) + cal_db;
            double cut = slope * soft_knee(lvl_db - T, knee_w);
            double clamped = max_cut - soft_knee(max_cut - cut, knee_w * slope);
            double target_lin = pow(10.0, (-clamped + g_off_db) / 20.0);
            for (size_t k = 0; k < m; k++) {
                double gl = (fc > 0.0) ? bq_step(&lpf, target_lin) : target_lin;
                double xL = hpL[pos+k], xR = hpR[pos+k];
                out2[2*(pos+k)]   = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                out2[2*(pos+k)+1] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            }
        }
        return;
    }

    for (size_t i = 0; i < n_frames; i++) {
        double xL = hpL[i], xR = hpR[i];
        double sc = fabs(bq_step(&bp_sc, xL + xR));
        double lvl_db = -200.0;
        if (arch_mode == 0) {
            double lo = bq_step(&lpf, sc); if (lo < 0) lo = 0;
            if (lo > env) env = a_att * env + (1.0 - a_att) * lo;
            else          env = a_rel * env + (1.0 - a_rel) * lo;
            lvl_db = 20.0 * log10(env + 1e-30) + cal_db;
            double cut = slope * soft_knee(lvl_db - T, knee_w);
            double clamped = max_cut - soft_knee(max_cut - cut, knee_w * slope);
            gain_lin = pow(10.0, (-clamped + g_off_db) / 20.0);
        } else if (arch_mode == 1) {
            if (sc > env) env = a_att * env + (1.0 - a_att) * sc;
            else          env = a_rel * env + (1.0 - a_rel) * sc;
            double lo = (fc > 0.0) ? bq_step(&lpf, env) : env;
            if (lo < 0) lo = 0;
            lvl_db = 20.0 * log10(lo + 1e-30) + cal_db;
            double cut = slope * soft_knee(lvl_db - T, knee_w);
            double clamped = max_cut - soft_knee(max_cut - cut, knee_w * slope);
            gain_lin = pow(10.0, (-clamped + g_off_db) / 20.0);
        } else if (arch_mode == 2) {
            double lo = bq_step(&lpf, sc); if (lo < 0) lo = 0;
            lvl_db = 20.0 * log10(lo + 1e-30) + cal_db;
            double cut = slope * soft_knee(lvl_db - T, knee_w);
            double clamped = max_cut - soft_knee(max_cut - cut, knee_w * slope);
            if (clamped > g_state) g_state = a_att * g_state + (1.0 - a_att) * clamped;
            else                   g_state = a_rel * g_state + (1.0 - a_rel) * clamped;
            gain_lin = pow(10.0, (-g_state + g_off_db) / 20.0);
        } else if (arch_mode == 5) {
            if (sc > env) env = a_att * env + (1.0 - a_att) * sc;
            else          env = a_rel * env + (1.0 - a_rel) * sc;
            lvl_db = 20.0 * log10(env + 1e-30) + cal_db;
            double cut = slope * soft_knee(lvl_db - T, knee_w);
            double clamped = max_cut - soft_knee(max_cut - cut, knee_w * slope);
            double gl = pow(10.0, (-clamped + g_off_db) / 20.0);
            gain_lin = (fc > 0.0) ? bq_step(&lpf, gl) : gl;
        } else if (arch_mode == 6) {
            double lo = bq_step(&lpf, sc); if (lo < 0) lo = 0;
            lvl_db = 20.0 * log10(lo + 1e-30) + cal_db;
            double cut = slope * soft_knee(lvl_db - T, knee_w);
            double clamped = max_cut - soft_knee(max_cut - cut, knee_w * slope);
            double gl = pow(10.0, (-clamped + g_off_db) / 20.0);
            if (gl < gain_lin) gain_lin = a_att * gain_lin + (1.0 - a_att) * gl;
            else               gain_lin = a_rel * gain_lin + (1.0 - a_rel) * gl;
        }
        out2[2*i]   = (float)(xL + (gain_lin - 1.0) * bq_step(&bp_L, xL));
        out2[2*i+1] = (float)(xR + (gain_lin - 1.0) * bq_step(&bp_R, xR));
    }
}
