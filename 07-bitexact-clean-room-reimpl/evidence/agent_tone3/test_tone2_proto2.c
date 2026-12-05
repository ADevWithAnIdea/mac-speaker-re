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
static void make_lp1(Bq *f, double fc, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K;
    f->b0 = K / d; f->b1 = K / d; f->b2 = 0.0;
    f->a1 = (K - 1.0) / d; f->a2 = 0.0;
    f->z1 = f->z2 = 0.0;
}
static double soft_knee(double u, double W) {
    if (W <= 0.0) return u > 0.0 ? u : 0.0;
    if (u <= -0.5 * W) return 0.0;
    if (u >=  0.5 * W) return u;
    double t = u + 0.5 * W;
    return (t * t) / (2.0 * W);
}

// Run one dynamic peaking (type=15) slot in-place on planar L, R
void run_dyn15(float *L, float *R, size_t n_frames, size_t bs, double fs,
               double f0, double Q, double g_db_max, double ratio, double thresh_db,
               double att_ms, double rel_ms, int ar_en,
               double fc_g, double kw_lo, double kw_hi, double g_off) {
    Bq bp_sc, bp_L, bp_R, lp_g;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    make_lp2(&lp_g, fc_g, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * g_off;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * g_off;

    double dt = (double)bs / fs;
    double a_att = (ar_en && att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
    double a_rel = (ar_en && rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;
    double env = 0.0, slope = 1.0 - 1.0 / ratio, max_cut = fabs(g_db_max);
    int is_down = (g_db_max < 0.0);

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        double acc = 0.0;
        for (size_t k = 0; k < m; k++) {
            double sc = bq_step(&bp_sc, (double)L[pos+k] + (double)R[pos+k]);
            acc += sc * sc;
        }
        double rms = sqrt(acc / (double)m);
        if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
        else           env = a_rel * env + (1.0 - a_rel) * rms;

        double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
        double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
        double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
        double g_db = (is_down ? -clamped : clamped) + g_off;

        for (size_t k = 0; k < m; k++) {
            double gd = bq_step(&lp_g, g_db);
            double gl = pow(10.0, gd / 20.0);
            double xL = L[pos+k], xR = R[pos+k];
            L[pos+k] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
            R[pos+k] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
        }
    }
}

// Run one dynamic low-shelf (type=17) slot in-place on planar L, R
// Static quiet boost = g_db_max (>= 0); dynamically pulls DOWN toward 0 dB above thresh_db!
void run_dyn17(float *L, float *R, size_t n_frames, size_t bs, double fs,
               double f0, double g_db_max, double ratio, double thresh_db,
               double att_ms, double rel_ms, int ar_en,
               double fc_g, double kw_lo, double kw_hi, double g_off, int sc_ord) {
    Bq sc_lp, sc_lp2, lp_g;
    if (sc_ord == 1) make_lp1(&sc_lp, f0, fs);
    else             make_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    make_lp2(&sc_lp2, f0, 0.7071067811865476, fs);

    double init_g = (g_db_max > 0.0 ? g_db_max : 0.0) + g_off;
    make_lp2(&lp_g, fc_g, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * init_g;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * init_g;

    double dt = (double)bs / fs;
    double a_att = (ar_en && att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
    double a_rel = (ar_en && rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;
    double env = 0.0, slope = 1.0 - 1.0 / ratio;
    double max_boost = (g_db_max > 0.0) ? g_db_max : 0.0;

    // 1st-order shelf state: H(z) = ((1+K) + (K-1)z^-1) / ((1+Kp) + (Kp-1)z^-1), K = 2*tan(pi*f0/fs), Kp = K/G
    double K = 2.0 * tan(PId * f0 / fs);
    double zL = 0.0, zR = 0.0;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        double acc = 0.0;
        for (size_t k = 0; k < m; k++) {
            double sc = bq_step(&sc_lp, (double)L[pos+k] + (double)R[pos+k]);
            if (sc_ord == 4) sc = bq_step(&sc_lp2, sc);
            acc += sc * sc;
        }
        double rms = sqrt(acc / (double)m);
        if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
        else           env = a_rel * env + (1.0 - a_rel) * rms;

        double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
        // Upward bass boost BELOW thresh_db: g = clamp(slope * (thresh_db - lvl_db), 0, max_boost)
        double boost = slope * soft_knee(thresh_db - lvl_db, kw_lo);
        double clamped = max_boost - soft_knee(max_boost - boost, kw_hi);
        double g_db = clamped + g_off;

        for (size_t k = 0; k < m; k++) {
            double gd = bq_step(&lp_g, g_db);
            double G = pow(10.0, gd / 20.0);
            double Kp = K / G;
            double d = 1.0 + Kp;
            double b0 = (1.0 + K) / d, b1 = (K - 1.0) / d, a1 = (Kp - 1.0) / d;
            double xL = L[pos+k], xR = R[pos+k];
            double yL = b0 * xL + zL; zL = b1 * xL - a1 * yL;
            double yR = b0 * xR + zR; zR = b1 * xR - a1 * yR;
            L[pos+k] = (float)yL;
            R[pos+k] = (float)yR;
        }
    }
}
