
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

// Test noAR: WHAT IF LP2(18.5 Hz) IS ON `sc^2` (NO, we tested that=22dB) vs
// WHAT IF `noAR` IS: `sc^2 -> LP2(fc_1) -> sqrt -> dB -> gain -> LP2(fc_2)` OR
// `|sc| -> LP2(fc_1) -> dB -> gain -> LP2(fc_2)` OR
// `sc` is 8-sample RMS -> `env_LP2(fc_1)` -> dB -> gain (Wait: earlier we only tested fc_1=18.5 with NO lp_g! What if `noAR` uses `LP2(18.5)` on `env` = `sqrt(LP_fast(sc^2))`?!)
// WAIT: Test ALL combinations of (pre_det -> post_lp) on Tone1 noAR!
void run_dyn15_gen(float *L, float *R, size_t n_frames, size_t bs, double fs,
                   double f0, double Q, double g_db_max, double ratio, double thresh_db,
                   double att_ms, double rel_ms, int ar_en,
                   int noar_mode, double p1, double fc_g, double kw_lo, double kw_hi, double g_off) {
    Bq bp_sc, bp_L, bp_R, lp_g, lp_d;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    make_lp2(&lp_g, fc_g, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * g_off;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * g_off;
    make_lp2(&lp_d, p1 > 0 ? p1 : 20.0, 0.7071067811865476, fs);

    double slope = 1.0 - 1.0 / ratio, max_cut = fabs(g_db_max);
    int is_down = (g_db_max < 0.0);

    if (ar_en) {
        double dt = (double)bs / fs;
        double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
        double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;
        double env = 0.0;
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
        return;
    }

    // noAR modes!
    if (noar_mode == 0) {
        // 8-sample RMS -> LP2(fc_g) on RMS! -> dB -> gain (NO LP on g!)
        // WAIT A SECOND! We NEVER tested 8-sample RMS -> LP2(18.5) on RMS -> dB -> gain!
        for (size_t pos = 0; pos < n_frames; pos += 8) {
            size_t m = (pos + 8 <= n_frames) ? 8 : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            for (size_t k = 0; k < m; k++) {
                double e = bq_step(&lp_d, rms); if (e < 0.0) e = 0.0;
                double lvl_db = 20.0 * log10(e + 1e-30) - 3.010299956639812;
                double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
                double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
                double g_db = (is_down ? -clamped : clamped) + g_off;
                double gl = pow(10.0, g_db / 20.0);
                double xL = L[pos+k], xR = R[pos+k];
                L[pos+k] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                R[pos+k] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            }
        }
    } else if (noar_mode == 1) {
        // 8-sample RMS -> LP2(p1) on RMS -> dB -> gain -> LP2(fc_g) on g_db!
        for (size_t pos = 0; pos < n_frames; pos += 8) {
            size_t m = (pos + 8 <= n_frames) ? 8 : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            for (size_t k = 0; k < m; k++) {
                double e = bq_step(&lp_d, rms); if (e < 0.0) e = 0.0;
                double lvl_db = 20.0 * log10(e + 1e-30) - 3.010299956639812;
                double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
                double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
                double g_db = (is_down ? -clamped : clamped) + g_off;
                double gd = bq_step(&lp_g, g_db);
                double gl = pow(10.0, gd / 20.0);
                double xL = L[pos+k], xR = R[pos+k];
                L[pos+k] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                R[pos+k] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            }
        }
    } else if (noar_mode == 2) {
        // Sliding-window RMS (W = (int)p1) -> dB -> gain -> LP2(fc_g) on g_db!
        int W = (int)p1;
        double *ring = (double*)calloc((size_t)W, sizeof(double));
        double rsum = 0.0; int ridx = 0;
        for (size_t i = 0; i < n_frames; i++) {
            double xL = L[i], xR = R[i];
            double sc = bq_step(&bp_sc, xL + xR);
            double v = sc * sc;
            rsum += v - ring[ridx]; ring[ridx] = v;
            if (++ridx >= W) ridx = 0;
            if (rsum < 0.0) rsum = 0.0;
            double lvl_db = 10.0 * log10(rsum / (double)W + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
            double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
            double g_db = (is_down ? -clamped : clamped) + g_off;
            double gd = bq_step(&lp_g, g_db);
            double gl = pow(10.0, gd / 20.0);
            L[i] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
            R[i] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
        }
        free(ring);
    } else if (noar_mode == 3) {
        // Sub-block RMS (sub = (int)p1) -> dB -> gain -> LP2(fc_g) on g_db!
        size_t sub = (size_t)p1;
        for (size_t pos = 0; pos < n_frames; pos += sub) {
            size_t m = (pos + sub <= n_frames) ? sub : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            double lvl_db = 20.0 * log10(rms + 1e-30) - 3.010299956639812;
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
    } else {
        // noar_mode == 4: 1-pole on sc^2 (tau_ms = p1) -> dB -> gain -> LP2(fc_g) on g_db!
        double a = exp(-1.0 / (fs * p1 * 1e-3));
        double pwr = 0.0;
        for (size_t i = 0; i < n_frames; i++) {
            double xL = L[i], xR = R[i];
            double sc = bq_step(&bp_sc, xL + xR);
            pwr = a * pwr + (1.0 - a) * (sc * sc);
            double lvl_db = 10.0 * log10(pwr + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
            double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
            double g_db = (is_down ? -clamped : clamped) + g_off;
            double gd = bq_step(&lp_g, g_db);
            double gl = pow(10.0, gd / 20.0);
            L[i] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
            R[i] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
        }
    }
}

void run_dyn17_noar(float *L, float *R, size_t n_frames, size_t bs, double fs,
                    double f0, double g_db_max, double ratio, double thresh_db,
                    int noar_mode, double p1, double fc_g, double kw_lo, double kw_hi, double g_off, int sc_ord) {
    Bq sc_lp, lp_g;
    if (sc_ord == 1) make_lp1(&sc_lp, f0, fs);
    else             make_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    double max_boost = (g_db_max > 0.0) ? g_db_max : 0.0;
    double init_g = max_boost + g_off;
    make_lp2(&lp_g, fc_g, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * init_g;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * init_g;

    double slope = 1.0 - 1.0 / ratio;
    double K = 2.0 * tan(PId * f0 / fs);
    double zL = 0.0, zR = 0.0;

    if (noar_mode == 3) {
        size_t sub = (size_t)p1;
        for (size_t pos = 0; pos < n_frames; pos += sub) {
            size_t m = (pos + sub <= n_frames) ? sub : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&sc_lp, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            double lvl_db = 20.0 * log10(rms + 1e-30) - 3.010299956639812;
            double boost = slope * soft_knee(thresh_db - lvl_db, kw_lo);
            double clamped = max_boost - soft_knee(max_boost - boost, kw_hi);
            double g_db = clamped + g_off;
            for (size_t k = 0; k < m; k++) {
                double gd = bq_step(&lp_g, g_db);
                double G = pow(10.0, gd / 20.0);
                double Kp = K / G, d = 1.0 + Kp;
                double b0 = (1.0 + K) / d, b1 = (K - 1.0) / d, a1 = (Kp - 1.0) / d;
                double xL = L[pos+k], xR = R[pos+k];
                double yL = b0*xL + zL; zL = b1*xL - a1*yL;
                double yR = b0*xR + zR; zR = b1*xR - a1*yR;
                L[pos+k] = (float)yL; R[pos+k] = (float)yR;
            }
        }
    } else {
        double a = exp(-1.0 / (fs * p1 * 1e-3));
        double pwr = 0.0;
        for (size_t i = 0; i < n_frames; i++) {
            double xL = L[i], xR = R[i];
            double sc = bq_step(&sc_lp, xL + xR);
            pwr = a * pwr + (1.0 - a) * (sc * sc);
            double lvl_db = 10.0 * log10(pwr + 1e-30) - 3.010299956639812;
            double boost = slope * soft_knee(thresh_db - lvl_db, kw_lo);
            double clamped = max_boost - soft_knee(max_boost - boost, kw_hi);
            double g_db = clamped + g_off;
            double gd = bq_step(&lp_g, g_db);
            double G = pow(10.0, gd / 20.0);
            double Kp = K / G, d = 1.0 + Kp;
            double b0 = (1.0 + K) / d, b1 = (K - 1.0) / d, a1 = (Kp - 1.0) / d;
            double yL = b0*xL + zL; zL = b1*xL - a1*yL;
            double yR = b0*xR + zR; zR = b1*xR - a1*yR;
            L[i] = (float)yL; R[i] = (float)yR;
        }
    }
}
