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

// det_type:
//   0: 1-pole on sc^2 (tau_ms) -> sqrt -> dB -> gain -> LP2(fc_g)
//   1: 1-pole on |sc| (tau_ms) -> dB(cal=-2.098) -> gain -> LP2(fc_g)
//   2: sliding-window RMS (W = (int)tau_ms samples) -> dB -> gain -> LP2(fc_g)
//   3: 2-pole LP on |sc| (fc = tau_ms Hz) -> dB(cal=-2.098) -> gain -> LP2(fc_g)
//   4: 2-pole LP on sc^2 (fc = tau_ms Hz) -> sqrt -> dB -> gain -> LP2(fc_g)
//   5: 1-pole on sc^2 (tau_ms) -> LP2(fc_g) on gain_lin (instead of g_db)
//   6: 1-pole on |sc| (tau_ms) -> NO LP_g (just 1-pole)
//   7: peak follower (instant attack, 1-pole release tau_ms) on |sc| -> dB(-6.0206) -> gain -> LP2(fc_g)
double test_noar(const float *hpL, const float *hpR, const float *ref2, size_t n_frames,
                 int det_type, double param, double fc_g, double kw_lo, double kw_hi, double g_off, float *mx_out) {
    double fs = 48000.0, f0 = 574.7650146484375, Q = 1.6, g_max = -6.0, R = 2.0, T = -25.7483;
    Bq bp_sc, bp_L, bp_R, lp_g, lp_d;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    make_lp2(&lp_g, fc_g > 0 ? fc_g : 18.5, 0.7071067811865476, fs);
    double init_v = (det_type == 5) ? pow(10.0, g_off / 20.0) : g_off;
    lp_g.z1 = (1.0 - lp_g.b0) * init_v;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * init_v;
    if (det_type == 3 || det_type == 4) make_lp2(&lp_d, param, 0.7071067811865476, fs);

    double a = (param > 0.0) ? exp(-1.0 / (fs * param * 1e-3)) : 0.0;
    double st = 0.0;
    int W = (det_type == 2) ? (int)param : 1;
    double *ring = (det_type == 2) ? (double*)calloc((size_t)W, sizeof(double)) : NULL;
    double rsum = 0.0;
    int ridx = 0;

    double slope = 1.0 - 1.0 / R, max_cut = fabs(g_max);
    double sig_e = 0.0, err_e = 0.0, mx = 0.0;

    for (size_t i = 0; i < n_frames; i++) {
        double xL = hpL[i], xR = hpR[i];
        double sc = bq_step(&bp_sc, xL + xR);
        double lvl_db;
        if (det_type == 0 || det_type == 5) {
            st = a * st + (1.0 - a) * (sc * sc);
            lvl_db = 10.0 * log10(st + 1e-30) - 3.010299956639812;
        } else if (det_type == 1 || det_type == 6) {
            st = a * st + (1.0 - a) * fabs(sc);
            lvl_db = 20.0 * log10(st + 1e-30) - 2.098047;
        } else if (det_type == 2) {
            double v = sc * sc;
            rsum += v - ring[ridx];
            ring[ridx] = v;
            if (++ridx >= W) ridx = 0;
            if (rsum < 0.0) rsum = 0.0;
            lvl_db = 10.0 * log10(rsum / (double)W + 1e-30) - 3.010299956639812;
        } else if (det_type == 3) {
            double v = bq_step(&lp_d, fabs(sc)); if (v < 0) v = 0;
            lvl_db = 20.0 * log10(v + 1e-30) - 2.098047;
        } else if (det_type == 4) {
            double v = bq_step(&lp_d, sc * sc); if (v < 0) v = 0;
            lvl_db = 10.0 * log10(v + 1e-30) - 3.010299956639812;
        } else { // det_type == 7: peak follower on |sc| (peak of L+R is 2*A -> -6.0206 dB)
            double v = fabs(sc);
            if (v > st) st = v;
            else        st = a * st + (1.0 - a) * v;
            lvl_db = 20.0 * log10(st + 1e-30) - 6.0205999;
        }

        double cut = slope * soft_knee(lvl_db - T, kw_lo);
        double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
        double g_db = -clamped + g_off;
        double gl;
        if (det_type == 5) {
            gl = bq_step(&lp_g, pow(10.0, g_db / 20.0));
        } else if (fc_g > 0.0 && det_type != 6) {
            gl = pow(10.0, bq_step(&lp_g, g_db) / 20.0);
        } else {
            gl = pow(10.0, g_db / 20.0);
        }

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
    if (ring) free(ring);
    *mx_out = (float)mx;
    return 10.0 * log10(sig_e / (err_e + 1e-30));
}
