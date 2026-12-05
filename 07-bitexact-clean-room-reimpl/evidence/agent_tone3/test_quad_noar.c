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

// mode:
//   0: 1-pole sc^2 (tau_ms) -> dB -> LP2(fc_g)
//   1: slide-RMS (W = (int)param) -> dB -> LP2(fc_g)
//   2: quadrature SVF env = sqrt(BP^2 + (LP/Q)^2) -> dB(-6.0206) -> LP2(fc_g)
//   3: quadrature SVF env = sqrt(BP^2 + (LP/Q)^2) -> dB(-6.0206) -> NO LP_g (or LP2 on env!)
//   4: instantaneous |sc| -> dB(-2.098) -> LP2(fc_g)
//   5: instantaneous sc^2 -> dB(-3.010) -> LP2(fc_g)
//   6: block_rms(8) -> LP2(fc_env) on env -> dB -> gain (no lp_g)
//   7: 8-sample MAX(|sc|) -> dB(-6.0206) -> LP2(fc_g)
//   8: peak follower (instant att, rel=param ms) -> dB(-6.0206) -> LP2(fc_g)
//   9: quadrature SVF env -> LP2(fc_g) on env -> dB(-6.0206) -> gain (NO LP on g!)
double eval_q(const float *hpL, const float *hpR, const float *ref2, size_t n_frames,
              int mode, double param, double fc_g, double kw_lo, double kw_hi, double g_off, float *mx_out) {
    double fs = 48000.0, f0 = 574.7650146484375, Q = 1.6, g_max = -6.0, R = 2.0, T = -25.7483;
    Bq bp_sc, lp_sc, bp_L, bp_R, lp_g;
    make_bp(&bp_sc, f0, Q, fs);
    // Resonance LP with same poles as BP: H_lp(s) = w0^2 / (s^2 + s*w0/Q + w0^2) -> at f0, |H_lp| = Q!
    // So H_lp / Q has magnitude 1 and -90 deg phase at f0!
    make_lp2(&lp_sc, f0, Q, fs);
    make_bp(&bp_L, f0, Q, fs);
    make_bp(&bp_R, f0, Q, fs);
    make_lp2(&lp_g, fc_g, 0.7071067811865476, fs);
    if (mode != 9) {
        lp_g.z1 = (1.0 - lp_g.b0) * g_off;
        lp_g.z2 = (lp_g.b2 - lp_g.a2) * g_off;
    }

    double a = (param > 0.0) ? exp(-1.0 / (fs * param * 1e-3)) : 0.0;
    double st = 0.0;
    int W = (mode == 1) ? (int)param : 1;
    double *ring = (mode == 1) ? (double*)calloc((size_t)W, sizeof(double)) : NULL;
    double rsum = 0.0; int ridx = 0;

    double slope = 1.0 - 1.0 / R, max_cut = fabs(g_max);
    double sig_e = 0.0, err_e = 0.0, mx = 0.0;

    for (size_t i = 0; i < n_frames; i++) {
        double xL = hpL[i], xR = hpR[i];
        double mono = xL + xR;
        double sc = bq_step(&bp_sc, mono);
        double lvl_db = -200.0;
        if (mode == 0) {
            st = a * st + (1.0 - a) * (sc * sc);
            lvl_db = 10.0 * log10(st + 1e-30) - 3.010299956639812;
        } else if (mode == 1) {
            double v = sc * sc;
            rsum += v - ring[ridx]; ring[ridx] = v;
            if (++ridx >= W) ridx = 0;
            if (rsum < 0.0) rsum = 0.0;
            lvl_db = 10.0 * log10(rsum / (double)W + 1e-30) - 3.010299956639812;
        } else if (mode == 2 || mode == 3) {
            double qlp = bq_step(&lp_sc, mono) / Q;
            double env = sqrt(sc * sc + qlp * qlp);
            lvl_db = 20.0 * log10(env + 1e-30) - 6.020599913279624;
        } else if (mode == 9) {
            double qlp = bq_step(&lp_sc, mono) / Q;
            double env = sqrt(sc * sc + qlp * qlp);
            double es = bq_step(&lp_g, env); if (es < 0.0) es = 0.0;
            lvl_db = 20.0 * log10(es + 1e-30) - 6.020599913279624;
        } else if (mode == 4) {
            lvl_db = 20.0 * log10(fabs(sc) + 1e-30) - 2.098047;
        } else if (mode == 5) {
            lvl_db = 10.0 * log10(sc * sc + 1e-30) - 3.010299956639812;
        } else if (mode == 8) {
            double v = fabs(sc);
            if (v > st) st = v; else st = a * st + (1.0 - a) * v;
            lvl_db = 20.0 * log10(st + 1e-30) - 6.020599913279624;
        }

        double cut = slope * soft_knee(lvl_db - T, kw_lo);
        double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
        double g_db = -clamped + g_off;
        double gd = (mode == 3 || mode == 9) ? g_db : bq_step(&lp_g, g_db);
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
    if (ring) free(ring);
    *mx_out = (float)mx;
    return 10.0 * log10(sig_e / (err_e + 1e-30));
}
