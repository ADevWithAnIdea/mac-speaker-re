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
static void make_lp2(Bq *f, double fc, double c, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + c * K + K * K;
    f->b0 = (K * K) / d; f->b1 = 2.0 * f->b0; f->b2 = f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d; f->a2 = (1.0 - c * K + K * K) / d;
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

// sc_ord: 2=Butter2, 3=Butter3, 4=Butter4
// shelf_mode: 0 = K=2*tan(pi*f0/fs), 1 = 2nd-order shelf? 2 = K=tan(pi*2*f0/fs)
// smooth_mode: 0 = LP2(fc_g) on g_db, 1 = LP2(fc_g) on G_lin, 2 = LP2(fc_g) on b0,b1,a1!
double eval_s8b(const float *in2, const float *ref2, size_t n_frames,
                double f0, double g_max, double ratio, double thresh_db,
                int sc_ord, double sc_fc_mult, double det_tau, double fc_g, double Q_g,
                double cal_db, double kw_lo, double kw_hi, double g_off, int smooth_mode, float *mx_out) {
    double fs = 48000.0;
    Bq sc1, sc2, lp_g, lp_b0, lp_b1, lp_a1;
    double sc_fc = f0 * sc_fc_mult;
    if (sc_ord == 2) {
        make_lp2(&sc1, sc_fc, sqrt(2.0), fs);
    } else if (sc_ord == 3) {
        make_lp2(&sc1, sc_fc, 1.0, fs);
        make_lp1(&sc2, sc_fc, fs);
    } else {
        make_lp2(&sc1, sc_fc, 2.0 * sin(PId / 8.0), fs);
        make_lp2(&sc2, sc_fc, 2.0 * sin(3.0 * PId / 8.0), fs);
    }

    double init_g = g_max + g_off;
    double c_g = 1.0 / Q_g;
    make_lp2(&lp_g, fc_g, c_g, fs);
    double init_v = (smooth_mode == 1) ? pow(10.0, init_g / 20.0) : init_g;
    lp_g.z1 = (1.0 - lp_g.b0) * init_v;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * init_v;

    double K = 2.0 * tan(PId * f0 / fs);
    double G0 = pow(10.0, init_g / 20.0);
    double Kp0 = K / G0, d0 = 1.0 + Kp0;
    double ib0 = (1+K)/d0, ib1 = (K-1)/d0, ia1 = (Kp0-1)/d0;
    make_lp2(&lp_b0, fc_g, c_g, fs); lp_b0.z1 = (1-lp_b0.b0)*ib0; lp_b0.z2 = (lp_b0.b2-lp_b0.a2)*ib0;
    make_lp2(&lp_b1, fc_g, c_g, fs); lp_b1.z1 = (1-lp_b1.b0)*ib1; lp_b1.z2 = (lp_b1.b2-lp_b1.a2)*ib1;
    make_lp2(&lp_a1, fc_g, c_g, fs); lp_a1.z1 = (1-lp_a1.b0)*ia1; lp_a1.z2 = (lp_a1.b2-lp_a1.a2)*ia1;

    double slope = 1.0 - 1.0 / ratio;
    double zL = 0.0, zR = 0.0, pwr = 0.0;
    double a_det = exp(-1.0 / (fs * det_tau * 1e-3));
    double sig_e = 0.0, err_e = 0.0, mx = 0.0;

    for (size_t i = 0; i < n_frames; i++) {
        double xL = in2[2*i], xR = in2[2*i+1];
        double sc = bq_step(&sc1, xL + xR);
        if (sc_ord >= 3) sc = bq_step(&sc2, sc);
        pwr = a_det * pwr + (1.0 - a_det) * (sc * sc);
        double lvl_db = 10.0 * log10(pwr + 1e-30) + cal_db;
        double boost = slope * soft_knee(thresh_db - lvl_db, kw_lo);
        double clamped = g_max - soft_knee(g_max - boost, kw_hi);
        double g_db = clamped + g_off;

        double b0, b1, a1;
        if (smooth_mode == 2) {
            double Gt = pow(10.0, g_db / 20.0);
            double Kpt = K / Gt, dt_ = 1.0 + Kpt;
            b0 = bq_step(&lp_b0, (1.0 + K) / dt_);
            b1 = bq_step(&lp_b1, (K - 1.0) / dt_);
            a1 = bq_step(&lp_a1, (Kpt - 1.0) / dt_);
        } else {
            double G = (smooth_mode == 1) ? bq_step(&lp_g, pow(10.0, g_db / 20.0))
                                          : pow(10.0, bq_step(&lp_g, g_db) / 20.0);
            if (G < 0.1) G = 0.1;
            double Kp = K / G, d = 1.0 + Kp;
            b0 = (1.0 + K) / d; b1 = (K - 1.0) / d; a1 = (Kp - 1.0) / d;
        }
        double yL = b0 * xL + zL; zL = b1 * xL - a1 * yL;
        double yR = b0 * xR + zR; zR = b1 * xR - a1 * yR;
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
