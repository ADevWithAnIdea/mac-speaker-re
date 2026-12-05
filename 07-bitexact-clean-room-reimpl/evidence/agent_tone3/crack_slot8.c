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

// Test Slot 8 (type=17) variants:
//   sc_mode: 0=LP2(f0), 1=LP1(f0), 2=LP2(f0)x2(LP4), 3=LP2(fc_sc), 4=LP1(2*f0)
//   det_mode: 0=1pole sc^2(tau), 1=blk_rms(512), 2=1pole |sc|(tau), 3=sc^2->LP2(18.5) (no lp_g), 4=|sc|->LP2(18.5) (no lp_g)
//   filt_mode: 0=TDF-II per-sample, 1=DF-I per-sample, 2=TDF-II block-rate(512), 3=TDF-II linear coeff ramp across 512, 4=parallel LP (x + (G-1)*LP1(2*f0/G)?)
double eval_s8(const float *in2, const float *ref2, size_t n_frames,
               double f0, double g_max, double ratio, double thresh_db,
               int sc_mode, double sc_fc_mult, double sc_q,
               int det_mode, double det_tau, double fc_g,
               double kw_lo, double kw_hi, double g_off, int filt_mode, float *mx_out) {
    double fs = 48000.0;
    Bq sc1, sc2, lp_g, lp_env;
    double sc_fc = f0 * sc_fc_mult;
    if (sc_mode == 1) make_lp1(&sc1, sc_fc, fs);
    else              make_lp2(&sc1, sc_fc, sc_q, fs);
    make_lp2(&sc2, sc_fc, sc_q, fs);

    double init_g = g_max + g_off;
    make_lp2(&lp_g, fc_g, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * init_g;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * init_g;
    make_lp2(&lp_env, fc_g, 0.7071067811865476, fs);

    double slope = 1.0 - 1.0 / ratio;
    double K = 2.0 * tan(PId * f0 / fs);
    double zL = 0.0, zR = 0.0, x1L = 0.0, x1R = 0.0, y1L = 0.0, y1R = 0.0;
    double pwr = 0.0;
    double a_det = (det_tau > 0.0) ? exp(-1.0 / (fs * det_tau * 1e-3)) : 0.0;

    double sig_e = 0.0, err_e = 0.0, mx = 0.0;
    size_t bs = 512;
    double prev_gd = init_g;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        double blk_g_db = init_g;
        if (det_mode == 1) {
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&sc1, (double)in2[2*(pos+k)] + (double)in2[2*(pos+k)+1]);
                if (sc_mode == 2) sc = bq_step(&sc2, sc);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            double lvl_db = 20.0 * log10(rms + 1e-30) - 3.010299956639812;
            double boost = slope * soft_knee(thresh_db - lvl_db, kw_lo);
            double clamped = g_max - soft_knee(g_max - boost, kw_hi);
            blk_g_db = clamped + g_off;
        }

        // For block-rate filter modes:
        double gd_blk = (filt_mode == 2) ? bq_step(&lp_g, blk_g_db) : prev_gd;
        if (filt_mode == 2) {
            // step lp_g m-1 more times to keep timing right
            for (size_t k = 1; k < m; k++) gd_blk = bq_step(&lp_g, blk_g_db);
        }
        double gd_end = blk_g_db;

        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double xL = in2[2*i], xR = in2[2*i+1];
            double gd;
            if (det_mode == 1) {
                if (filt_mode == 2) gd = gd_blk;
                else gd = bq_step(&lp_g, blk_g_db);
            } else {
                double sc = bq_step(&sc1, xL + xR);
                if (sc_mode == 2) sc = bq_step(&sc2, sc);
                double lvl_db;
                if (det_mode == 0) {
                    pwr = a_det * pwr + (1.0 - a_det) * (sc * sc);
                    lvl_db = 10.0 * log10(pwr + 1e-30) - 3.010299956639812;
                } else if (det_mode == 2) {
                    pwr = a_det * pwr + (1.0 - a_det) * fabs(sc);
                    lvl_db = 20.0 * log10(pwr + 1e-30) - 2.098047;
                } else if (det_mode == 3) {
                    double v = bq_step(&lp_env, sc * sc); if (v < 0) v = 0;
                    lvl_db = 10.0 * log10(v + 1e-30) - 3.010299956639812;
                } else {
                    double v = bq_step(&lp_env, fabs(sc)); if (v < 0) v = 0;
                    lvl_db = 20.0 * log10(v + 1e-30) - 2.098047;
                }
                double boost = slope * soft_knee(thresh_db - lvl_db, kw_lo);
                double clamped = g_max - soft_knee(g_max - boost, kw_hi);
                double g_db = clamped + g_off;
                gd = (det_mode == 3 || det_mode == 4) ? g_db : bq_step(&lp_g, g_db);
            }
            if (filt_mode == 3) {
                // block-rate target gd updated at block start? skip for now
            }
            double G = pow(10.0, gd / 20.0);
            double Kp = K / G, d = 1.0 + Kp;
            double b0 = (1.0 + K) / d, b1 = (K - 1.0) / d, a1 = (Kp - 1.0) / d;
            float yL, yR;
            if (filt_mode == 1) {
                // DF-I!
                double oL = b0*xL + b1*x1L - a1*y1L; x1L = xL; y1L = oL;
                double oR = b0*xR + b1*x1R - a1*y1R; x1R = xR; y1R = oR;
                yL = (float)oL; yR = (float)oR;
            } else {
                double oL = b0*xL + zL; zL = b1*xL - a1*oL;
                double oR = b0*xR + zR; zR = b1*xR - a1*oR;
                yL = (float)oL; yR = (float)oR;
            }
            if (i >= 4096) {
                double eL = yL - ref2[2*i], eR = yR - ref2[2*i+1];
                sig_e += ref2[2*i]*ref2[2*i] + ref2[2*i+1]*ref2[2*i+1];
                err_e += eL*eL + eR*eR;
                if (fabs(eL) > mx) mx = fabs(eL);
                if (fabs(eR) > mx) mx = fabs(eR);
            }
        }
        prev_gd = gd_end;
    }
    *mx_out = (float)mx;
    return 10.0 * log10(sig_e / (err_e + 1e-30));
}
