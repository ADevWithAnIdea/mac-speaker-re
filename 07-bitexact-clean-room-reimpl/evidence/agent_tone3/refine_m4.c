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

// filt_mode: 0 = parallel BP (x + (gl-1)*BP(x)), 1 = RBJ peaking (const-Q), 2 = time-varying biquad parallel BP (same TF, DF-II state)
// ar_form:   0 = exp(-dt/tau), 1 = 1 - dt/tau, 2 = tau/(tau+dt), 3 = exp(-dt/tau) with block_size=512 at END of block (smooth across block)
double eval_fine(const float *hpL, const float *hpR, const float *ref2, size_t n_frames,
                 double fc, double Q_lp, double cal_db, double kw_lo, double kw_hi, double g_off,
                 int smooth_db, int filt_mode, int ar_form, int dump_err, float *max_abs_out) {
    double fs = 48000.0, f0 = 574.7650146484375, Q = 1.6, g_max = -6.0, R = 2.0, T = -25.7483;
    Bq bp_sc, bp_L, bp_R, lpf;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    make_lp2(&lpf, fc, Q_lp, fs);

    double init_val = smooth_db ? g_off : pow(10.0, g_off / 20.0);
    lpf.z1 = (1.0 - lpf.b0) * init_val;
    lpf.z2 = (lpf.b2 - lpf.a2) * init_val;

    // For RBJ/time-varying biquad state
    double z1L=0, z2L=0, z1R=0, z2R=0;
    double w0 = 2.0 * PId * f0 / fs, cw = cos(w0), sw = sin(w0), al = sw / (2.0 * Q);
    double K = tan(PId * f0 / fs), K2 = K*K, KoQ = K / Q;

    int blk_sz = 512;
    double dt = (double)blk_sz / fs;
    double a_att, a_rel;
    if (ar_form == 0) { a_att = exp(-dt / 0.100); a_rel = exp(-dt / 0.200); }
    else if (ar_form == 1) { a_att = 1.0 - dt / 0.100; a_rel = 1.0 - dt / 0.200; }
    else { a_att = 0.100 / (0.100 + dt); a_rel = 0.200 / (0.200 + dt); }

    double env = 0.0, slope = 1.0 - 1.0 / R, max_cut = fabs(g_max);
    double sig_e = 0.0, err_e = 0.0, mx = 0.0;
    size_t mx_pos = 0;

    for (size_t pos = 0; pos < n_frames; pos += (size_t)blk_sz) {
        size_t m = (pos + (size_t)blk_sz <= n_frames) ? (size_t)blk_sz : (n_frames - pos);
        double acc = 0.0;
        for (size_t k = 0; k < m; k++) {
            double sc = bq_step(&bp_sc, (double)hpL[pos+k] + (double)hpR[pos+k]);
            acc += sc * sc;
        }
        double rms = sqrt(acc / (double)m);
        if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
        else           env = a_rel * env + (1.0 - a_rel) * rms;

        double lvl_db = 20.0 * log10(env + 1e-30) + cal_db;
        double cut = slope * soft_knee(lvl_db - T, kw_lo);
        double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
        double g_db = -clamped + g_off;
        double use_t = smooth_db ? g_db : pow(10.0, g_db / 20.0);

        double blk_err = 0.0;
        for (size_t k = 0; k < m; k++) {
            double gl;
            if (smooth_db) {
                double gd = bq_step(&lpf, use_t);
                gl = pow(10.0, gd / 20.0);
            } else {
                gl = bq_step(&lpf, use_t);
            }
            double xL = hpL[pos+k], xR = hpR[pos+k];
            float yL, yR;
            if (filt_mode == 0) {
                yL = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                yR = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            } else if (filt_mode == 1) {
                // RBJ peaking (A = sqrt(gl))
                double A = sqrt(gl);
                double a0 = 1.0 + al / A;
                double b0 = (1.0 + al * A) / a0, b1 = (-2.0 * cw) / a0, b2 = (1.0 - al * A) / a0;
                double a1 = b1, a2 = (1.0 - al / A) / a0;
                double oL = b0*xL + z1L; z1L = b1*xL - a1*oL + z2L; z2L = b2*xL - a2*oL;
                double oR = b0*xR + z1R; z1R = b1*xR - a1*oR + z2R; z2R = b2*xR - a2*oR;
                yL = (float)oL; yR = (float)oR;
            } else {
                // Bilinear constant-Q peaking (same TF as parallel BP: poles fixed at K/Q, zero at gl*K/Q)
                double d = 1.0 + KoQ + K2;
                double b0 = (1.0 + gl*KoQ + K2) / d, b1 = 2.0*(K2 - 1.0) / d, b2 = (1.0 - gl*KoQ + K2) / d;
                double a1 = b1, a2 = (1.0 - KoQ + K2) / d;
                double oL = b0*xL + z1L; z1L = b1*xL - a1*oL + z2L; z2L = b2*xL - a2*oL;
                double oR = b0*xR + z1R; z1R = b1*xR - a1*oR + z2R; z2R = b2*xR - a2*oR;
                yL = (float)oL; yR = (float)oR;
            }
            if (pos + k >= 2048) {
                double rL = ref2[2*(pos+k)], rR = ref2[2*(pos+k)+1];
                double eL = yL - rL, eR = yR - rR;
                sig_e += rL*rL + rR*rR;
                err_e += eL*eL + eR*eR;
                blk_err += eL*eL + eR*eR;
                if (fabs(eL) > mx) { mx = fabs(eL); mx_pos = pos + k; }
                if (fabs(eR) > mx) { mx = fabs(eR); mx_pos = pos + k; }
            }
        }
        if (dump_err && pos >= 2048 && sqrt(blk_err / (2*m)) > 0.0008) {
            printf("    blk %4zu (t=%6zu): rms_sc=%.4f (%.2fdB) g_db=%+.3f blk_err_rms=%.5f\n",
                   pos/512, pos, rms, lvl_db, g_db, sqrt(blk_err/(2*m)));
        }
    }
    if (dump_err) printf("    worst err %.5f at frame %zu\n", mx, mx_pos);
    *max_abs_out = (float)mx;
    return 10.0 * log10(sig_e / (err_e + 1e-30));
}
