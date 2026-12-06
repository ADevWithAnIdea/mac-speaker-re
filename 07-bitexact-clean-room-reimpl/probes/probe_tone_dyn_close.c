/* Clean-room standalone dynamic EQ prototype for macOS AUToneMeister (03_Tone1 & 05_Tone2).
 *
 * All formulas derived strictly via black-box probing against macOS CoreAudio AudioUnits.
 * Zero Accelerate dependency: uses clean-room 0-ULP `primitives/vdsp_biquadm.c`.
 *
 * Four clean-room discoveries closed vs stages/stage08_tone3.c:
 *   1. Exact 20 Hz linear-gain smoother:
 *      - RBJ/AUToneMeister type=13 LP2 with alpha = sin(w0) * sinh(0.5 / Q) at
 *        fc = 20.0 Hz, literal Q = 0.707 (NOT 1/sqrt(2), NOT bilinear Q=0.642/0.651).
 *      - Coefficients rounded to float32 (vDSP_biquadm_SetCoefficientsSingle) before
 *        building 1-ch vDSP_biquadm Toeplitz tables H[0..7], C1[0..7], C2[0..7].
 *      - Initialized to exact unity TDF-II steady state (NOT pre-settled!):
 *        z1 = (float)(cd[1] + cd[2] - cd[3] - cd[4]), z2 = (float)(cd[2] - cd[4]).
 *   2. Exact 44-knot [-100, 0] dB uniform cubic B-spline in LINEAR GAIN (bsp3_lin):
 *      - Control points ctrl[i] = 10^(raw_db[i] / 20), i = 0..43, STEP = 100/43 dB.
 *      - Eliminates the +0.10378 * slope^2 dB Jensen shift across both cuts and boosts.
 *   3. Exact 2+2 Hilbert quadrature detector (enable_ar == 0):
 *      - Two 2nd-order RBJ allpass biquads (alpha = sin(w0) * sinh(0.5 / 0.37))
 *        running in 2-ch vDSP_biquadm at f_A = 0.5 * f_hilb and f_B = 2.0 * f_hilb,
 *        where:
 *          * Type 15 (DynamicPeaking):  f_hilb = min(f0, 10000.0)
 *          * Type 17 (DynamicLowShelf): f_hilb = sqrt(20.0 * f0)  (geom. mean of [20 Hz, f0])
 *      - 16-sample ZOH hop ((i & 15) == 0), env2 = 0.5 * (ha^2 + hb^2).
 *   4. Exact Type 15 & Type 17 audio/sidechain paths:
 *      - Type 15: 1-ch vDSP_biquadm bilinear BP(f0, Q) sidechain (L+R), 2-ch vDSP_biquadm
 *        bilinear BP(f0, Q) audio path, non-FMA mix y = x + (g - 1.0f) * bp.
 *      - Type 17: 1-ch vDSP_biquadm bilinear Butterworth LP2(f0) sidechain (L+R),
 *        exact pole target kp = tan((2*pi*f0/fs) / max(1.0, g_box)) over 1024-sample
 *        boxcar (floor 1.0), 961-sample quadratic crossfade w(t) = (t/960)^2, and
 *        float32 TDF-II LP1 with non-FMA mix y = x + (g - 1.0f) * lp1.
 *
 * Compile:
 *   clang -O2 -ffp-contract=off -shared -fPIC \
 *     -o probes/libprobe_dyn.dylib probes/probe_tone_dyn_close.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../primitives/vdsp_biquadm.c"

static const double PId = 3.14159265358979323846;

/* Exact 44-knot [-100, 0] dB uniform cubic B-spline evaluated in LINEAR GAIN */
static inline float dyn_gain_lin_bsp3(double lvl_db, double thresh_db, double slope,
                                      double g_max_abs, int is_up, int is_down) {
    const double STEP = 100.0 / 43.0;
    double pos = (lvl_db + 100.0) / STEP;
    if (pos < 0.0) pos = 0.0;
    if (pos > 43.0) pos = 43.0;
    int k = (int)floor(pos);
    double t = pos - (double)k;
    double om = 1.0 - t;
    double ws[4] = {
        om * om * om / 6.0,
        (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0,
        (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0,
        t * t * t / 6.0
    };
    double acc = 0.0;
    for (int j = 0; j < 4; j++) {
        int idx = k + j - 1;
        if (idx < 0) idx = 0;
        if (idx > 43) idx = 43;
        double L = -100.0 + (double)idx * STEP;
        double raw = is_up ? (slope * (thresh_db - L)) : (slope * (L - thresh_db));
        if (raw < 0.0) raw = 0.0;
        if (raw > g_max_abs) raw = g_max_abs;
        double g_lin = pow(10.0, (is_down ? -raw : raw) / 20.0);
        acc += ws[j] * g_lin;
    }
    return (float)acc;
}

/* Exact 20 Hz AUToneMeister linear-gain smoother:
 * RBJ type=13 LP2 (alpha = sin(w0) * sinh(0.5 / Q)) at fc = 20.0 Hz, Q = 0.707,
 * float32-truncated coeffs (SetCoefficientsSingle) into 1-ch cr_vDSP_biquadm,
 * initialized to exact unity TDF-II steady state (NOT pre-settled).
 */
static cr_vDSP_biquadm_Setup make_smoother_20hz(double fs, float init_val) {
    double w0 = 2.0 * PId * 20.0 / fs;
    double cw = cos(w0), sw = sin(w0);
    double al = sw * sinh(0.5 / 0.707);
    double d  = 1.0 + al;
    double b0 = (1.0 - cw) / (2.0 * d);
    double b1 = 2.0 * b0;
    double b2 = b0;
    double a1 = -2.0 * cw / d;
    double a2 = (1.0 - al) / d;
    double cd[5] = { (float)b0, (float)b1, (float)b2, (float)a1, (float)a2 };
    cr_vDSP_biquadm_Setup s = cr_vDSP_biquadm_CreateSetup(cd, 1, 1);
    s->secs[0].z1 = (float)(init_val * (cd[1] + cd[2] - cd[3] - cd[4]));
    s->secs[0].z2 = (float)(init_val * (cd[2] - cd[4]));
    return s;
}

/* Bilinear BP(f0, Q) coefficients [b0, b1, b2, a1, a2] */
static void bp_coeffs_bilinear(double f0, double Q, double fs, double c[5]) {
    double K = tan(PId * f0 / fs);
    double d = 1.0 + K / Q + K * K;
    double b0 = (K / Q) / d;
    c[0] = b0;
    c[1] = 0.0;
    c[2] = -b0;
    c[3] = 2.0 * (K * K - 1.0) / d;
    c[4] = (1.0 - K / Q + K * K) / d;
}

/* Bilinear Butterworth LP2(f0, 1/sqrt(2)) coefficients [b0, b1, b2, a1, a2] */
static void lp2_coeffs_bilinear(double f0, double fs, double c[5]) {
    const double Q = 0.7071067811865476;
    double K = tan(PId * f0 / fs);
    double d = 1.0 + K / Q + K * K;
    double b0 = (K * K) / d;
    c[0] = b0;
    c[1] = 2.0 * b0;
    c[2] = b0;
    c[3] = 2.0 * (K * K - 1.0) / d;
    c[4] = (1.0 - K / Q + K * K) / d;
}

/* RBJ 2nd-order Allpass with AUToneMeister's exact alpha = sin(w0) * sinh(0.5 / Q_sinh).
 * Hilbert quadrature uses two AP2 sections in 2-ch vDSP_biquadm at fA = 0.5*fh, fB = 2.0*fh,
 * with Q_sinh = 0.37.
 */
static void ap2_coeffs_sinh(double fc, double Q_sinh, double fs, double c[5]) {
    double w0 = 2.0 * PId * fc / fs;
    double cw = cos(w0), sw = sin(w0);
    double al = sw * sinh(0.5 / Q_sinh);
    double d  = 1.0 + al;
    double b0 = (1.0 - al) / d;
    double b1 = -2.0 * cw / d;
    c[0] = b0;
    c[1] = b1;
    c[2] = 1.0;
    c[3] = b1;
    c[4] = b0;
}

static cr_vDSP_biquadm_Setup make_hilbert_ap2(double f_hilb, double fs) {
    double fh = (f_hilb > 10000.0) ? 10000.0 : f_hilb;
    if (fh < 5.0) fh = 5.0;
    double cA[5], cB[5], cAB[10];
    ap2_coeffs_sinh(0.5 * fh, 0.37, fs, cA);
    ap2_coeffs_sinh(2.0 * fh, 0.37, fs, cB);
    for (int j = 0; j < 5; j++) {
        cAB[j]     = cA[j];
        cAB[5 + j] = cB[j];
    }
    return cr_vDSP_biquadm_CreateSetup(cAB, 1, 2);
}

/* Type 15: Dynamic Peaking EQ (planar L, R in-place) */
void run_dyn15_proto(float *L, float *R, size_t n_frames, size_t bs, double fs,
                     double f0, double Q, double g_db_max, double ratio, double thresh_db,
                     int ch_mask, double att_ms, double rel_ms, int ar_en) {
    double c_bp[5];
    bp_coeffs_bilinear(f0, Q, fs, c_bp);
    double c_bp2[10] = {
        c_bp[0], c_bp[1], c_bp[2], c_bp[3], c_bp[4],
        c_bp[0], c_bp[1], c_bp[2], c_bp[3], c_bp[4]
    };
    cr_vDSP_biquadm_Setup bp_sc = cr_vDSP_biquadm_CreateSetup(c_bp, 1, 1);
    cr_vDSP_biquadm_Setup bp_au = cr_vDSP_biquadm_CreateSetup(c_bp2, 1, 2);
    cr_vDSP_biquadm_Setup lp_g  = make_smoother_20hz(fs, 1.0f);
    cr_vDSP_biquadm_Setup ap_hb = ar_en ? NULL : make_hilbert_ap2(f0, fs);

    double slope   = (ratio > 0.0) ? (1.0 - 1.0 / ratio) : 0.0;
    double max_cut = fabs(g_db_max);
    int is_down    = (g_db_max < 0.0);
    int do_L       = (ch_mask & 1) != 0;
    int do_R       = (ch_mask & 2) != 0;

    float *sc_in  = (float *)malloc(bs * sizeof(float));
    float *sc_out = (float *)malloc(bs * sizeof(float));
    float *ha_out = (float *)malloc(bs * sizeof(float));
    float *hb_out = (float *)malloc(bs * sizeof(float));
    float *au_L   = (float *)malloc(bs * sizeof(float));
    float *au_R   = (float *)malloc(bs * sizeof(float));
    float *gin    = (float *)malloc(bs * sizeof(float));
    float *gout   = (float *)malloc(bs * sizeof(float));

    double env   = 0.0;
    float cur_gt = 1.0f;
    double dt    = (double)bs / fs;
    double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
    double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (size_t k = 0; k < m; k++) sc_in[k] = L[pos + k] + R[pos + k];
        const float *sc_ins[1] = { sc_in };
        float *sc_outs[1]      = { sc_out };
        cr_vDSP_biquadm(bp_sc, sc_ins, 1, sc_outs, 1, m);

        if (ar_en) {
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double s = (double)sc_out[k];
                acc += s * s;
            }
            double rms = sqrt(acc / (double)m);
            if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
            else           env = a_rel * env + (1.0 - a_rel) * rms;
            double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
            float gt = dyn_gain_lin_bsp3(lvl_db, thresh_db, slope, max_cut, 0, is_down);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else {
            const float *h_ins[2] = { sc_out, sc_out };
            float *h_outs[2]      = { ha_out, hb_out };
            cr_vDSP_biquadm(ap_hb, h_ins, 1, h_outs, 1, m);
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                if ((i & 15) == 0) {
                    double ya = (double)ha_out[k];
                    double yb = (double)hb_out[k];
                    double env2 = 0.5 * (ya * ya + yb * yb);
                    double lvl_db = 10.0 * log10(env2 + 1e-30) - 3.010299956639812;
                    cur_gt = dyn_gain_lin_bsp3(lvl_db, thresh_db, slope, max_cut, 0, is_down);
                }
                gin[k] = cur_gt;
            }
        }

        const float *g_ins[1] = { gin };
        float *g_outs[1]      = { gout };
        cr_vDSP_biquadm(lp_g, g_ins, 1, g_outs, 1, m);

        const float *au_ins[2] = { L + pos, R + pos };
        float *au_outs[2]      = { au_L, au_R };
        cr_vDSP_biquadm(bp_au, au_ins, 1, au_outs, 1, m);

        for (size_t k = 0; k < m; k++) {
            float gm1 = gout[k] - 1.0f;
            if (do_L) L[pos + k] = L[pos + k] + gm1 * au_L[k];
            if (do_R) R[pos + k] = R[pos + k] + gm1 * au_R[k];
        }
    }

    free(sc_in); free(sc_out); free(ha_out); free(hb_out);
    free(au_L); free(au_R); free(gin); free(gout);
    cr_vDSP_biquadm_DestroySetup(bp_sc);
    cr_vDSP_biquadm_DestroySetup(bp_au);
    cr_vDSP_biquadm_DestroySetup(lp_g);
    if (ap_hb) cr_vDSP_biquadm_DestroySetup(ap_hb);
}

/* Type 17: Dynamic Low-Shelf Boost (planar L, R in-place) */
void run_dyn17_proto(float *L, float *R, size_t n_frames, size_t bs, double fs,
                     double f0, double g_db_max, double ratio, double thresh_db,
                     int ch_mask, double att_ms, double rel_ms, int ar_en) {
    double c_lp[5];
    lp2_coeffs_bilinear(f0, fs, c_lp);
    cr_vDSP_biquadm_Setup sc_lp = cr_vDSP_biquadm_CreateSetup(c_lp, 1, 1);
    cr_vDSP_biquadm_Setup lp_g  = make_smoother_20hz(fs, 1.0f);
    cr_vDSP_biquadm_Setup ap_hb = ar_en ? NULL : make_hilbert_ap2(sqrt(20.0 * f0), fs);

    double max_boost = (g_db_max > 0.0) ? g_db_max : 0.0;
    double G_max_lin = pow(10.0, max_boost / 20.0);
    double K         = 2.0 * PId * f0 / fs;
    double Kp_init   = tan(K / ((G_max_lin > 1.0) ? G_max_lin : 1.0));
    double kp_old    = Kp_init, kp_new = Kp_init;
    float zLo = 0.0f, zRo = 0.0f, zLn = 0.0f, zRn = 0.0f;
    int xfade_len    = (int)llround(0.02 * fs) + 1; /* 961 samples at 48 kHz */
    double inv_xf    = 1.0 / (double)(xfade_len - 1);
    int xf_pos       = xfade_len;

    const size_t W_BOX = 1024;
    double g_ring[1024];
    double g_sum = 0.0;
    size_t g_idx = 0, g_cnt = 0;

    double slope = (ratio > 0.0) ? (1.0 - 1.0 / ratio) : 0.0;
    int do_L     = (ch_mask & 1) != 0;
    int do_R     = (ch_mask & 2) != 0;

    float *sc_in  = (float *)malloc(bs * sizeof(float));
    float *sc_out = (float *)malloc(bs * sizeof(float));
    float *ha_out = (float *)malloc(bs * sizeof(float));
    float *hb_out = (float *)malloc(bs * sizeof(float));
    float *gin    = (float *)malloc(bs * sizeof(float));
    float *gout   = (float *)malloc(bs * sizeof(float));

    double env   = 0.0;
    float cur_gt = (float)G_max_lin;
    double dt    = (double)bs / fs;
    double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
    double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (size_t k = 0; k < m; k++) sc_in[k] = L[pos + k] + R[pos + k];
        const float *sc_ins[1] = { sc_in };
        float *sc_outs[1]      = { sc_out };
        cr_vDSP_biquadm(sc_lp, sc_ins, 1, sc_outs, 1, m);

        if (ar_en) {
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double s = (double)sc_out[k];
                acc += s * s;
            }
            double rms = sqrt(acc / (double)m);
            if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
            else           env = a_rel * env + (1.0 - a_rel) * rms;
            double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
            float gt = dyn_gain_lin_bsp3(lvl_db, thresh_db, slope, max_boost, 1, 0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else {
            const float *h_ins[2] = { sc_out, sc_out };
            float *h_outs[2]      = { ha_out, hb_out };
            cr_vDSP_biquadm(ap_hb, h_ins, 1, h_outs, 1, m);
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                if ((i & 15) == 0) {
                    double ya = (double)ha_out[k];
                    double yb = (double)hb_out[k];
                    double env2 = 0.5 * (ya * ya + yb * yb);
                    double lvl_db = 10.0 * log10(env2 + 1e-30) - 3.010299956639812;
                    cur_gt = dyn_gain_lin_bsp3(lvl_db, thresh_db, slope, max_boost, 1, 0);
                }
                gin[k] = cur_gt;
            }
        }

        const float *g_ins[1] = { gin };
        float *g_outs[1]      = { gout };
        cr_vDSP_biquadm(lp_g, g_ins, 1, g_outs, 1, m);

        /* Advance 1024-sample running boxcar over gout[0..m-1] (floor 1.0) */
        for (size_t k = 0; k < m; k++) {
            double gv = (double)gout[k];
            if (gv < 1.0) gv = 1.0;
            if (g_cnt < W_BOX) {
                g_ring[g_idx] = gv;
                g_sum += gv;
                g_cnt++;
            } else {
                g_sum += gv - g_ring[g_idx];
                g_ring[g_idx] = gv;
            }
            g_idx = (g_idx + 1) & (W_BOX - 1);
        }

        /* Launch a new 961-sample quadratic pole crossfade whenever previous finished */
        if (xf_pos >= xfade_len) {
            double g_box = g_sum / (double)g_cnt;
            if (g_box < 1.0) g_box = 1.0;
            kp_new = tan(K / g_box);
            if (kp_new < 1e-5) kp_new = 1e-5;
            if (pos == 0) kp_old = kp_new;
            zLn = zLo;
            zRn = zRo;
            xf_pos = 0;
        }

        float f_b0o = (float)(kp_old / (1.0 + kp_old));
        float f_a1o = (float)((kp_old - 1.0) / (1.0 + kp_old));
        float f_b0n = (float)(kp_new / (1.0 + kp_new));
        float f_a1n = (float)((kp_new - 1.0) / (1.0 + kp_new));
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            float G  = gout[k];
            float xL = do_L ? L[i] : 0.0f;
            float xR = do_R ? R[i] : 0.0f;
            float lpLo = 0.0f, lpRo = 0.0f;
            if (do_L) { lpLo = fmaf(f_b0o, xL, zLo); zLo = fmaf(-f_a1o, lpLo, f_b0o * xL); }
            if (do_R) { lpRo = fmaf(f_b0o, xR, zRo); zRo = fmaf(-f_a1o, lpRo, f_b0o * xR); }
            float lpL = lpLo, lpR = lpRo;
            if (xf_pos < xfade_len) {
                float lpLn = 0.0f, lpRn = 0.0f;
                if (do_L) { lpLn = fmaf(f_b0n, xL, zLn); zLn = fmaf(-f_a1n, lpLn, f_b0n * xL); }
                if (do_R) { lpRn = fmaf(f_b0n, xR, zRn); zRn = fmaf(-f_a1n, lpRn, f_b0n * xR); }
                double u = (xf_pos < xfade_len - 1) ? ((double)xf_pos * inv_xf) : 1.0;
                float w = (float)(u * u);
                lpL = (1.0f - w) * lpLo + w * lpLn;
                lpR = (1.0f - w) * lpRo + w * lpRn;
                xf_pos++;
                if (xf_pos >= xfade_len) {
                    kp_old = kp_new; zLo = zLn; zRo = zRn;
                    f_b0o = f_b0n; f_a1o = f_a1n;
                }
            }
            float gm1 = G - 1.0f;
            if (do_L) L[i] = xL + gm1 * lpL;
            if (do_R) R[i] = xR + gm1 * lpR;
        }
    }

    free(sc_in); free(sc_out); free(ha_out); free(hb_out); free(gin); free(gout);
    cr_vDSP_biquadm_DestroySetup(sc_lp);
    cr_vDSP_biquadm_DestroySetup(lp_g);
    if (ap_hb) cr_vDSP_biquadm_DestroySetup(ap_hb);
}
