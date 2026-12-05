/* Clean Slot 8 + Slots 0, 2, 3, 10, 13 + Tone1 test of:
 *   1. Exact lp_g best_f32 (b0=1.707e-6, a1=-1.995984793, a2=0.995991588) vs Q=0.651
 *   2. New piecewise-linear soft knee vs C2(W=6.0/6.5) vs softplus
 *   3. Full Slot 8 ablation (with exact lp_g & exact pt_m=0.442219257!)
 *   4. Oracle-G ceiling check on Slot 8 using 961-sample crossfade + 1024-boxcar!
 */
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
static void bq_bp(Bq *f, double f0, double Q, double fs) {
    double K = tan(PId * f0 / fs), d = 1.0 + K/Q + K*K;
    f->b0 = (K/Q)/d; f->b1 = 0; f->b2 = -f->b0;
    f->a1 = 2*(K*K - 1)/d; f->a2 = (1 - K/Q + K*K)/d;
    f->z1 = f->z2 = 0;
}
static void bq_lp2(Bq *f, double fc, double Q, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K/Q + K*K;
    f->b0 = K*K/d; f->b1 = 2*f->b0; f->b2 = f->b0;
    f->a1 = 2*(K*K - 1)/d; f->a2 = (1 - K/Q + K*K)/d;
    f->z1 = f->z2 = 0;
}

typedef struct { double a[2], b[2], xa1[2], ya1[2], xb1[2], yb1[2]; } Hilb;
static void hilb_init(Hilb *h, double f_hilb, double fs, const double r[4]) {
    memset(h, 0, sizeof(*h));
    double K = tan(PId * f_hilb / fs);
    for (int i = 0; i < 2; i++) {
        double ta = r[2*i] * K, tb = r[2*i+1] * K;
        h->a[i] = (1.0 - ta) / (1.0 + ta);
        h->b[i] = (1.0 - tb) / (1.0 + tb);
    }
}
static inline double hilb_env2(Hilb *h, double x) {
    double va = x, vb = x;
    for (int i = 0; i < 2; i++) {
        double ca = h->a[i], ya = h->xa1[i] + ca * (h->ya1[i] - va);
        h->xa1[i] = va; h->ya1[i] = ya; va = ya;
        double cb = h->b[i], yb = h->xb1[i] + cb * (h->yb1[i] - vb);
        h->xb1[i] = vb; h->yb1[i] = yb; vb = yb;
    }
    return 0.5 * (va * va + vb * vb);
}

static inline double knee_eval(double u, int mode) {
    if (mode == 0) { /* C2 W=6.0 */
        double W = 6.0;
        if (u <= -0.5*W) return 0.0;
        if (u >=  0.5*W) return u;
        double t = (u + 0.5*W) / W;
        return W * (t*t*t - 0.5*t*t*t*t);
    } else if (mode == 1) { /* C2 W=6.5 */
        double W = 6.5;
        if (u <= -0.5*W) return 0.0;
        if (u >=  0.5*W) return u;
        double t = (u + 0.5*W) / W;
        return W * (t*t*t - 0.5*t*t*t*t);
    } else if (mode == 2) { /* Measured 2-segment piecewise linear: max(0, 0.40*(u+1.5), 0.95*u+0.15, u) */
        double y = 0.0;
        double y1 = 0.40 * (u + 1.50);
        double y2 = 0.95 * u + 0.15;
        if (y1 > y) y = y1;
        if (y2 > y) y = y2;
        if (u  > y) y = u;
        return y;
    } else if (mode == 3) { /* 1-segment PWL: max(0, 0.40*(u+1.5), u) */
        double y = 0.0;
        double y1 = 0.40 * (u + 1.50);
        if (y1 > y) y = y1;
        if (u  > y) y = u;
        return y;
    } else if (mode == 4) { /* 2-segment PWL symmetric: max(0, 0.5*(u+1.2), u) */
        double y = 0.0;
        double y1 = 0.50 * (u + 1.20);
        if (y1 > y) y = y1;
        if (u  > y) y = u;
        return y;
    } else { /* Softplus s=0.60 */
        double s = 0.60, z = u / s;
        if (z > 30) return u;
        if (z < -30) return 0.0;
        return s * log1p(exp(z));
    }
}

static vDSP_biquadm_Setup make_lpg(int lpg_mode) {
    double cl[5];
    if (lpg_mode == 0) {
        /* Exact measured best_f32 from lpg_clean_bs{1,4,8}! */
        cl[0] = 1.707000024e-6; cl[1] = 2.0 * cl[0]; cl[2] = cl[0];
        cl[3] = -1.995984793;   cl[4] = 0.995991588;
    } else if (lpg_mode == 1) {
        /* Current Q=0.651 */
        double K = tan(PId * 20.0 / 48000.0), Q = 0.651, d = 1.0 + K/Q + K*K;
        cl[0] = (float)(K*K/d); cl[1] = 2.0f*(float)cl[0]; cl[2] = cl[0];
        cl[3] = (float)(2*(K*K-1)/d); cl[4] = (float)((1 - K/Q + K*K)/d);
    } else {
        /* Current Tone1 Q=0.642 */
        double K = tan(PId * 20.0 / 48000.0), Q = 0.642, d = 1.0 + K/Q + K*K;
        cl[0] = (float)(K*K/d); cl[1] = 2.0f*(float)cl[0]; cl[2] = cl[0];
        cl[3] = (float)(2*(K*K-1)/d); cl[4] = (float)((1 - K/Q + K*K)/d);
    }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float w_in[512], w_out[512];
    for (int i = 0; i < 512; i++) w_in[i] = 1.0f;
    for (int b = 0; b < 48; b++) {
        const float *ins[1] = {w_in}; float *outs[1] = {w_out};
        vDSP_biquadm(s, ins, 1, outs, 1, 512);
    }
    return s;
}

static void load_f32_stereo(const char *path, float *L, float *R, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float *buf = (float *)malloc(2 * n * sizeof(float));
    fread(buf, sizeof(float), 2 * n, f);
    fclose(f);
    for (size_t i = 0; i < n; i++) { L[i] = buf[2*i]; R[i] = buf[2*i+1]; }
    free(buf);
}

static double snr_db(const float *yL, const float *yR, const float *rL, const float *rR,
                     size_t start, size_t end, double *max_out) {
    double se = 0, sr = 0, mx = 0;
    for (size_t i = start; i < end; i++) {
        double eL = (double)yL[i] - rL[i], eR = (double)yR[i] - rR[i];
        se += eL*eL + eR*eR;
        sr += (double)rL[i]*rL[i] + (double)rR[i]*rR[i];
        if (fabs(eL) > mx) mx = fabs(eL);
        if (fabs(eR) > mx) mx = fabs(eR);
    }
    if (max_out) *max_out = mx;
    return 10.0 * log10((sr + 1e-30) / (se + 1e-30));
}

static void run_s8(const float *inL, const float *inR, float *outL, float *outR, size_t N,
                   double f0, double g_max, double ratio, double thresh,
                   int lpg_mode, int knee_mode, double f_hilb_mul, int xf_shape, int xf_len,
                   int lp_init_mode, int box_len, int kp_src, int k_tan, int hop) {
    const double fs = 48000.0;
    const size_t bs = 512;
    Bq sc_lp; bq_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    Hilb hb;
    const double r4[4] = {0.1514, 0.5970, 1.6750, 6.6053};
    hilb_init(&hb, sqrt(20.0 * f0) * f_hilb_mul, fs, r4);
    vDSP_biquadm_Setup lpg_s = make_lpg(lpg_mode);

    double G_max_lin = pow(10.0, g_max / 20.0);
    double K = k_tan ? (2.0 * tan(PId * f0 / fs)) : (2.0 * PId * f0 / fs);
    double kp_old = K / G_max_lin, kp_new = kp_old;
    double zLo = 0, zRo = 0, zLn = 0, zRn = 0;
    int xf_pos = xf_len;
    double inv_xf = 1.0 / (double)(xf_len - 1);

    double g_ring[4096]; double g_sum = 0; int g_idx = 0, g_cnt = 0;
    double slope = 1.0 - 1.0 / ratio;
    double t_lo = thresh - g_max / slope;
    float cur_gt = (float)G_max_lin;
    float gin[512], gout[512];

    for (size_t pos = 0; pos < N; pos += bs) {
        size_t m = (pos + bs <= N) ? bs : (N - pos);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double sc = bq_step(&sc_lp, (double)inL[i] + (double)inR[i]);
            double env2 = hilb_env2(&hb, sc);
            if ((i % (size_t)hop) == 0) {
                double lvl_db = 10.0 * log10(env2 + 1e-30) - 3.010299956639812;
                double clamped = slope * (knee_eval(thresh - lvl_db, knee_mode) -
                                          knee_eval(t_lo - lvl_db, knee_mode));
                cur_gt = (float)pow(10.0, clamped / 20.0);
            }
            gin[k] = cur_gt;
        }
        const float *ins[1] = {gin}; float *outs[1] = {gout};
        vDSP_biquadm(lpg_s, ins, 1, outs, 1, (vDSP_Length)m);

        for (size_t k = 0; k < m; k++) {
            double gv = (kp_src == 0) ? (double)gout[k] : (double)gin[k];
            if (gv < 0.2) gv = 0.2;
            if (g_cnt < box_len) { g_ring[g_idx] = gv; g_sum += gv; g_cnt++; }
            else { g_sum += gv - g_ring[g_idx]; g_ring[g_idx] = gv; }
            g_idx = (g_idx + 1) % box_len;
        }
        if (xf_pos >= xf_len) {
            double g_box = g_sum / (double)g_cnt; if (g_box < 0.2) g_box = 0.2;
            kp_new = K / g_box;
            if (pos == 0) kp_old = kp_new;
            if (lp_init_mode == 0) { zLn = zLo; zRn = zRo; }
            else                   { zLn = 0.0; zRn = 0.0; }
            xf_pos = 0;
        }
        double pb0o = kp_old/(1+kp_old), pa1o = (kp_old-1)/(1+kp_old);
        double pb0n = kp_new/(1+kp_new), pa1n = (kp_new-1)/(1+kp_new);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double G = (double)gout[k]; if (G < 0.2) G = 0.2;
            double xL = inL[i], xR = inR[i];
            double lpLo = pb0o*xL + zLo; zLo = pb0o*xL - pa1o*lpLo;
            double lpRo = pb0o*xR + zRo; zRo = pb0o*xR - pa1o*lpRo;
            double lpL = lpLo, lpR = lpRo;
            if (xf_pos < xf_len) {
                double lpLn = pb0n*xL + zLn; zLn = pb0n*xL - pa1n*lpLn;
                double lpRn = pb0n*xR + zRn; zRn = pb0n*xR - pa1n*lpRn;
                double u = (xf_pos < xf_len - 1) ? ((double)xf_pos * inv_xf) : 1.0;
                double w = (xf_shape == 0) ? (u*u) : (xf_shape == 1 ? u : (3*u*u - 2*u*u*u));
                lpL = (1.0 - w)*lpLo + w*lpLn;
                lpR = (1.0 - w)*lpRo + w*lpRn;
                xf_pos++;
                if (xf_pos >= xf_len) { kp_old = kp_new; zLo = zLn; zRo = zRn; pb0o = pb0n; pa1o = pa1n; }
            }
            outL[i] = (float)(xL + (G - 1.0)*lpL);
            outR[i] = (float)(xR + (G - 1.0)*lpR);
        }
    }
    vDSP_biquadm_DestroySetup(lpg_s);
}

static void run_s15_noar(const float *inL, const float *inR, float *outL, float *outR, size_t N,
                         double f0, double Q, double g_max, double ratio, double thresh,
                         int lpg_mode, int knee_mode) {
    const double fs = 48000.0;
    const size_t bs = 512;
    Bq bp_sc, bp_L, bp_R;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    Hilb hb;
    const double r4[4] = {0.1514, 0.5970, 1.6750, 6.6053};
    hilb_init(&hb, f0, fs, r4);
    vDSP_biquadm_Setup lpg_s = make_lpg(lpg_mode);
    double slope = 1.0 - 1.0 / ratio;
    double max_cut = fabs(g_max);
    double t_hi = thresh + max_cut / slope;
    float cur_gt = 1.0f, gin[512], gout[512];
    for (size_t pos = 0; pos < N; pos += bs) {
        size_t m = (pos + bs <= N) ? bs : (N - pos);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double sc = bq_step(&bp_sc, (double)inL[i] + (double)inR[i]);
            double env2 = hilb_env2(&hb, sc);
            if ((i & 15) == 0) {
                double lvl_db = 10.0 * log10(env2 + 1e-30) - 3.010299956639812;
                double clamped = slope * (knee_eval(lvl_db - thresh, knee_mode) -
                                          knee_eval(lvl_db - t_hi, knee_mode));
                cur_gt = (float)pow(10.0, -clamped / 20.0);
            }
            gin[k] = cur_gt;
        }
        const float *ins[1] = {gin}; float *outs[1] = {gout};
        vDSP_biquadm(lpg_s, ins, 1, outs, 1, (vDSP_Length)m);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double gl = gout[k];
            outL[i] = (float)(inL[i] + (gl - 1.0) * bq_step(&bp_L, inL[i]));
            outR[i] = (float)(inR[i] + (gl - 1.0) * bq_step(&bp_R, inR[i]));
        }
    }
    vDSP_biquadm_DestroySetup(lpg_s);
}

static void run_s15_ar(const float *inL, const float *inR, float *outL, float *outR, size_t N,
                       double f0, double Q, double g_max, double ratio, double thresh,
                       double att_ms, double rel_ms, int lpg_mode, int knee_mode, double c_ar) {
    const double fs = 48000.0;
    const size_t bs = 512;
    Bq bp_sc, bp_L, bp_R;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    vDSP_biquadm_Setup lpg_s = make_lpg(lpg_mode);
    double slope = 1.0 - 1.0 / ratio, max_cut = fabs(g_max), t_hi = thresh + max_cut / slope;
    double dt = (double)bs / fs;
    double a_att = exp(-dt / (c_ar * att_ms * 1e-3));
    double a_rel = exp(-dt / (c_ar * rel_ms * 1e-3));
    double env = 0.0;
    float gin[512], gout[512];
    for (size_t pos = 0; pos < N; pos += bs) {
        size_t m = (pos + bs <= N) ? bs : (N - pos);
        double acc = 0.0;
        for (size_t k = 0; k < m; k++) {
            double sc = bq_step(&bp_sc, (double)inL[pos+k] + (double)inR[pos+k]);
            acc += sc * sc;
        }
        double rms = sqrt(acc / (double)m);
        if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
        else           env = a_rel * env + (1.0 - a_rel) * rms;
        double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
        double clamped = slope * (knee_eval(lvl_db - thresh, knee_mode) -
                                  knee_eval(lvl_db - t_hi, knee_mode));
        float gt = (float)pow(10.0, -clamped / 20.0);
        for (size_t k = 0; k < m; k++) gin[k] = gt;
        const float *ins[1] = {gin}; float *outs[1] = {gout};
        vDSP_biquadm(lpg_s, ins, 1, outs, 1, (vDSP_Length)m);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double gl = gout[k];
            outL[i] = (float)(inL[i] + (gl - 1.0) * bq_step(&bp_L, inL[i]));
            outR[i] = (float)(inR[i] + (gl - 1.0) * bq_step(&bp_R, inR[i]));
        }
    }
    vDSP_biquadm_DestroySetup(lpg_s);
}

int main(void) {
    const size_t N = 613134;
    const char *cap025 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *in025L = malloc(N*4), *in025R = malloc(N*4);
    float *in100L = malloc(N*4), *in100R = malloc(N*4);
    float *refL = malloc(N*4), *refR = malloc(N*4);
    float *ref2L = malloc(N*4), *ref2R = malloc(N*4);
    float *oL = malloc(N*4), *oR = malloc(N*4);
    load_f32_stereo(cap025, in025L, in025R, N);
    load_f32_stereo(cap100, in100L, in100R, N);

    /* 1. Test ALL Tone2 noAR slots (0, 2, 10, 13) + Slot 3 (AR=1) across lpg_mode x knee_mode! */
    /* Wait: load actual slot params from 05_Tone2:
     * Slot 0: f0=1910.46, Q=0.80, g=-6.0, R=2.0, T=-22.5 (let's verify exact params? Better: print exact params first? No, we have Slot 8 exact!)
     */
    double t25 = 0.25 / 0.44221925735473633;
    double f_025 = 400.0 * pow(374.1657409667969 / 400.0, t25);
    double g_025 = 18.0 + t25 * (8.0 - 18.0);
    double f_100 = 360.0, g_100 = 3.5;
    double R8 = 2.5, T8 = -14.695173263549805;

    char p025[512], p100[512];
    snprintf(p025, sizeof(p025), "%s/tone2_s8_v025_ref.f32", dir);
    snprintf(p100, sizeof(p100), "%s/tone2_s8_v100_ref.f32", dir);
    load_f32_stereo(p025, refL, refR, N);
    load_f32_stereo(p100, ref2L, ref2R, N);

    printf("=== Slot 8 (v025 g=%.4f f0=%.4f | v100 g=%.4f f0=%.4f) ===\n", g_025, f_025, g_100, f_100);
    const char *knames[] = {"C2(6.0)", "C2(6.5)", "PWL2(0.40/0.95)", "PWL1(0.40)", "PWL1(0.50)", "Softplus(0.6)"};
    const char *lnames[] = {"lpg_best_f32", "lpg_Q0.651", "lpg_Q0.642"};
    for (int lm = 0; lm < 2; lm++) {
        for (int km = 0; km < 6; km++) {
            double m0, m1;
            run_s8(in025L, in025R, oL, oR, N, f_025, g_025, R8, T8, lm, km, 1.0, 0, 961, 0, 1024, 0, 0, 16);
            double s0 = snr_db(oL, oR, refL, refR, 4096, N, &m0);
            run_s8(in100L, in100R, oL, oR, N, f_100, g_100, R8, T8, lm, km, 1.0, 0, 961, 0, 1024, 0, 0, 16);
            double s1 = snr_db(oL, oR, ref2L, ref2R, 4096, N, &m1);
            printf("  %-13s + %-16s | v025=%6.2f dB (%.5f) | v100=%6.2f dB (%.5f)\n", lnames[lm], knames[km], s0, m0, s1, m1);
        }
    }

    printf("\n=== Slot 8 Architecture Sweep with lpg_best_f32 + PWL2 ===\n");
    struct { const char *n; double fhm; int xfs; int xfl; int lpi; int box; int kps; int ktan; int hop; } sw[] = {
        {"base (fhm=1.0, u^2, 961, zcp, b1024, h16)", 1.0, 0, 961, 0, 1024, 0, 0, 16},
        {"fhm=0.60",                                  0.60,0, 961, 0, 1024, 0, 0, 16},
        {"fhm=0.70",                                  0.70,0, 961, 0, 1024, 0, 0, 16},
        {"fhm=0.80",                                  0.80,0, 961, 0, 1024, 0, 0, 16},
        {"fhm=0.90",                                  0.90,0, 961, 0, 1024, 0, 0, 16},
        {"fhm=1.10",                                  1.10,0, 961, 0, 1024, 0, 0, 16},
        {"xf_shape=linear",                           1.0, 1, 961, 0, 1024, 0, 0, 16},
        {"xf_shape=smoothstep",                       1.0, 2, 961, 0, 1024, 0, 0, 16},
        {"xf_len=960",                                1.0, 0, 960, 0, 1024, 0, 0, 16},
        {"lp_init=ZERO",                              1.0, 0, 961, 1, 1024, 0, 0, 16},
        {"K = 2*tan(pi*f0/fs)",                       1.0, 0, 961, 0, 1024, 0, 1, 16},
        {"hop=1",                                     1.0, 0, 961, 0, 1024, 0, 0,  1},
        {"hop=8",                                     1.0, 0, 961, 0, 1024, 0, 0,  8},
        {"hop=32",                                    1.0, 0, 961, 0, 1024, 0, 0, 32},
    };
    for (int i = 0; i < (int)(sizeof(sw)/sizeof(sw[0])); i++) {
        double m0, m1;
        run_s8(in025L, in025R, oL, oR, N, f_025, g_025, R8, T8, 0, 2, sw[i].fhm, sw[i].xfs, sw[i].xfl, sw[i].lpi, sw[i].box, sw[i].kps, sw[i].ktan, sw[i].hop);
        double s0 = snr_db(oL, oR, refL, refR, 4096, N, &m0);
        run_s8(in100L, in100R, oL, oR, N, f_100, g_100, R8, T8, 0, 2, sw[i].fhm, sw[i].xfs, sw[i].xfl, sw[i].lpi, sw[i].box, sw[i].kps, sw[i].ktan, sw[i].hop);
        double s1 = snr_db(oL, oR, ref2L, ref2R, 4096, N, &m1);
        printf("  %-44s | v025=%6.2f dB (%.5f) | v100=%6.2f dB (%.5f)\n", sw[i].n, s0, m0, s1, m1);
    }
    return 0;
}
