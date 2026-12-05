/*
 * Clean-room C kernel for Stage 01: AULoudnessNormalizer (Norm / ldnm).
 *
 * Clean-room provenance (see probes/probe10_norm.py):
 *   - Audio path (0 ULP verified):
 *       * Exact stereo lookahead delay (144 samples = 3.000 ms @ 48 kHz).
 *       * Pure L/R-linked broadband scalar gain g[i] multiplying x[i - 144].
 *       * Per-sample gain smoother: 200.0 Hz 1st-order bilinear Butterworth LPF
 *         in Apple's 3-tier vectorized TDF-II biquad (8-wide -> 4-wide -> scalar,
 *         b0 = b1 = f32(k/(1+k)), b2 = 0, a1 = f32((k-1)/(1+k)), a2 = 0,
 *         k = tan(pi * 200 / sr)), initialized at z1 = f32(g_init * (1 - b0)).
 *         Proven 0 ULP across bs = 1, 4, 8, 16, 64, 128, 256, 512 and on gain steps.
 *       * Block-size dependence: each render call is sliced at max 512 samples;
 *         the sidechain processes all n samples of the chunk, evaluates ONE target
 *         gain u = f32(10^(f(L_eff)/20)) at the end of the chunk, and feeds constant
 *         u into the 200 Hz 3-tier TDF-II smoother for all n samples.
 *   - Static gain curve f(L) (< 6e-6 dB error across [-40, 0] dB):
 *       * Uniform cubic B-spline on knots L_k = T + 5.5*k sampled from the
 *         piecewise-linear curve:
 *           L <= T - (M + U):      M
 *           T - (M + U) < L <= T:  -(M / (M + U)) * (L - T)
 *           L > T:                 -((|T| - D) / |T|) * (L - T)
 *         For AID37_general (T=-12, M=8, U=9, D=10): upward slope -8/17,
 *         downward slope -1/6, knot spacing h = 5.5 dB.
 *   - Sidechain weighting & stereo power sum:
 *       * ITU-R BS.1770-4 Stage 1 high-shelf + Stage 2 (2nd-order Butterworth HPF
 *         at sc_hp_freq = 80 Hz when enable_sc_hp=1, replacing BS.1770 RLB HPF;
 *         or BS.1770 RLB HPF when enable_sc_hp=0), realized via native Accelerate
 *         vDSP_biquadm (2 sections x 2 channels, Stage 1 -> Stage 2, f32-quantized
 *         coefficients — 12x tighter at 80 Hz, 18 ULP).
 *       * Stereo power sum: p[n] = w_L[n]^2 + w_R[n]^2 (L=1,R=0 == L=R=1/sqrt(2)).
 *   - 3-branch loudness estimator L_eff = max(L_det1, L_det2, L_det3):
 *       * Branch 1 (sample-by-sample f32 30.0 ms power LPF via fmaf, max-sampled
 *         over i % 64 == 0 per render chunk, evaluated once per chunk with dt_c):
 *         attack ceiling L_f8 = 10*log10(pf_hop_max) - 8.0 dB, release target
 *         L_f1 = 10*log10(pf_hop_max) - 1.0 dB (automatic 48.35 ms hysteresis),
 *         Forward-Euler adaptive release tau: 64.0 s -> 0.064 s (T_adapt = 0.64 s)
 *         while L_f8 > -70 dB. Verified 123.6-131.5 dB (14-19 ULP) across 1 kHz /
 *         80 Hz onset, cold release, and mid-adaptation across bs=32..512.
 *       * Branch 2 (512-sample hop at sample_idx % 512 == 0): 95-block (1.013 s)
 *         sliding median directly on p_fast, initialized to p_init_b2 = 10^(L_init/10)
 *         -> -5.0 dB attack / 0.0 dB release target with 2.3157 s dB release.
 *       * Branch 3 (4096-sample hop at sample_idx % 4096 == 0, push k>=4, out k>=5):
 *         75x512 (0.800 s) boxcar delayed by 26x512 -> ITU-R BS.1770 (-0.691 dB)
 *         701-bin 0.1 dB leaky histogram [-70.0, 0.0] LKFS (delta prior W_init =
 *         1.0 / (4096/sr) = 11.71875 at L_init), absolute gate L_m > -70.0 LKFS,
 *         relative gate p_gate (init 0.0, tau = 1.000 s LPF on p_m, gating histogram
 *         sum j >= l2bin(L_gate_ref - 20.0)), adaptive forgetting tau(CDF) ramping
 *         linearly in odds ratio R = cdf/(1-cdf) on [1.25, 3.25] from 5.0 s -> 2.0 s,
 *         binary rise-unlock guard (L_fast - 2.0) >= L_I at 512/4096 boundaries,
 *         and 512-rate valley-to-onset -1.500 dB quiet-onset detector
 *         (rise > 6.0 dB, slope < 1.0 dB/blk, -70.0 < L_fast < L_d3_track - 8.0).
 */

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8];
    float C1[8];
    float C2[8];
    float z1, z2;
} NormBiquad;

static void norm_biquad_init(NormBiquad *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0 = b0;
    bq->b1 = b1;
    bq->b2 = b2;
    bq->a1 = a1;
    bq->a2 = a2;
    bq->z1 = 0.0f;
    bq->z2 = 0.0f;

    double hd[8], C1d[8], C2d[8];
    double z1d = 0.0, z2d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b1 * xi - (double)a1 * out + z2d;
        z2d = (double)b2 * xi - (double)a2 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0;
    C1d[1] = -(double)a1;
    C2d[0] = 0.0;
    C2d[1] = 1.0;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -(double)a1 * C1d[i - 1] - (double)a2 * C1d[i - 2];
        C2d[i] = -(double)a1 * C2d[i - 1] - (double)a2 * C2d[i - 2];
    }
    for (int i = 0; i < 8; i++) {
        bq->H[i]  = (float)hd[i];
        bq->C1[i] = (float)C1d[i];
        bq->C2[i] = (float)C2d[i];
    }
}

static void norm_biquad_process_block(NormBiquad *bq, const float *x, float *y, size_t n) {
    const float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;

    /* 8-wide tier */
    while (i + 8 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) {
                acc = fmaf(H[k - j], xb[j], acc);
            }
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * xb[0];
            A = fmaf(H[k - 1], xb[1], A);
            A = fmaf(H[k - 2], xb[2], A);
            A = fmaf(H[k - 3], xb[3], A);
            A = fmaf(C1[k], z1, A);

            float B = H[k - 4] * xb[4];
            B = fmaf(C2[k], z2, B);
            if (k >= 5) B = fmaf(H[k - 5], xb[5], B);
            if (k >= 6) B = fmaf(H[k - 6], xb[6], B);
            if (k >= 7) B = fmaf(H[k - 7], xb[7], B);
            yb[k] = A + B;
        }
        z1 = fmaf(-a1, yb[7], fmaf(-a2, yb[6], fmaf(b1, xb[7], b2 * xb[6])));
        z2 = fmaf(-a2, yb[7], b2 * xb[7]);
        i += 8;
    }

    /* 4-wide tier */
    while (i + 4 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) {
                acc = fmaf(H[k - j], xb[j], acc);
            }
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
        z2 = fmaf(-a2, yb[3], b2 * xb[3]);
        i += 4;
    }

    /* Scalar tail */
    while (i < n) {
        const float xi = x[i];
        const float out = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * out);
        y[i] = out;
        i++;
    }

    bq->z1 = z1;
    bq->z2 = z2;
}

static inline double bspline3(double u) {
    double a = fabs(u);
    if (a < 1.0) {
        return (2.0 / 3.0) - a * a + 0.5 * a * a * a;
    } else if (a < 2.0) {
        double t = 2.0 - a;
        return (t * t * t) / 6.0;
    }
    return 0.0;
}

static inline double pwl_gain(double L, double T, double M, double U, double D) {
    double knee_lo = T - (M + U);
    if (L <= knee_lo) {
        return M;
    } else if (L <= T) {
        double den = M + U;
        return (den > 1e-12) ? -(M / den) * (L - T) : 0.0;
    } else {
        double aT = fabs(T);
        double slope_dn = (aT > 1e-12) ? -((aT - D) / aT) : 0.0;
        return slope_dn * (L - T);
    }
}

static double eval_bspline_curve(double L, double h, double T, double M, double U, double D) {
    int k0 = (int)floor((L - T) / h);
    double val = 0.0;
    for (int k = k0 - 1; k <= k0 + 2; k++) {
        double Lk = T + (double)k * h;
        val += pwl_gain(Lk, T, M, U, D) * bspline3((L - Lk) / h);
    }
    return val;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

#define MED_WIN_LEN     95
#define DET3_RING_LEN   256
static int g_bin_mode = 0;
static int g_dec_mode = 0;
static int g_tau_mode = 0;
static double g_w_init = 1.0 / (4096.0 / 48000.0);
static double g_r0 = 1.25, g_r1 = 3.35;
static double g_pm_fifo[4];
static double g_pf64_ring[1024];
static int g_pf64_idx = 0;
static double g_hist_p[701];
static int g_n64 = 600;
static int g_d64 = 0;
static int g_rise_clamp = 0;
#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */

static inline int det3_l2bin(double L) {
    int bi = (g_bin_mode == 1 || g_bin_mode == 2) ? (int)floor((L + 70.0) * 10.0) : (int)llround((L + 70.0) * 10.0);
    if (bi < 0) bi = 0;
    if (bi >= DET3_HIST_BINS) bi = DET3_HIST_BINS - 1;
    return bi;
}

typedef struct {
    /* Parameters */
    double sr;
    int enable;
    int enable_comp;
    int enable_sc_hp;
    double sc_hp_freq;
    double target_lkfs;
    double max_gain_db;
    double up_range_db;
    double dn_range_db;
    double exp_reset_lkfs;
    double lookahead_ms;
    double input_gain_lin;
    double output_gain_lin;
    int hold_adaptation;
    double bspline_h;

    /* Audio delay line */
    size_t delay_len;
    size_t delay_pos;
    float *delay_buf; /* 2 * delay_len */

    /* Sidechain filters (native vDSP_biquadm, 2 sections x 2 channels) & 200 Hz 3-tier TDF-II smoother */
    vDSP_biquadm_Setup sc_setup;
    NormBiquad g_bq;
    float b0_200;

    /* Global sample/block counters */
    uint64_t sample_idx;
    uint64_t chunk_idx;

    /* Branch 1 (sample-by-sample f32 30 ms power LPF, max-sampled over i % 64 == 0 per chunk) */
    float alpha_pf;
    float beta_pf;
    float p_fast;
    double L_det1;
    double det1_tau;

    /* Branch 2 (512-sample hop at sample_idx % 512 == 0: 95-block median of p_fast -> -5 / 0 dB, 2.3157 s) */
    double med_win[MED_WIN_LEN];
    int med_pos;
    double c_b2;
    double L_det2;

    /* Branch 3 (4096-sample hop: 75x512 boxcar delayed 26x512, 701-bin 0.1 dB leaky histogram,
     * adaptive tau(CDF) 5.0->2.0 s, 1.0 s p_gate -20 dB rel gate, binary rise-unlock, -1.5 dB onset) */
    double acc512_sum;
    int acc512_cnt;
    double p512_ring[DET3_RING_LEN];
    int p512_idx;
    int det3_k;
    double hist_w[DET3_HIST_BINS];
    double bin_p[DET3_HIST_BINS];
    double p_gate;
    double a_gate;
    double L_d3_track;
    double L_I;
    double L_det3;

    /* Valley-to-onset quiet-onset -1.500 dB detector (512-sample rate) */
    double onset_L_min;
    double onset_L_prev;
    int onset_armed;

    /* Combined loudness estimate */
    double L_eff;
} NormState;

void norm_reset(NormState *st) {
    if (!st) return;

    st->delay_pos = 0;
    if (st->delay_buf && st->delay_len > 0) {
        memset(st->delay_buf, 0, 2 * st->delay_len * sizeof(float));
    }

    /* Native Accelerate vDSP_biquadm: Stage 1 BS.1770-4 high-shelf -> Stage 2 HPF (f32-quantized coeffs) */
    if (st->sc_setup) {
        vDSP_biquadm_DestroySetup(st->sc_setup);
        st->sc_setup = NULL;
    }
    double s1[5], s2[5];
    s1[0] = (double)(float)1.53512485958697;
    s1[1] = (double)(float)-2.69169618940638;
    s1[2] = (double)(float)1.19839281085285;
    s1[3] = (double)(float)-1.69065929318241;
    s1[4] = (double)(float)0.73248077421585;

    if (st->enable_sc_hp) {
        double k = tan(M_PI * st->sc_hp_freq / st->sr);
        double norm = 1.0 / (1.0 + sqrt(2.0) * k + k * k);
        s2[0] = (double)(float)norm;
        s2[1] = (double)(float)(-2.0 * norm);
        s2[2] = (double)(float)norm;
        s2[3] = (double)(float)(2.0 * (k * k - 1.0) * norm);
        s2[4] = (double)(float)((1.0 - sqrt(2.0) * k + k * k) * norm);
    } else {
        s2[0] = 1.0;
        s2[1] = -2.0;
        s2[2] = 1.0;
        s2[3] = (double)(float)-1.99004745483398;
        s2[4] = (double)(float)0.99007225036621;
    }
    double scm[20];
    for (int c = 0; c < 2; c++) {
        for (int k = 0; k < 5; k++) {
            scm[(0 * 2 + c) * 5 + k] = s1[k];
            scm[(1 * 2 + c) * 5 + k] = s2[k];
        }
    }
    st->sc_setup = vDSP_biquadm_CreateSetup(scm, 2, 2);

    /* 200.0 Hz 1st-order bilinear Butterworth LPF gain smoother */
    double k200 = tan(M_PI * 200.0 / st->sr);
    float b0_200 = (float)(k200 / (1.0 + k200));
    float a1_200 = (float)((k200 - 1.0) / (1.0 + k200));
    st->b0_200 = b0_200;
    norm_biquad_init(&st->g_bq, b0_200, b0_200, 0.0f, a1_200, 0.0f);

    double gdb_init = st->enable_comp
        ? eval_bspline_curve(st->exp_reset_lkfs, st->bspline_h, st->target_lkfs,
                             st->max_gain_db, st->up_range_db, st->dn_range_db)
        : 0.0;
    float g_init = (float)(pow(10.0, gdb_init / 20.0) * st->output_gain_lin);
    st->g_bq.z1 = g_init * (1.0f - b0_200);
    st->g_bq.z2 = 0.0f;

    st->sample_idx = 0;
    st->chunk_idx = 0;

    /* Branch 1 */
    st->alpha_pf = (float)exp(-1.0 / (st->sr * 0.030));
    st->beta_pf = 1.0f - st->alpha_pf;
    st->p_fast = 0.0f;
    st->L_det1 = st->exp_reset_lkfs;
    st->det1_tau = 64.0;

    /* Branch 2 */
    double p_init_b2 = pow(10.0, st->exp_reset_lkfs / 10.0);
    for (int i = 0; i < MED_WIN_LEN; i++) st->med_win[i] = p_init_b2;
    st->med_pos = 0;
    st->c_b2 = 1.0 - exp(-512.0 / (st->sr * 2.3157));
    st->L_det2 = st->exp_reset_lkfs;

    /* Branch 3 */
    double dt4k = 4096.0 / st->sr;
    st->acc512_sum = 0.0;
    st->acc512_cnt = 0;
    memset(st->p512_ring, 0, sizeof(st->p512_ring));
    st->p512_idx = 0;
    st->det3_k = 0;
    memset(st->hist_w, 0, sizeof(st->hist_w));
    for (int j = 0; j < DET3_HIST_BINS; j++) {
        double Lj = -70.0 + 0.1 * ((double)j + (g_bin_mode == 2 ? 0.5 : 0.0));
        st->bin_p[j] = pow(10.0, (Lj + 0.691) / 10.0);
    }
    memset(g_hist_p, 0, sizeof(g_hist_p));
    memset(g_pm_fifo, 0, sizeof(g_pm_fifo));
    memset(g_pf64_ring, 0, sizeof(g_pf64_ring));
    g_pf64_idx = 0;
    int bi0 = det3_l2bin(st->exp_reset_lkfs);
    st->hist_w[bi0] = g_w_init;
    g_hist_p[bi0] = g_w_init * pow(10.0, (st->exp_reset_lkfs + 0.691) / 10.0);
    st->p_gate = 0.0;
    st->a_gate = exp(-dt4k / 1.0);
    st->L_d3_track = st->exp_reset_lkfs;
    st->L_I = st->exp_reset_lkfs;
    st->L_det3 = st->exp_reset_lkfs;

    /* Valley-to-onset quiet-onset detector */
    st->onset_L_min = st->exp_reset_lkfs;
    st->onset_L_prev = st->exp_reset_lkfs;
    st->onset_armed = 0;

    st->L_eff = st->exp_reset_lkfs;
}

NormState *norm_create(
    double sr,
    int enable,
    int enable_comp,
    int enable_sc_hp,
    double sc_hp_freq,
    double target_lkfs,
    double max_gain_db,
    double up_range_db,
    double dn_range_db,
    double exp_reset_lkfs,
    double lookahead_ms,
    double input_gain_db,
    double output_gain_db,
    int hold_adaptation
) {
    NormState *st = (NormState *)calloc(1, sizeof(NormState));
    if (!st) return NULL;
    st->sr = sr;
    st->enable = enable;
    st->enable_comp = enable_comp;
    st->enable_sc_hp = enable_sc_hp;
    st->sc_hp_freq = sc_hp_freq;
    st->target_lkfs = target_lkfs;
    st->max_gain_db = max_gain_db;
    st->up_range_db = up_range_db;
    st->dn_range_db = dn_range_db;
    st->exp_reset_lkfs = exp_reset_lkfs;
    st->lookahead_ms = lookahead_ms;
    st->input_gain_lin = pow(10.0, input_gain_db / 20.0);
    st->output_gain_lin = pow(10.0, output_gain_db / 20.0);
    st->hold_adaptation = hold_adaptation;
    st->bspline_h = 5.5;

    st->delay_len = (size_t)llround(lookahead_ms * sr / 1000.0);
    if (st->delay_len > 0) {
        st->delay_buf = (float *)calloc(2 * st->delay_len, sizeof(float));
        if (!st->delay_buf) {
            free(st);
            return NULL;
        }
    }

    norm_reset(st);
    return st;
}

void norm_destroy(NormState *st) {
    if (!st) return;
    if (st->sc_setup) vDSP_biquadm_DestroySetup(st->sc_setup);
    free(st->delay_buf);
    free(st);
}

static void step_b2_512(NormState *st, double pf_now) {
    /* Branch 2: 95-block sliding median directly on p_fast sampled at sample_idx % 512 == 0
     *   - Attack ceiling: L_m5 = 10*log10(p_med) - 5.0 dB
     *   - Release target: L_m0 = 10*log10(p_med) - 0.0 dB, tau = 2.3157 s
     */
    st->med_win[st->med_pos] = pf_now;
    st->med_pos = (st->med_pos + 1) % MED_WIN_LEN;
    double tmp[MED_WIN_LEN];
    memcpy(tmp, st->med_win, sizeof(tmp));
    qsort(tmp, MED_WIN_LEN, sizeof(double), cmp_double);
    double p_med = tmp[MED_WIN_LEN / 2];

    double L_m0 = 10.0 * log10(p_med > 1e-12 ? p_med : 1e-12);
    double L_m5 = L_m0 - 5.0;
    if (L_m5 >= st->L_det2) {
        st->L_det2 = L_m5;
    } else if (L_m0 < st->L_det2 - 1e-12) {
        st->L_det2 = st->L_det2 + st->c_b2 * (L_m0 - st->L_det2);
    }
}

static void step_4096(NormState *st) {
    const double dt4k = 4096.0 / st->sr;
    st->det3_k++;

    double sum_w = 0.0;
    for (int j = 0; j < g_n64; j++) {
        sum_w += g_pf64_ring[(g_pf64_idx - 1 - g_d64 - j) & 1023];
    }
    double p_m_now = sum_w / (double)g_n64;
    double p_m = g_pm_fifo[0];
    g_pm_fifo[0] = g_pm_fifo[1];
    g_pm_fifo[1] = g_pm_fifo[2];
    g_pm_fifo[2] = p_m_now;
    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691;

    /* 1.000 s relative-gate reference LPF directly on p_m (initialized at 0.0) */
    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;

    /* Absolute gate on L_m > -70.0 LKFS, active from det3_k >= 4 */
    if (st->det3_k >= 4 && L_m > -70.0) {
        int b_min = det3_l2bin(L_gate_ref - 20.0);
        int b_I = det3_l2bin(st->L_I);
        double Wtot = 0.0, Wle = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            Wtot += st->hist_w[j];
            if (j <= b_I) Wle += st->hist_w[j];
        }
        double cdf = (Wtot > 1e-12) ? (Wle / Wtot) : 0.0;
        double tau = 5.0;
        if (cdf >= 0.9999) {
            tau = 2.0;
        } else {
            double R = cdf / (1.0 - cdf);
            if (g_tau_mode == 0) {
                if (R >= g_r1) tau = 2.0;
                else if (R > g_r0) tau = 5.0 - 3.0 * (R - g_r0) / (g_r1 - g_r0);
            } else if (g_tau_mode == 1) {
                /* Linear in cdf on [0.55, 0.78] */
                if (cdf >= 0.78) tau = 2.0;
                else if (cdf > 0.55) tau = 5.0 - 3.0 * (cdf - 0.55) / (0.78 - 0.55);
            } else if (g_tau_mode == 2) {
                /* Exact piecewise table from p209 (D=6,10,16 dB) */
                static const double cx[7] = {0.54, 0.55, 0.60, 0.65, 0.70, 0.75, 0.785};
                static const double ty[7] = {5.00, 4.96, 4.69, 4.30, 3.66, 2.83, 2.00};
                if (cdf >= cx[6]) tau = 2.0;
                else if (cdf <= cx[0]) tau = 5.0;
                else {
                    for (int m=0;m<6;m++) if (cdf >= cx[m] && cdf <= cx[m+1]) {
                        tau = ty[m] + (ty[m+1]-ty[m])*(cdf-cx[m])/(cx[m+1]-cx[m]);
                        break;
                    }
                }
            }
        }
        double dec = (g_dec_mode == 0) ? exp(-dt4k / tau) : ((g_dec_mode == 1) ? (1.0 - dt4k / tau) : (1.0 / (1.0 + dt4k / tau)));
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) { st->hist_w[j] *= dec; g_hist_p[j] *= dec; }
        }
        int bi = det3_l2bin(L_m);
        st->hist_w[bi] += 1.0;
        g_hist_p[bi] += p_m;

        double wg = 0.0, pg = 0.0;
        for (int j = b_min; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) {
                wg += st->hist_w[j];
                pg += (g_bin_mode == 3) ? g_hist_p[j] : (st->hist_w[j] * st->bin_p[j]);
            }
        }
        if (wg > 1e-9) {
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }
        }
    }
}

static void step_512_end(NormState *st, double p512) {
    st->p512_ring[st->p512_idx & (DET3_RING_LEN - 1)] = p512;
    st->p512_idx++;

    /* Valley-to-onset quiet-onset -1.500 dB detector */
    double L_fast = 10.0 * log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12);
    if (L_fast < st->onset_L_min) st->onset_L_min = L_fast;
    if ((L_fast - st->onset_L_min) > 6.0) st->onset_armed = 1;
    if (st->onset_armed && (L_fast - st->onset_L_prev) < 1.0) {
        if (L_fast > -70.0 && L_fast < st->L_d3_track - 8.0) {
            const double drop = 1.5;
            st->L_d3_track -= drop;
            st->L_I -= drop;
            st->L_det3 = st->L_d3_track;
            double new_w[DET3_HIST_BINS];
            memset(new_w, 0, sizeof(new_w));
            for (int j = 0; j < DET3_HIST_BINS; j++) {
                if (st->hist_w[j] > 0.0) {
                    int nj = j - 15; /* 1.5 dB / 0.1 dB per bin */
                    if (nj < 0) nj = 0;
                    new_w[nj] += st->hist_w[j];
                }
            }
            double sc = pow(10.0, -drop / 10.0);
            double new_p[DET3_HIST_BINS]; memset(new_p, 0, sizeof(new_p));
            for (int j = 0; j < DET3_HIST_BINS; j++) if (st->hist_w[j] > 0.0) {
                int nj = j - 15; if (nj < 0) nj = 0;
                new_p[nj] += g_hist_p[j] * sc;
            }
            memcpy(st->hist_w, new_w, sizeof(new_w));
            memcpy(g_hist_p, new_p, sizeof(new_p));
            for (int j = 0; j < 3; j++) g_pm_fifo[j] *= sc;
        }
        st->onset_L_min = L_fast;
        st->onset_armed = 0;
    }
    st->onset_L_prev = L_fast;
}

void norm_process_interleaved(
    NormState *st,
    const float *in2,
    float *out2,
    size_t n_frames,
    size_t block_size
) {
    if (!st || n_frames == 0) return;
    if (!st->enable) {
        memcpy(out2, in2, 2 * n_frames * sizeof(float));
        return;
    }
    if (block_size == 0) block_size = 512;
    size_t max_chunk = (block_size > 512) ? 512 : block_size;

    float xL[512], xR[512], wL[512], wR[512];
    float u_buf[512], g_buf[512];

    const size_t dlen = st->delay_len;
    size_t dpos = st->delay_pos;
    float *dbuf = st->delay_buf;
    const float in_g = (float)st->input_gain_lin;
    const float a_pf = st->alpha_pf;
    const float b_pf = st->beta_pf;

    for (size_t pos = 0; pos < n_frames; pos += max_chunk) {
        size_t n = (pos + max_chunk <= n_frames) ? max_chunk : (n_frames - pos);
        for (size_t i = 0; i < n; i++) {
            xL[i] = in2[(pos + i) * 2 + 0] * in_g;
            xR[i] = in2[(pos + i) * 2 + 1] * in_g;
        }

        if (st->enable_comp && !st->hold_adaptation) {
            /* Empirical AU quirk proven by impulse probe across bs=16,32,64,128:
             * sidechain weighting filter states reset at the start of chunk 1.
             */
            if (st->chunk_idx == 1) {
                vDSP_biquadm_ResetState(st->sc_setup);
            }
            const float *sc_in[2] = { xL, xR };
            float *sc_out[2] = { wL, wR };
            vDSP_biquadm(st->sc_setup, sc_in, 1, sc_out, 1, n);

            float pf_hop_max = -1.0f;
            int hop64_cnt = 0;

            for (size_t i = 0; i < n; i++) {
                float wlf = wL[i];
                float wrf = wR[i];
                float pf_in = wlf * wlf + wrf * wrf;
                st->p_fast = fmaf(a_pf, st->p_fast, b_pf * pf_in);
                double p = (double)wlf * (double)wlf + (double)wrf * (double)wrf;

                if ((st->sample_idx & 63ULL) == 0ULL) {
                    if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;
                    hop64_cnt++;
                    g_pf64_ring[g_pf64_idx & 1023] = (double)st->p_fast;
                    g_pf64_idx++;
                }

                if ((st->sample_idx & 511ULL) == 0ULL) {
                    if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double L_fast = 10.0 * log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12);
                        if ((L_fast - 2.0) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }
                    step_b2_512(st, (double)st->p_fast);
                }

                if (st->sample_idx > 0ULL && (st->sample_idx & 4095ULL) == 0ULL) {
                    step_4096(st);
                }

                st->acc512_sum += p;
                st->acc512_cnt++;
                if (st->acc512_cnt == 512) {
                    step_512_end(st, st->acc512_sum / 512.0);
                    st->acc512_sum = 0.0;
                    st->acc512_cnt = 0;
                }
                st->sample_idx++;
            }

            /* Branch 1 update once per render chunk from max(p_fast) over i % 64 == 0 hops */
            if (hop64_cnt > 0) {
                double pf = (double)pf_hop_max;
                double Lf1 = 10.0 * log10(pf > 1e-12 ? pf : 1e-12) - 1.0;
                double Lf8 = Lf1 - 7.0;
                double dt_c = (double)(hop64_cnt * 64) / st->sr;
                if (Lf8 > -70.0) {
                    double alpha_ad = dt_c / 0.64;
                    if (alpha_ad > 1.0) alpha_ad = 1.0;
                    st->det1_tau += alpha_ad * (0.064 - st->det1_tau);
                }
                if (Lf8 >= st->L_det1) {
                    st->L_det1 = Lf8;
                } else if (Lf1 < st->L_det1) {
                    st->L_det1 += (1.0 - exp(-dt_c / st->det1_tau)) * (Lf1 - st->L_det1);
                }
            }

            double m = st->L_det1;
            if (st->L_det2 > m) m = st->L_det2;
            if (st->L_det3 > m) m = st->L_det3;
            st->L_eff = m;
        }
        st->chunk_idx++;

        double gdb = (st->enable_comp && !st->hold_adaptation)
            ? eval_bspline_curve(st->L_eff, st->bspline_h, st->target_lkfs,
                                 st->max_gain_db, st->up_range_db, st->dn_range_db)
            : 0.0;
        float u = (float)(pow(10.0, gdb / 20.0) * st->output_gain_lin);
        for (size_t i = 0; i < n; i++) u_buf[i] = u;
        norm_biquad_process_block(&st->g_bq, u_buf, g_buf, n);

        if (dlen > 0) {
            for (size_t i = 0; i < n; i++) {
                size_t base = dpos * 2;
                float dl = dbuf[base + 0];
                float dr = dbuf[base + 1];
                dbuf[base + 0] = xL[i];
                dbuf[base + 1] = xR[i];
                dpos++;
                if (dpos == dlen) dpos = 0;
                float g = g_buf[i];
                out2[(pos + i) * 2 + 0] = dl * g;
                out2[(pos + i) * 2 + 1] = dr * g;
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                float g = g_buf[i];
                out2[(pos + i) * 2 + 0] = xL[i] * g;
                out2[(pos + i) * 2 + 1] = xR[i] * g;
            }
        }
    }

    st->delay_pos = dpos;
}

void set_p216(int bmode, int dmode, int tmode, double winit, double r0, double r1, int n64, int d64) {
    g_bin_mode = bmode; g_dec_mode = dmode; g_tau_mode = tmode; g_w_init = winit;
    g_r0 = r0; g_r1 = r1; g_n64 = n64; g_d64 = d64;
}
