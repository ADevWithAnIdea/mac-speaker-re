/*
 * Clean-room C kernel for Stage 01: AULoudnessNormalizer (Norm / ldnm).
 *
 * Clean-room provenance (see probes/probe10_norm.py and probes/probe_norm_close.py):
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
 *         gain u via Accelerate vvexpf(f(L_eff) * f32(ln(10)/20)) at the end of
 *         the chunk (whereas reset g_init uses scalar expf), and feeds constant u
 *         into the 200 Hz 3-tier TDF-II smoother for all n samples.
 *   - Static gain curve f(L) (0 ULP verified across knots and 0.5 u_dB static scans):
 *       * Uniform cubic B-spline on fixed float32 grid L_k = -100.0f + k * 5.5f
 *         with left-to-right FMA Horner evaluation (FP_CONTRACT ON), sampled from
 *         the piecewise-linear curve:
 *           L <= T - (M + U):      M
 *           T - (M + U) < L <= T:  -(M / (M + U)) * (L - T)
 *           L > T:                 -((|T| - D) / |T|) * (L - T)
 *         For AID37_general (T=-12, M=8, U=9, D=10): upward slope -8/17,
 *         downward slope -1/6, knot spacing h = 5.5 dB.
 *   - Sidechain weighting & shared 30.0 ms power LPF (ALL 3 branches share p_fast):
 *       * ITU-R BS.1770-4 Stage 1 high-shelf -> Stage 2 (80 Hz 2nd-order Butterworth
 *         HPF when enable_sc_hp=1, or BS.1770 RLB HPF when enable_sc_hp=0), realized
 *         via native Accelerate vDSP_biquadm (2 sections x 2 channels, f32-quantized
 *         coefficients), reset at chunk_idx == 1.
 *       * Stereo power sum: p[n] = w_L[n]^2 + w_R[n]^2 (floored at 1e-12f).
 *       * Shared 30.0 ms 1-pole power LPF p_fast realized via native Accelerate
 *         vDSP_biquadm (1 section x 1 channel, b0 = 1 - a_pf, a1 = -a_pf,
 *         a_pf = f32(exp(-1/(sr*0.030)))), pre-charged at reset to 1.0e-7f (-70 dB).
 *   - 3-branch loudness estimator L_eff = max(L_det1, L_det2, L_det3):
 *       * Branch 1 (0 ULP verified across bs=64, 128, 256, 512): max(p_fast) over
 *         sample_idx % 64 == 0 per render chunk -> vDSP_vdbcon -> attack ceiling
 *         L_f8 = L_pf_max - 8.0f, release target L_f1 = L_pf_max - 1.0f; adaptive
 *         release time constant tau = 0.064f * u where dimensionless multiplier u
 *         relaxes from 1000.0f -> 1.0f via FMA u = fmaf(ad, 1.0f - u, u) with
 *         ad = (hop64_cnt * 64) / f32(0.64 * sr) while L_f8 > -70.0f, and release
 *         L1 += (1.0f - expf(-dt_c / (0.064f * u))) * (L_f1 - L1).
 *       * Branch 2 (0 ULP verified): 512-sample hop at sample_idx % 512 == 0,
 *         95-block (1.013 s) sliding median on p_fast initialized to 10^(L_init/10)
 *         -> vDSP_vdbcon -> -5.0f attack / 0.0f release with exact float32 pole
 *         a_b2 = 0.9954049587249756f (0x3f7ed2dc), FMA release update.
 *       * Branch 3 (4096-sample hop at sample_idx % 4096 == 0, push k>=4, out k>=5):
 *         Exact 0.8000 s (600 x 64-sample hops, pf64_ring initialized to 1.0e-7)
 *         boxcar of p_fast -> 3-slot 4096-sample FIFO (pm_fifo[3]) -> ITU-R BS.1770
 *         (-0.691 dB) 1001-bin 0.1 dB float32 leaky histogram [-100.0, 0.0] LKFS
 *         bin index 1000 + llround(L * 10.01); 11-bin boxcar prior hist_w[b0-5..b0+5]
 *         = 1.0f). Bin power table bin_p[1001] constructed via 16-byte-aligned
 *         vDSP_vramp(-100.0f, 0.1f, L_arr, 1, 1001) -> vDSP_vsmsa(L_arr, k_ln10_10,
 *         0.691f * k_ln10_10) -> scalar expf. Gated sum via vDSP_sve (wg) and
 *         vDSP_dotpr (pg) -> non-FMA L_I = 10.0f * log10f(pg / wg) - 0.691f;
 *         gated 1.000 s p_gate (-20 dB relative gate); ungated CDF adaptive forgetting
 *         in float32: db = 10.0f * log10f(Rf), tau = fmaf(-0x3df5c235, db * db, 5.0f)
 *         for Rf in (1, sqrt(10)) -> df = expf((float)(-dt4k / (double)tau)) applied
 *         via vDSP_vsmul; rise-unlock guard (vDSP_vdbcon for L_fast_prev) and
 *         per-chunk valley-to-onset -1.500 dB quiet-onset detector.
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

#pragma STDC FP_CONTRACT ON
static inline float pwl_gain_f32(float L, float T, float M, float U, float D) {
    float knee_lo = T - (M + U);
    if (L <= knee_lo) {
        return M;
    } else if (L <= T) {
        float den = M + U;
        return (den > 1e-12f) ? -M * (L - T) / den : 0.0f;
    } else {
        float aT = fabsf(T);
        if (aT <= 1e-12f) return 0.0f;
        float s = (T + D) / (-T);
        return fmaf(s, L, -s * T);
    }
}

/* Uniform cubic B-spline on fixed float32 grid L_k = -100.0f + k * h (h = 5.5f).
 * Clean-room verified 148/149 (99.3%) 0 ULP across M, AID37 (38/38 0 ULP), exact-slope (37/37), and T=-13.
 */
static float eval_bspline_curve_f32(float L, float h, float T, float M, float U, float D) {
    float x = (L + 100.0f) * (1.0f / h);
    int k0 = (int)floorf(x);
    float t = x - (float)k0;

    float c[4];
    for (int i = 0; i < 4; i++) {
        float Lk = -100.0f + (float)(k0 - 1 + i) * h;
        c[i] = pwl_gain_f32(Lk, T, M, U, D);
    }

    const float inv6 = 1.0f / 6.0f;
    const float two3 = 2.0f / 3.0f;
    float a3 = -inv6 * c[0] + 0.5f * c[1] - 0.5f * c[2] + inv6 * c[3];
    float a2 = 0.5f * c[0] - c[1] + 0.5f * c[2];
    float a1 = 0.5f * c[2] - 0.5f * c[0];
    float a0 = inv6 * c[0] + two3 * c[1] + inv6 * c[2];
    return ((a3 * t + a2) * t + a1) * t + a0;
}
#pragma STDC FP_CONTRACT OFF

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

#define MED_WIN_LEN     95
#define DET3_PF64_RING  1024
#define DET3_BOX64_LEN  600 /* 600 * 64 = 38400 samples = 0.8000 s @ 48 kHz */
#define DET3_FIFO_LEN   3   /* 3 x 4096-sample FIFO queue after 0.800 s boxcar */
#define DET3_HIST_BINS  1001 /* -100.0 .. 0.0 LKFS in 0.1 dB bins */

static inline int det3_l2bin(double L) {
    int bi = 1000 + (int)llround(L * 10.01);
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

    /* Sidechain filters (native vDSP_biquadm: 2x2 weighting + 1x1 30 ms p_fast LPF) & 200 Hz smoother */
    vDSP_biquadm_Setup sc_setup;
    vDSP_biquadm_Setup pf_setup;
    NormBiquad g_bq;
    float b0_200;

    /* Global sample/block counters */
    uint64_t sample_idx;
    uint64_t chunk_idx;

    /* Branch 1 (30 ms power LPF via vDSP_biquadm, max-sampled over i % 64 == 0 per chunk) */
    float p_fast;
    double L_det1;
    float det1_tau_mult; /* dimensionless [1000.0f -> 1.0f], tau = 0.064f * det1_tau_mult */

    /* Branch 2 (512-sample hop at sample_idx % 512 == 0: 95-block median of p_fast -> -5 / 0 dB, 2.31601 s) */
    double med_win[MED_WIN_LEN];
    int med_pos;
    double c_b2;
    double L_det2;

    /* Branch 3 (4096-sample hop: 0.800 s 600x64 boxcar of p_fast -> 3-slot FIFO -> 1001-bin 0.1 dB
     * float32 leaky histogram, ungated-CDF adaptive tau 5.0->2.0 s, gated 1.0 s p_gate -20 dB rel gate,
     * rise-unlock + crossing clamp, and per-chunk -1.500 dB quiet-onset detector) */
    double pf64_ring[DET3_PF64_RING];
    int pf64_idx;
    double pm_fifo[DET3_FIFO_LEN];
    int pm_valid[DET3_FIFO_LEN];
    int det3_k;
    __attribute__((aligned(64))) float hist_w[DET3_HIST_BINS];
    __attribute__((aligned(64))) float bin_p[DET3_HIST_BINS];
    double p_gate;
    double a_gate;
    double L_d3_track;
    double L_I;
    double L_det3;

    /* Valley-to-onset quiet-onset -1.500 dB detector (per render chunk) */
    double onset_L_min;
    double onset_L_prev;
    int onset_armed;
    int det3_has_run;
    double onset_sub512_dip;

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

    /* Shared 30.0 ms 1-pole power LPF via native vDSP_biquadm, pre-charged to exact -70.0 LKFS */
    if (st->pf_setup) {
        vDSP_biquadm_DestroySetup(st->pf_setup);
        st->pf_setup = NULL;
    }
    float a_pf_f = (float)exp(-1.0 / (st->sr * 0.030));
    float b_pf_f = 1.0f - a_pf_f;
    double pfc[5] = { (double)b_pf_f, 0.0, 0.0, -(double)a_pf_f, 0.0 };
    st->pf_setup = vDSP_biquadm_CreateSetup(pfc, 1, 1);
    float pf_init = 1.0e-7f; /* -70.0 dB */
    float x_pre[1] = { pf_init / b_pf_f };
    float y_pre[1] = { 0.0f };
    const float *pi[1] = { x_pre };
    float *po[1] = { y_pre };
    vDSP_biquadm(st->pf_setup, pi, 1, po, 1, 1);

    /* 200.0 Hz 1st-order bilinear Butterworth LPF gain smoother */
    double k200 = tan(M_PI * 200.0 / st->sr);
    float b0_200 = (float)(k200 / (1.0 + k200));
    float a1_200 = (float)((k200 - 1.0) / (1.0 + k200));
    st->b0_200 = b0_200;
    norm_biquad_init(&st->g_bq, b0_200, b0_200, 0.0f, a1_200, 0.0f);

    float gdb_init = (st->enable_comp && !st->hold_adaptation)
        ? eval_bspline_curve_f32((float)st->exp_reset_lkfs, (float)st->bspline_h, (float)st->target_lkfs,
                                 (float)st->max_gain_db, (float)st->up_range_db, (float)st->dn_range_db)
        : 0.0f;
    float g_init = expf(gdb_init * (float)(M_LN10 / 20.0)) * (float)st->output_gain_lin;
    st->g_bq.z1 = fmaf(-a1_200, g_init, b0_200 * g_init);
    st->g_bq.z2 = 0.0f;

    st->sample_idx = 0;
    st->chunk_idx = 0;

    /* Branch 1 */
    st->p_fast = pf_init;
    st->L_det1 = st->exp_reset_lkfs;
    st->det1_tau_mult = 1000.0f;

    /* Branch 2 */
    double p_init_b2 = pow(10.0, st->exp_reset_lkfs / 10.0);
    for (int i = 0; i < MED_WIN_LEN; i++) st->med_win[i] = p_init_b2;
    st->med_pos = 0;
    st->c_b2 = 1.0 - (double)0.9954049587249756f; /* 1 - f32(0x3f7ed2dc): 0/51200 diffs on Branch 2 release */
    st->L_det2 = st->exp_reset_lkfs;

    /* Branch 3 */
    double dt4k = 4096.0 / st->sr;
    for (int i = 0; i < DET3_PF64_RING; i++) st->pf64_ring[i] = (double)pf_init;
    st->pf64_idx = 0;
    memset(st->pm_fifo, 0, sizeof(st->pm_fifo));
    memset(st->pm_valid, 0, sizeof(st->pm_valid));
    st->det3_k = 0;
    memset(st->hist_w, 0, sizeof(st->hist_w));
    {
        /* 16-byte-aligned vDSP_vramp(-100.0f, 0.1f, 1001) + vDSP_vsmsa + scalar expf */
        __attribute__((aligned(64))) float L_arr[DET3_HIST_BINS];
        __attribute__((aligned(64))) float x_arr[DET3_HIST_BINS];
        __attribute__((aligned(64))) float p_arr[DET3_HIST_BINS];
        float s0 = -100.0f, inc = 0.1f;
        vDSP_vramp(&s0, &inc, L_arr, 1, DET3_HIST_BINS);
        float k_ln10_10 = (float)(M_LN10 / 10.0);
        float c_off = 0.691f * k_ln10_10;
        vDSP_vsmsa(L_arr, 1, &k_ln10_10, &c_off, x_arr, 1, DET3_HIST_BINS);
        for (int k = 0; k < DET3_HIST_BINS; k++) {
            p_arr[k] = expf(x_arr[k]);
        }
        memcpy(st->bin_p, p_arr, sizeof(p_arr));
    }
    int b0 = det3_l2bin(st->exp_reset_lkfs);
    for (int d = -5; d <= 5; d++) {
        int bj = b0 + d;
        if (bj >= 0 && bj < DET3_HIST_BINS) st->hist_w[bj] = 1.0f;
    }
    st->p_gate = 0.0;
    st->a_gate = exp(-dt4k / 1.0);
    st->L_d3_track = st->exp_reset_lkfs;
    st->L_I = st->exp_reset_lkfs;
    st->L_det3 = st->exp_reset_lkfs;

    /* Valley-to-onset quiet-onset detector */
    st->onset_L_min = st->exp_reset_lkfs;
    st->onset_L_prev = st->exp_reset_lkfs;
    st->onset_armed = 0;
    st->det3_has_run = 0;
    st->onset_sub512_dip = 0.0;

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
    if (st->pf_setup) vDSP_biquadm_DestroySetup(st->pf_setup);
    free(st->delay_buf);
    free(st);
}

static void step_b2_512(NormState *st, double pf_now) {
    /* Branch 2: 95-block sliding median directly on p_fast sampled at sample_idx % 512 == 0
     *   - Attack ceiling: L_m5 = 10*log10(p_med) - 5.0 dB
     *   - Release target: L_m0 = 10*log10(p_med) - 0.0 dB, tau = 2.31601 s
     */
    st->med_win[st->med_pos] = pf_now;
    st->med_pos = (st->med_pos + 1) % MED_WIN_LEN;
    double tmp[MED_WIN_LEN];
    memcpy(tmp, st->med_win, sizeof(tmp));
    qsort(tmp, MED_WIN_LEN, sizeof(double), cmp_double);
    double p_med = tmp[MED_WIN_LEN / 2];

    float one_b2 = 1.0f, pm_f = (float)p_med, L_m0_f = 0.0f;
    vDSP_vdbcon(&pm_f, 1, &one_b2, &L_m0_f, 1, 1, 0);
    float L_m5_f = L_m0_f - 5.0f;
    float L2_f = (float)st->L_det2;
    if (L_m5_f >= L2_f) {
        L2_f = L_m5_f;
    } else if (L_m0_f < L2_f) {
        const float a_b2 = 0.9954049587249756f; /* 0x3f7ed2dc */
        L2_f = fmaf(1.0f - a_b2, L_m0_f - L2_f, L2_f);
    }
    st->L_det2 = (double)L2_f;
}

static void step_4096(NormState *st) {
    const double dt4k = 4096.0 / st->sr;
    st->det3_k++;

    /* Exact 0.8000 s (600 x 64-sample hops) boxcar of p_fast -> 3-slot 4096-sample FIFO */
    double sum_w = 0.0;
    for (int j = 0; j < DET3_BOX64_LEN; j++) {
        int idx = (st->pf64_idx - 1 - j) & (DET3_PF64_RING - 1);
        sum_w += st->pf64_ring[idx];
    }
    double p_m_now = sum_w / (double)DET3_BOX64_LEN;
    double L_m_now = 10.0 * log10(p_m_now > 1e-18 ? p_m_now : 1e-18) - 0.691;
    int valid_now = (L_m_now > -70.0) ? 1 : 0;
    double p_m = st->pm_fifo[0];
    int valid = st->pm_valid[0];
    for (int j = 0; j < DET3_FIFO_LEN - 1; j++) {
        st->pm_fifo[j] = st->pm_fifo[j + 1];
        st->pm_valid[j] = st->pm_valid[j + 1];
    }
    st->pm_fifo[DET3_FIFO_LEN - 1] = p_m_now;
    st->pm_valid[DET3_FIFO_LEN - 1] = valid_now;

    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691;

    /* Absolute gate checked at push time (L_m_now > -70.0 LKFS), active from det3_k >= 4 */
    if (st->det3_k >= 4 && valid) {
        /* Gated 1.000 s relative-gate reference LPF on delayed p_m (initialized at 0.0) */
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
        double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;

        int b_min = det3_l2bin(L_gate_ref - 20.0);
        st->hist_w[det3_l2bin(L_m)] += 1.0f;

        float wg = 0.0f, pg = 0.0f;
        vDSP_sve(st->hist_w + b_min, 1, &wg, (vDSP_Length)(DET3_HIST_BINS - b_min));
        vDSP_dotpr(st->hist_w + b_min, 1, st->bin_p + b_min, 1, &pg, (vDSP_Length)(DET3_HIST_BINS - b_min));
        if (wg > 1e-9f) {
            double L_I_old = st->L_I;
            float ratio = pg / wg;
            if (ratio < 1e-18f) ratio = 1e-18f;
            st->L_I = (double)(10.0f * log10f(ratio) - 0.691f);
            double pmax = (double)st->p_fast;
            for (int jj = 0; jj < 8; jj++) {
                double v = st->pf64_ring[(st->pf64_idx - 1 - jj) & (DET3_PF64_RING - 1)];
                if (v > pmax) pmax = v;
            }
            double L_fast8 = 10.0 * log10(pmax > 1e-18 ? pmax : 1e-18);
            double pf_prev = st->pf64_ring[(st->pf64_idx - 8) & (DET3_PF64_RING - 1)];
            float pf_prev_f = (float)pf_prev, one_cl = 1.0f, L_fp_f = 0.0f;
            vDSP_vdbcon(&pf_prev_f, 1, &one_cl, &L_fp_f, 1, 1, 0);
            double L_fast_prev = (double)L_fp_f;
            if (st->L_I > st->L_d3_track) {
                if ((L_fast8 - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                } else if (fabs(st->L_d3_track - L_I_old) < 1e-9 && (L_fast_prev - 2.0) > st->L_d3_track) {
                    st->L_d3_track = L_fast_prev - 2.0;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
                st->det3_has_run = 1;
            }
        }

        int b_I = det3_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (j < b_I) Wlt += (double)st->hist_w[j];
            else if (j > b_I) Wgt += (double)st->hist_w[j];
        }
        double tau = 5.0;
        if (Wgt <= 1e-30) {
            tau = (Wlt > 1e-30) ? 2.0 : 5.0;
        } else {
            float Rf = (float)Wlt / (float)Wgt;
            if (Rf >= sqrtf(10.0f)) {
                tau = 2.0;
            } else if (Rf > 1.0f) {
                /* Float32 adaptive forgetting curve verified 0 ULP across all 8/8 tracks @ bs=512 & bs=256
                 * and 33/34 on zero-contamination Frozen-R measurements (0x3df5c235 = 0.1199993268f).
                 */
                union { uint32_t u; float f; } k_tau = { 0x3df5c235u };
                float db = 10.0f * log10f(Rf);
                float tau_f = fmaf(-k_tau.f, db * db, 5.0f);
                tau = (double)tau_f;
            }
        }
        float df = expf((float)(-dt4k / tau));
        vDSP_vsmul(st->hist_w, 1, &df, st->hist_w, 1, DET3_HIST_BINS);
    }
}

static void step_quiet_onset(NormState *st, double L_fast, double slope_thr, int sub512) {
    /* Valley-to-onset quiet-onset -1.500 dB detector (per render chunk, using pf_hop_max).
     * When firing on a non-512-aligned chunk, Oracle briefly dips L_slow by an extra
     * -1.500 dB until re-syncing at the next %512 == 0 boundary.
     */
    if (L_fast < st->onset_L_min) st->onset_L_min = L_fast;
    if ((L_fast - st->onset_L_min) > 6.0) st->onset_armed = 1;
    if (st->onset_armed && (L_fast - st->onset_L_prev) < slope_thr) {
        if (L_fast > -70.0 && L_fast < st->L_d3_track - 8.0) {
            const double drop = 1.5;
            st->L_d3_track -= drop;
            st->L_I -= drop;
            st->L_det3 = st->L_d3_track;
            if (sub512) {
                st->onset_sub512_dip = drop;
            }
            float new_w[DET3_HIST_BINS];
            memset(new_w, 0, sizeof(new_w));
            for (int j = 0; j < DET3_HIST_BINS; j++) {
                if (st->hist_w[j] > 0.0f) {
                    int nj = j - 15; /* 1.5 dB / 0.1 dB per bin */
                    if (nj < 0) nj = 0;
                    new_w[nj] += st->hist_w[j];
                }
            }
            memcpy(st->hist_w, new_w, sizeof(new_w));
            double sc = pow(10.0, -drop / 10.0);
            for (int j = 0; j < DET3_FIFO_LEN; j++) {
                st->pm_fifo[j] *= sc;
            }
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
    float p_buf[512], pf_buf[512];
    float u_buf[512], g_buf[512];

    const size_t dlen = st->delay_len;
    size_t dpos = st->delay_pos;
    float *dbuf = st->delay_buf;
    const float in_g = (float)st->input_gain_lin;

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

            for (size_t i = 0; i < n; i++) {
                float pp = wL[i] * wL[i] + wR[i] * wR[i];
                p_buf[i] = (pp > 1e-12f) ? pp : 1e-12f;
            }
            const float *pf_in[1] = { p_buf };
            float *pf_out[1] = { pf_buf };
            vDSP_biquadm(st->pf_setup, pf_in, 1, pf_out, 1, n);

            float pf_hop_max = -1.0f;
            int hop64_cnt = 0;

            for (size_t i = 0; i < n; i++) {
                st->p_fast = pf_buf[i];

                if (st->sample_idx > 0ULL && (st->sample_idx & 4095ULL) == 0ULL) {
                    step_4096(st);
                }

                if ((st->sample_idx & 63ULL) == 0ULL) {
                    if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;
                    hop64_cnt++;
                    st->pf64_ring[st->pf64_idx & (DET3_PF64_RING - 1)] = (double)st->p_fast;
                    st->pf64_idx++;
                }

                if ((st->sample_idx & 511ULL) == 0ULL) {
                    st->onset_sub512_dip = 0.0;
                    if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double L_fast = 10.0 * log10((double)st->p_fast);
                        if ((L_fast - 2.0) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }
                    step_b2_512(st, (double)st->p_fast);
                }

                st->sample_idx++;
            }

            /* Branch 1 update once per render chunk from max(p_fast) over i % 64 == 0 hops */
            if (hop64_cnt > 0) {
                float one_b1 = 1.0f, L_pf_max = 0.0f;
                vDSP_vdbcon(&pf_hop_max, 1, &one_b1, &L_pf_max, 1, 1, 0);
                float Lf1 = L_pf_max - 1.0f;
                float Lf8 = L_pf_max - 8.0f;
                float n_f = (float)(hop64_cnt * 64);
                float dt_c = n_f / (float)st->sr;
                float u_tau = st->det1_tau_mult;
                float L1 = (float)st->L_det1;
                if (Lf8 > -70.0f) {
                    float alpha_ad = n_f / (float)(0.64 * st->sr);
                    if (alpha_ad > 1.0f) alpha_ad = 1.0f;
                    u_tau = fmaf(alpha_ad, 1.0f - u_tau, u_tau);
                }
                if (Lf8 >= L1) {
                    L1 = Lf8;
                } else if (Lf1 < L1) {
                    L1 += (1.0f - expf(-dt_c / (0.064f * u_tau))) * (Lf1 - L1);
                }
                st->det1_tau_mult = u_tau;
                st->L_det1 = (double)L1;

                /* Quiet-onset -1.500 dB detector runs once per render chunk on L_pf_max */
                step_quiet_onset(st, (double)L_pf_max, pow((double)n / 512.0, 0.80), (int)((pos & 511ULL) != 0ULL));
            }

            double L_slow = (st->L_det2 > st->L_det3) ? st->L_det2 : st->L_det3;
            L_slow -= st->onset_sub512_dip;
            st->L_eff = (st->L_det1 > L_slow) ? st->L_det1 : L_slow;
        }
        st->chunk_idx++;

        float gdb = (st->enable_comp && !st->hold_adaptation)
            ? eval_bspline_curve_f32((float)st->L_eff, (float)st->bspline_h, (float)st->target_lkfs,
                                     (float)st->max_gain_db, (float)st->up_range_db, (float)st->dn_range_db)
            : 0.0f;
        float gx = gdb * (float)(M_LN10 / 20.0);
        float u_raw = 0.0f;
        int one_n = 1;
        vvexpf(&u_raw, &gx, &one_n);
        float u = u_raw * (float)st->output_gain_lin;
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
