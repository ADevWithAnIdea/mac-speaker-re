/*
 * Clean-room C kernel for 10b_LSM (Protection = default, Pilot = off).
 *
 * Derived strictly via black-box AudioUnit probing (see probes/probe11_lsm_pdef.py):
 *   - Quiet regime (no active limiting): 100% 0-ULP byte-exact match to 10a_LSM (Poff),
 *     reusing the exact 3-tier vectorized TDF-II resonator compensation biquad, 352-sample
 *     delay line, and -0.0 -> +0.0 canonicalization.
 *   - Active protection (256-sample internal chunking):
 *       1) Pre-protection resonator compensation biquad (ch0/ch1 on AID37).
 *       2) Exact 320-tap (M=160 latency) unwindowed IDFT 5-band linear-phase analysis
 *          filterbank (df = fs/320 = 150 Hz, k_b = round(BandCenter_b / 150), raised-cosine
 *          transitions between adjacent band centers, partition of unity sum_b W_b == 1).
 *       3) 192-sample post-filterbank delay (160 AttackTime + 32 LookAhead -> 352 total).
 *       4) Bilinear Thiele-Small velocity H_v(z) & displacement H_x(z) predictors (bank hi=12/13)
 *          decomposed into 5 subbands.
 *       5) Cross-channel psychoacoustic velocity masking (tweeter ch2->woofer ch0, ch3->ch1)
 *          mapping filtered tweeter masking energy E_mask (dB) via piecewise-linear
 *          (MaskEnergy0..3 -> VelocityLimit0..2 -> inf).
 *       6) Exact water-filling 5-band gain solver (sum_b min(c_b, C) = L) for SamplePeak
 *          (eff_amp = AmplitudeLimit - 10^(PilotToneAmplitude_dB/20), 0.99 margin),
 *          Velocity (Bandwidth != 2, IgnoreLowBand/IgnoreHighBand, MaxVelocityAttenuation),
 *          and Displacement, with joint min() precedence.
 *       7) Exact 160-sample raised-cosine attack ramp 0.5*(1 - cos(pi*(k+1)/160)) and
 *          1-pole exponential release (LowBandReleaseTime for Band 0, FastReleaseTime for
 *          Bands 1..4, tau = T / ln(100)).
 *       8) Optional zero-lookahead FastPeak limiter (UseFastPeakSampleControl=1,
 *          tau = FastPeakSampleReleaseTime).
 *       9) Open-loop 2-node Foster RC thermal model driven by coupled back-EMF voice-coil
 *          power (cold R_dc), hybrid soft/hard-panic controller, exact slew-capped
 *          exponential cooldown release, all-channel LinkSlowGainsAcrossChannels, and
 *          non-double-counting min() precedence.
 */

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define N_CH        4
#define N_BANDS     5
#define FB_LEN      320
#define FB_HALF     160
#define FB_TAPS     320   /* exact 320-pt IDFT: lag_u = -159..+160 -> imp resp lag_out = -160..+159 */
#define POST_DELAY  192   /* 160 (AttackTime) + 32 (SpeakerResponseLookAhead) */
#define TOTAL_DELAY 352   /* 160 + 192 */
#define CHUNK_MAX   256
#define RING_LEN    1024  /* power-of-2 ring buffer >= FB_TAPS + CHUNK_MAX */
#define RING_MASK   (RING_LEN - 1)
#define DELAY_RING  512
#define DELAY_MASK  (DELAY_RING - 1)
#define TW_IR_LEN   1024  /* aid37-aufx-flow-appl.plist TweeterResponse IR length */
#define TW_RING_LEN 2048  /* power-of-2 ring >= TW_IR_LEN + MASK_DFT_LEN */
#define TW_RING_MASK (TW_RING_LEN - 1)
#define MASK_DFT_LEN 640  /* exact 640-pt DFT (df = 75.0 Hz, proven by MaskBandMin 75 Hz steps!) */
#define MASK_WIN_LEN 608  /* exact 608-sample Hann window zero-padded to 640 (proven to 0.0001!) */

/* =========================================================================
 * Exact 0-ULP 3-tier vectorized TDF-II biquad (identical to stage10a_lsm_poff)
 * ========================================================================= */
typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8];
    float C1[8];
    float C2[8];
    float z1, z2;
} LsmBiquad3Tier;

static void bq3_init(LsmBiquad3Tier *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0 = b0; bq->b1 = b1; bq->b2 = b2; bq->a1 = a1; bq->a2 = a2;
    bq->z1 = 0.0f; bq->z2 = 0.0f;

    double hd[8], C1d[8], C2d[8];
    double z1d = 0.0, z2d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b1 * xi - (double)a1 * out + z2d;
        z2d = (double)b2 * xi - (double)a2 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0; C1d[1] = -(double)a1;
    C2d[0] = 0.0; C2d[1] = 1.0;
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

static void bq3_reset(LsmBiquad3Tier *bq) {
    bq->z1 = 0.0f;
    bq->z2 = 0.0f;
}

static void bq3_process(LsmBiquad3Tier *bq, const float *x, float *y, size_t n) {
    const float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;

    while (i + 8 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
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
    while (i + 4 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
        z2 = fmaf(-a2, yb[3], b2 * xb[3]);
        i += 4;
    }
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

/* =========================================================================
 * Float64 TDF-II biquad for Thiele-Small velocity/displacement & masking
 * ========================================================================= */
typedef struct {
    double b0, b1, b2, a1, a2;
    double z1, z2;
} Bq64;

static inline double bq64_step(Bq64 *bq, double x) {
    double y = bq->b0 * x + bq->z1;
    bq->z1 = bq->b1 * x - bq->a1 * y + bq->z2;
    bq->z2 = bq->b2 * x - bq->a2 * y;
    return y;
}

static void bq64_reset(Bq64 *bq) {
    bq->z1 = 0.0;
    bq->z2 = 0.0;
}

/* =========================================================================
 * Per-channel configuration struct (passed from Python)
 * ========================================================================= */
typedef struct {
    /* Resonator compensation biquad (float32, exact stage10a) */
    float comp_b0, comp_b1, comp_b2, comp_a1, comp_a2;
    int   use_comp;

    /* Thiele-Small mechanical model (bank hi=12+tuning) */
    double rdc_ohms;
    double bl_tm;
    double mms_grams;
    double rms_kg_s;
    double kms_n_m;

    /* Protection parameters (bank hi=1034+ch) */
    double volts_full_scale;
    double displacement_limit;
    double amplitude_limit;
    double temp_hard_limit;
    double temp_soft_limit;
    double temp_headroom;
    double max_temp_atten_db;
    double velocity_limit[3];
    double mask_energy[4];
    double mask_band_min;
    double mask_band_max;
    double mask_attack_s;
    double mask_release_s;
    double band_centers[N_BANDS];
    double max_vel_atten_db;
    int    vel_ignore_low;
    int    vel_ignore_high;
    int    bandwidth;          /* 0=FullRange, 1=Woofer, 2=Tweeter (bypasses vel) */
    int    system_number;

    /* Thermal Foster RC model (bank hi=18+speaker_type) */
    double rth_vc;
    double tau_vc;
    double rth_mag;
    double tau_mag;
    double ambient_c;
    /* Exact 4th-order bilinear admittance Y(z)=1/Ze(z) from bank hi=6+speaker_type + LR2 */
    double therm_y_b[5];
    double therm_y_a[5];

    /* Psychoacoustic masking adaptive attack & TweeterResponse IR (prop 6632 flow plist) */
    double mask_attack_fast_ms;
    double mask_attack_range_db;
    double tweeter_gain;
    int    has_tweeter_resp;
    float  tweeter_resp[TW_IR_LEN];
} LsmChConfig;

typedef struct {
    double sample_rate;
    int    control_sample_peak;
    int    control_displacement;
    int    control_velocity;
    int    control_power;
    int    control_temperature;
    int    compensate_resonators;
    int    use_fast_peak;
    int    link_slow_gains;
    double fast_release_ms;
    double low_band_release_ms;
    double slow_release_ms;
    double fast_peak_release_ms;
    double attack_time_ms;
    double lookahead_ms;
    double pilot_amp_db;
    LsmChConfig ch[N_CH];
} LsmPdefConfig;

/* =========================================================================
 * Per-channel runtime state
 * ========================================================================= */
typedef struct {
    LsmChConfig cfg;
    LsmBiquad3Tier comp_bq;

    /* 5-band 319-tap symmetric linear-phase FIR kernels (lag = -159..+159) */
    float h_band[N_BANDS][FB_TAPS];

    /* Ring buffers for audio u[n] and predicted velocity v[n] & displacement x[n] */
    float u_ring[RING_LEN];
    float v_ring[RING_LEN];
    float x_ring[RING_LEN];
    size_t ring_pos;

    /* Exact 352-sample bypass delay line */
    float bypass_buf[TOTAL_DELAY];
    size_t bypass_pos;

    /* 192-sample post-filterbank delay line per band */
    float band_delay[N_BANDS][DELAY_RING];
    size_t band_delay_pos;

    /* Thiele-Small velocity & displacement predictor biquads (pre-limiter) */
    Bq64 hv_bq;
    Bq64 hx_bq;
    /* Post-limiter actual-output state for exact ZIR+ZSR lookahead prediction */
    Bq64 hv_out_bq;
    Bq64 hx_out_bq;
    /* Post-limiter velocity biquad for coupled back-EMF thermal power */
    Bq64 hv_post_bq;

    /* Psychoacoustic masking: 640-pt Hann DFT (df=75Hz) + Bark-like subband median + L2/L1 tonality */
    float  tw_ir_rev[TW_IR_LEN];
    double tw_H2[MASK_DFT_LEN / 2 + 1];
    int    mask_sb_lo[MASK_DFT_LEN / 2];
    int    mask_sb_hi[MASK_DFT_LEN / 2];
    int    mask_n_sb;
    float  tw_in_ring[TW_RING_LEN];
    float  tw_pa_ring[TW_RING_LEN];
    size_t tw_pos;
    int    tw_active_cnt;
    double mask_e_db;
    double mask_e_hyst;          /* zero-latency 12.0 dB deadband state */
    double mask_e_fast;          /* symmetric 1-pole fast envelope (MaskAttackFast) */
    double mask_e_slow;          /* slow reference envelope (MaskAttack / MaskRelease) */
    double mask_e_smooth;        /* adaptive-attack output E_mask (dB) */
    double mask_r_smooth;        /* 1-pole smoothed tonality ratio r (a_r = 0.1) */
    double mask_atk_c_blk;       /* unused legacy */
    double mask_rel_c_blk;       /* unused legacy */
    int    mask_hop_cnt;         /* unused legacy */
    int    mask_k_lo;
    int    mask_k_hi;

    /* Previous chunk's velocity limit, peak velocity, and 192-sample delayed v_lim profile */
    double v_lim_prev;
    double v_peak_prev;
    double v_lim_delay[POST_DELAY];

    /* Per-band smoothed gain state */
    double g_cur[N_BANDS];
    double g_prev_wf[N_BANDS];   /* previous chunk's un-margined waterfill gain */
    double g_ramp_start[N_BANDS];
    double g_ramp_target[N_BANDS];
    int    ramp_pos[N_BANDS];    /* 0..attack_len-1 when ramping down, -1 otherwise */
    int    hold_cnt[N_BANDS];    /* samples remaining to hold before releasing */

    /* Previous chunk's overlap window [b*256+48 .. b*256+159] (112 samples = prev [304..415]) */
    float  prev_v_win[N_BANDS][112];
    float  prev_x_win[N_BANDS][112];
    int    has_prev_v;
    int    has_prev_x;

    /* FastPeak state */
    double g_fast_peak;

    /* Thermal 2-node Foster RC state + 4th-order DF-II-T admittance state */
    double dt_vc;
    double dt_mag;
    double therm_y_z[4];
    double g_temp_target;        /* per-channel target linear gain */
    double g_therm_avg1;         /* 2-stage tau_vc-filtered gain history (for multi-crossing hard-cut) */
    double g_therm_avg2;
    int    hard_stage;           /* 0=none, 1=first hard cut, 2=re-crossed */
} LsmChState;

typedef struct {
    LsmPdefConfig cfg;
    LsmChState ch[N_CH];
    int    attack_len;           /* 160 samples */
    double ramp_lut[256];        /* 0.5*(1 - cos(pi*(k+1)/attack_len)) */
    double eff_amp_limit;        /* AmplitudeLimit - 10^(PilotAmp_dB/20) */
    double alpha_rel_fast;       /* exp(-ln(100) / (FastReleaseTime * fs)) */
    double alpha_rel_low;        /* exp(-ln(100) / (LowBandReleaseTime * fs)) */
    double alpha_fast_peak;      /* exp(-1 / (FastPeakSampleReleaseTime * fs)) */

    /* Global linked thermal gain smoother */
    double g_temp_cur;
    double g_temp_rms;
    double g_temp_ramp_start;
    double g_temp_ramp_target;
    int    temp_ramp_pos;

    /* Track whether any channel filterbank is active (for 0-ULP quiet bypass) */
    int    active_mech[N_CH];

    /* Shared 640-pt vDSP real DFT setup & Hann window for masking detector (df = 75 Hz) */
    vDSP_DFT_Setup dft640;
    float          hann640[MASK_DFT_LEN];
    double         mask_hann_norm;

    /* Optional per-chunk masking trace buffers (set via lsm_pdef_set_trace) */
    double *trace_vinst2;
    double *trace_vhyst2;
    double *trace_esmooth2;
    double *trace_vinst3;
    double *trace_vhyst3;
    double *trace_esmooth3;
    double *trace_emask;
    size_t  trace_cap;
    size_t  trace_len;
    size_t  chunk_idx;
    int     dbg_ch;
    int     dbg_k0;
    int     dbg_k1;
} LsmPdefState;

void lsm_pdef_set_debug(LsmPdefState *st, int ch, int k0, int k1) {
    if (!st) return;
    st->dbg_ch = ch;
    st->dbg_k0 = k0;
    st->dbg_k1 = k1;
}

void lsm_pdef_set_trace(
    LsmPdefState *st,
    double *vinst2, double *vhyst2, double *esmooth2,
    double *vinst3, double *vhyst3, double *esmooth3,
    double *emask, size_t cap
) {
    if (!st) return;
    st->trace_vinst2 = vinst2;
    st->trace_vhyst2 = vhyst2;
    st->trace_esmooth2 = esmooth2;
    st->trace_vinst3 = vinst3;
    st->trace_vhyst3 = vhyst3;
    st->trace_esmooth3 = esmooth3;
    st->trace_emask = emask;
    st->trace_cap = cap;
    st->trace_len = 0;
}

/* =========================================================================
 * Build exact 320-pt unwindowed IDFT raised-cosine 5-band kernels
 * ========================================================================= */
static void build_band_kernels(LsmChState *cs, double fs) {
    double df = fs / (double)FB_LEN;
    int ks[N_BANDS];
    for (int b = 0; b < N_BANDS; b++) {
        int kb = (int)llround(cs->cfg.band_centers[b] / df);
        if (kb < 1) kb = 1;
        if (kb > FB_HALF - 1) kb = FB_HALF - 1;
        ks[b] = kb;
    }
    for (int b = 1; b < N_BANDS; b++) {
        if (ks[b] <= ks[b - 1]) ks[b] = ks[b - 1] + 1;
    }

    double W[N_BANDS][FB_HALF + 1];
    memset(W, 0, sizeof(W));
    for (int k = 0; k <= FB_HALF; k++) {
        if (k <= ks[0]) {
            W[0][k] = 1.0;
        } else if (k >= ks[N_BANDS - 1]) {
            W[N_BANDS - 1][k] = 1.0;
        } else {
            for (int b = 0; b < N_BANDS - 1; b++) {
                if (k >= ks[b] && k <= ks[b + 1]) {
                    double t = (double)(k - ks[b]) / (double)(ks[b + 1] - ks[b]);
                    W[b][k]     = 0.5 * (1.0 + cos(M_PI * t));
                    W[b + 1][k] = 0.5 * (1.0 - cos(M_PI * t));
                    break;
                }
            }
        }
    }

    /* 320-point unwindowed real IDFT -> 320-tap FIR h[lag + 159], lag = -159..+160
     * (impulse response at output lag = -160..+159, proven exact in p79!) */
    for (int b = 0; b < N_BANDS; b++) {
        for (int lag = -159; lag <= 160; lag++) {
            double s = W[b][0] + W[b][FB_HALF] * ((lag & 1) ? -1.0 : 1.0);
            for (int k = 1; k < FB_HALF; k++) {
                s += 2.0 * W[b][k] * cos(2.0 * M_PI * (double)k * (double)lag / (double)FB_LEN);
            }
            cs->h_band[b][lag + 159] = (float)(s / (double)FB_LEN);
        }
    }
}

/* =========================================================================
 * Build exact bilinear Thiele-Small H_v(z) and H_x(z)
 * ========================================================================= */
static void build_ts_biquads(LsmChState *cs, double fs) {
    double rdc = cs->cfg.rdc_ohms;
    double bl  = cs->cfg.bl_tm;
    double mms = cs->cfg.mms_grams * 1e-3;
    double rms = cs->cfg.rms_kg_s;
    double kms = cs->cfg.kms_n_m;

    double g0 = bl / (rdc * mms);
    double d1 = (rms + (bl * bl) / rdc) / mms;
    double w0_sq = kms / mms;

    double K = 2.0 * fs;
    double K2 = K * K;
    double a0 = K2 + d1 * K + w0_sq;
    double a1 = (2.0 * (w0_sq - K2)) / a0;
    double a2 = (K2 - d1 * K + w0_sq) / a0;

    /* Velocity H_v(z) = s * H_x(z) */
    double bv0 = (g0 * K) / a0;
    cs->hv_bq.b0 = bv0;  cs->hv_bq.b1 = 0.0;  cs->hv_bq.b2 = -bv0;
    cs->hv_bq.a1 = a1;   cs->hv_bq.a2 = a2;
    cs->hv_bq.z1 = 0.0;  cs->hv_bq.z2 = 0.0;
    cs->hv_out_bq = cs->hv_bq;
    cs->hv_post_bq = cs->hv_bq;

    /* Displacement H_x(z) */
    double bx0 = g0 / a0;
    cs->hx_bq.b0 = bx0;  cs->hx_bq.b1 = 2.0 * bx0; cs->hx_bq.b2 = bx0;
    cs->hx_bq.a1 = a1;   cs->hx_bq.a2 = a2;
    cs->hx_bq.z1 = 0.0;  cs->hx_bq.z2 = 0.0;
    cs->hx_out_bq = cs->hx_bq;
}

/* =========================================================================
 * Exact water-filling solver:
 *   Given positive contributions c[0..4] (aligned with sign of total peak),
 *   fixed-unity mask fixed[0..4] (e.g. ignored bands), minimum gain g_min,
 *   and target ceiling L:
 *   Find unique water level C >= 0 so sum_b g_b * c_b == L, where
 *     g_b = 1.0 if fixed[b] or c[b] <= 0, else clamp(C / c[b], g_min, 1.0).
 *   Because F(C) = sum_{active} clamp(C, g_min*c[b], c[b]) is continuous and
 *   strictly increasing on [min_b(g_min*c[b]), max_b(c[b])], bisection finds
 *   the globally exact water level with zero ordering/premature-clamping bugs.
 * ========================================================================= */
static void waterfill_solve(
    const double c_in[N_BANDS],
    const int fixed[N_BANDS],
    double L,
    const double g_min_b[N_BANDS],
    double g_out[N_BANDS]
) {
    double sum_all = 0.0;
    for (int b = 0; b < N_BANDS; b++) {
        sum_all += c_in[b];
        g_out[b] = 1.0;
    }
    if (sum_all <= L) return;

    double rem_L = L;
    double sum_min = 0.0;
    double max_c = 0.0;
    int active[N_BANDS];
    for (int b = 0; b < N_BANDS; b++) {
        if (fixed[b] || c_in[b] <= 0.0 || g_min_b[b] >= 1.0 - 1e-9) {
            rem_L -= c_in[b];
            active[b] = 0;
        } else {
            active[b] = 1;
            sum_min += g_min_b[b] * c_in[b];
            if (c_in[b] > max_c) max_c = c_in[b];
        }
    }

    if (rem_L <= sum_min) {
        for (int b = 0; b < N_BANDS; b++) {
            if (active[b]) g_out[b] = g_min_b[b];
        }
        return;
    }

    double lo = 0.0, hi = max_c;
    for (int iter = 0; iter < 54; iter++) {
        double mid = 0.5 * (lo + hi);
        double val = 0.0;
        for (int b = 0; b < N_BANDS; b++) {
            if (!active[b]) continue;
            double lo_b = g_min_b[b] * c_in[b];
            double x = mid;
            if (x < lo_b) x = lo_b;
            if (x > c_in[b]) x = c_in[b];
            val += x;
        }
        if (val < rem_L) lo = mid;
        else hi = mid;
    }
    double C = 0.5 * (lo + hi);
    for (int b = 0; b < N_BANDS; b++) {
        if (!active[b]) continue;
        double gb = C / c_in[b];
        if (gb < g_min_b[b]) gb = g_min_b[b];
        if (gb > 1.0) gb = 1.0;
        g_out[b] = gb;
    }
}

/* =========================================================================
 * Lifecycle API
 * ========================================================================= */
LsmPdefState *lsm_pdef_create(const LsmPdefConfig *cfg) {
    if (!cfg) return NULL;
    LsmPdefState *st = (LsmPdefState *)calloc(1, sizeof(LsmPdefState));
    if (!st) return NULL;
    st->cfg = *cfg;

    double fs = cfg->sample_rate > 0.0 ? cfg->sample_rate : 48000.0;
    st->attack_len = (int)llround(cfg->attack_time_ms * 1e-3 * fs);
    if (st->attack_len < 1) st->attack_len = 1;
    if (st->attack_len > 256) st->attack_len = 256;

    for (int k = 0; k < st->attack_len; k++) {
        st->ramp_lut[k] = 0.5 * (1.0 - cos(M_PI * (double)(k + 1) / (double)st->attack_len));
    }

    double pilot_lin = pow(10.0, cfg->pilot_amp_db / 20.0);
    st->eff_amp_limit = cfg->ch[0].amplitude_limit - pilot_lin;

    double ln100 = log(100.0);
    st->alpha_rel_fast = fmax(0.0, 1.0 - ln100 / (fmax(cfg->fast_release_ms, 0.1) * 1e-3 * fs));
    st->alpha_rel_low  = fmax(0.0, 1.0 - ln100 / (fmax(cfg->low_band_release_ms, 0.1) * 1e-3 * fs));
    st->alpha_fast_peak = exp(-1.0 / (fmax(cfg->fast_peak_release_ms, 0.01) * 1e-3 * fs));

    /* Shared 640-pt vDSP complex DFT setup & exact 608-sample Hann window (zero-padded to 640) */
    st->dft640 = vDSP_DFT_zop_CreateSetup(NULL, MASK_DFT_LEN, vDSP_DFT_FORWARD);
    double w_norm = 0.0;
    for (int i = 0; i < MASK_WIN_LEN; i++) {
        float w = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)i / (double)MASK_WIN_LEN)));
        st->hann640[i] = w;
        w_norm += (double)w * (double)w;
    }
    for (int i = MASK_WIN_LEN; i < MASK_DFT_LEN; i++) {
        st->hann640[i] = 0.0f;
    }
    st->mask_hann_norm = w_norm;

    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];
        cs->cfg = cfg->ch[c];
        bq3_init(&cs->comp_bq,
                 cs->cfg.comp_b0, cs->cfg.comp_b1, cs->cfg.comp_b2,
                 cs->cfg.comp_a1, cs->cfg.comp_a2);
        build_band_kernels(cs, fs);
        build_ts_biquads(cs, fs);

        /* Precompute frequency-domain |H_tw(k*df)|^2 * vfs^2 on 640-pt DFT grid
         * (proven to 0.0000 dB across 9/9 bins: 640-pt DFT of truncated TweeterResponse[0..639]
         * scaled by VoltsFullScale, including Nyquist bin k = 320!). */
        double df_m = fs / (double)MASK_DFT_LEN;
        for (int k = 0; k <= MASK_DFT_LEN / 2; k++) {
            if (cs->cfg.has_tweeter_resp) {
                double w_k = 2.0 * M_PI * ((double)k * df_m) / fs;
                double re = 0.0, im = 0.0;
                for (int m = 0; m < MASK_DFT_LEN; m++) {
                    double ir_m = (double)cs->cfg.tweeter_resp[m];
                    re += ir_m * cos(w_k * (double)m);
                    im += ir_m * sin(w_k * (double)m);
                }
                double tg = cs->cfg.volts_full_scale;
                cs->tw_H2[k] = (re * re + im * im) * tg * tg;
            } else {
                double tg = cs->cfg.volts_full_scale > 0.0 ? cs->cfg.volts_full_scale : 11.89;
                double g_fb = 0.038 * tg;
                cs->tw_H2[k] = g_fb * g_fb;
            }
        }
        cs->tw_pos = 0;
        cs->tw_active_cnt = 0;

        /* Masking DFT bin range [MaskBandMin..MaskBandMax] on 640-pt DFT (df = fs/640 = 75.0 Hz) */
        int klo = (int)llround(cs->cfg.mask_band_min / df_m);
        int khi = (int)llround(cs->cfg.mask_band_max / df_m);
        if (klo < 1) klo = 1;
        if (khi > MASK_DFT_LEN / 2 - 1) khi = MASK_DFT_LEN / 2 - 1;
        if (khi < klo) khi = klo;
        cs->mask_k_lo = klo;
        cs->mask_k_hi = khi;

        /* Build exact critical-band subband table over [klo..khi] (proven to 0.0000 dB):
         *   k<64: w=1, 64..83: w=2, 84..98: w=3, 99..122: w=4, 123..137: w=5, 138..155: w=6, k>=156: w=8
         * Plus exact Apple MaskBandMax top-2 subband drop. */
        int n_sb = 0;
        int cur_k = 1;
        while (cur_k < MASK_DFT_LEN / 2 - 1) {
            int w_sb;
            if (cur_k < 64)       w_sb = 1;
            else if (cur_k < 84)  w_sb = 2;
            else if (cur_k < 99)  w_sb = 3;
            else if (cur_k < 123) w_sb = 4;
            else if (cur_k < 138) w_sb = 5;
            else if (cur_k < 156) w_sb = 6;
            else                  w_sb = 8;
            int end_k = cur_k + w_sb;
            if (end_k > MASK_DFT_LEN / 2) end_k = MASK_DFT_LEN / 2;
            if (cur_k >= klo && cur_k <= khi) {
                cs->mask_sb_lo[n_sb] = cur_k;
                cs->mask_sb_hi[n_sb] = end_k;
                n_sb++;
            }
            cur_k = end_k;
        }
        if (n_sb > 2) {
            n_sb -= 2;
        } else if (n_sb > 0) {
            n_sb = 1;
        } else {
            cs->mask_sb_lo[0] = klo;
            cs->mask_sb_hi[0] = (khi + 1 <= MASK_DFT_LEN / 2) ? (khi + 1) : (MASK_DFT_LEN / 2);
            n_sb = 1;
        }
        cs->mask_n_sb = n_sb;

        cs->mask_e_db = 0.0;
        cs->mask_e_hyst = 0.0;
        cs->mask_e_fast = 0.0;
        cs->mask_e_slow = 0.0;
        cs->mask_e_smooth = 0.0;
        cs->mask_r_smooth = 1.0;
    }

    /* Reset all runtime states */
    st->g_temp_cur = 1.0;
    st->g_temp_rms = 1.0;
    st->g_temp_ramp_start = 1.0;
    st->g_temp_ramp_target = 1.0;
    st->temp_ramp_pos = -1;
    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];
        for (int b = 0; b < N_BANDS; b++) {
            cs->g_cur[b] = 1.0;
            cs->g_prev_wf[b] = 1.0;
            cs->g_ramp_start[b] = 1.0;
            cs->g_ramp_target[b] = 1.0;
            cs->ramp_pos[b] = -1;
            cs->hold_cnt[b] = 0;
        }
        cs->g_fast_peak = 1.0;
        memset(cs->prev_v_win, 0, sizeof(cs->prev_v_win));
        memset(cs->prev_x_win, 0, sizeof(cs->prev_x_win));
        cs->has_prev_v = 0;
        cs->has_prev_x = 0;
        cs->g_temp_target = 1.0;
        cs->g_therm_avg1 = 1.0;
        cs->g_therm_avg2 = 1.0;
        cs->hard_stage = 0;
        cs->v_lim_prev = cs->cfg.velocity_limit[0];
        cs->v_peak_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->v_lim_delay[i] = cs->cfg.velocity_limit[0];
        st->active_mech[c] = 0;
    }
    return st;
}

void lsm_pdef_reset(LsmPdefState *st) {
    if (!st) return;
    st->g_temp_cur = 1.0;
    st->g_temp_rms = 1.0;
    st->g_temp_ramp_start = 1.0;
    st->g_temp_ramp_target = 1.0;
    st->temp_ramp_pos = -1;
    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];
        bq3_reset(&cs->comp_bq);
        bq64_reset(&cs->hv_bq);
        bq64_reset(&cs->hx_bq);
        bq64_reset(&cs->hv_out_bq);
        bq64_reset(&cs->hx_out_bq);
        bq64_reset(&cs->hv_post_bq);
        memset(cs->u_ring, 0, sizeof(cs->u_ring));
        memset(cs->v_ring, 0, sizeof(cs->v_ring));
        memset(cs->x_ring, 0, sizeof(cs->x_ring));
        memset(cs->bypass_buf, 0, sizeof(cs->bypass_buf));
        memset(cs->band_delay, 0, sizeof(cs->band_delay));
        memset(cs->tw_in_ring, 0, sizeof(cs->tw_in_ring));
        memset(cs->tw_pa_ring, 0, sizeof(cs->tw_pa_ring));
        cs->ring_pos = 0;
        cs->bypass_pos = 0;
        cs->band_delay_pos = 0;
        cs->tw_pos = 0;
        cs->tw_active_cnt = 0;
        for (int b = 0; b < N_BANDS; b++) {
            cs->g_cur[b] = 1.0;
            cs->g_prev_wf[b] = 1.0;
            cs->g_ramp_start[b] = 1.0;
            cs->g_ramp_target[b] = 1.0;
            cs->ramp_pos[b] = -1;
            cs->hold_cnt[b] = 0;
        }
        cs->g_fast_peak = 1.0;
        memset(cs->prev_v_win, 0, sizeof(cs->prev_v_win));
        memset(cs->prev_x_win, 0, sizeof(cs->prev_x_win));
        cs->has_prev_v = 0;
        cs->has_prev_x = 0;
        cs->dt_vc = 0.0;
        cs->dt_mag = 0.0;
        memset(cs->therm_y_z, 0, sizeof(cs->therm_y_z));
        cs->g_temp_target = 1.0;
        cs->g_therm_avg1 = 1.0;
        cs->g_therm_avg2 = 1.0;
        cs->hard_stage = 0;
        cs->mask_e_db = 0.0;
        cs->mask_e_hyst = 0.0;
        cs->mask_e_fast = 0.0;
        cs->mask_e_slow = 0.0;
        cs->mask_e_smooth = 0.0;
        cs->mask_r_smooth = 1.0;
        cs->v_lim_prev = cs->cfg.velocity_limit[0];
        cs->v_peak_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->v_lim_delay[i] = cs->cfg.velocity_limit[0];
        st->active_mech[c] = 0;
    }
}

void lsm_pdef_destroy(LsmPdefState *st) {
    if (!st) return;
    if (st->dft640) vDSP_DFT_DestroySetup(st->dft640);
    free(st);
}

/* =========================================================================
 * Helper: evaluate piecewise-linear masked VelocityLimit(E_mask)
 * ========================================================================= */
static double eval_masked_vlim(const LsmChConfig *cfg, double e_db) {
    const double *me = cfg->mask_energy;
    const double *vl = cfg->velocity_limit;
    /* Guard monotonic ordering */
    if (vl[1] < vl[0] || vl[2] < vl[1]) {
        return vl[0];
    }
    if (e_db <= me[0]) {
        return vl[0];
    } else if (e_db <= me[1]) {
        double t = (e_db - me[0]) / fmax(me[1] - me[0], 1e-6);
        return vl[0] + t * (vl[1] - vl[0]);
    } else if (e_db <= me[2]) {
        double t = (e_db - me[1]) / fmax(me[2] - me[1], 1e-6);
        return vl[1] + t * (vl[2] - vl[1]);
    } else {
        /* Linear continuation past ME3 with same (ME2->ME3) slope (proven up to 73.5 dB / 2.74 m/s!) */
        double t = (e_db - me[2]) / fmax(me[3] - me[2], 1e-6);
        return vl[2] + t * (2.0 - vl[2]);
    }
}

/* =========================================================================
 * Helper: FIR dot product on circular ring buffer centered at (newest_idx - 160)
 * ========================================================================= */
static inline float fir_ring_dot(const float *ring, size_t newest_idx, const float *h) {
    /* Center at newest_idx - 160 (total filterbank latency = 160 exact!).
     * h[0..319] covers lag_u = -159..+160 around center -> ring indices
     * [center - 159 .. center + 160] = [newest_idx - 319 .. newest_idx]. */
    float acc = 0.0f;
    size_t idx = (newest_idx - 319) & RING_MASK;
    if (idx + FB_TAPS <= RING_LEN) {
        vDSP_dotpr(ring + idx, 1, h, 1, &acc, FB_TAPS);
    } else {
        size_t part1 = RING_LEN - idx;
        float a1 = 0.0f, a2 = 0.0f;
        vDSP_dotpr(ring + idx, 1, h, 1, &a1, part1);
        vDSP_dotpr(ring, 1, h + part1, 1, &a2, FB_TAPS - part1);
        acc = a1 + a2;
    }
    return acc;
}

/* =========================================================================
 * Process one internal chunk (n <= 256)
 * ========================================================================= */
static void process_chunk(
    LsmPdefState *st,
    const float u_in[N_CH][CHUNK_MAX],
    float y_out[N_CH][CHUNK_MAX],
    size_t n
) {
    const double fs = st->cfg.sample_rate;
    const double dt_chunk = (double)n / fs;
    const double pilot_lin = pow(10.0, st->cfg.pilot_amp_db / 20.0);

    /* Temporary per-channel subband buffers for this chunk */
    float u_band[N_CH][N_BANDS][CHUNK_MAX];
    float u_win[N_BANDS][POST_DELAY + CHUNK_MAX];
    float v_win[N_BANDS][POST_DELAY + CHUNK_MAX];
    float x_win[N_BANDS][POST_DELAY + CHUNK_MAX];
    double v_zir[POST_DELAY + CHUNK_MAX];
    double x_zir[POST_DELAY + CHUNK_MAX];
    float bypass_out[N_CH][CHUNK_MAX];

    /* Step A: Advance bypass delay, ring buffers, TS predictors, and masking envelopes */
    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];
        const double vfs = cs->cfg.volts_full_scale;

        for (size_t i = 0; i < n; i++) {
            float u = u_in[c][i];
            /* Exact 352-sample bypass delay line */
            bypass_out[c][i] = cs->bypass_buf[cs->bypass_pos];
            cs->bypass_buf[cs->bypass_pos] = u;
            cs->bypass_pos++;
            if (cs->bypass_pos == TOTAL_DELAY) cs->bypass_pos = 0;

            /* Write u into analysis ring */
            cs->u_ring[cs->ring_pos] = u;

            /* Thiele-Small velocity & displacement predictors */
            double v_volt = (double)u * vfs;
            double vel = bq64_step(&cs->hv_bq, v_volt);
            cs->v_ring[cs->ring_pos] = (float)vel;

            if (st->cfg.control_displacement) {
                double disp = bq64_step(&cs->hx_bq, v_volt);
                cs->x_ring[cs->ring_pos] = (float)disp;
            }

            cs->ring_pos = (cs->ring_pos + 1) & RING_MASK;
        }

        /* Psychoacoustic masking energy E_mask on tweeter channels (bandwidth == 2):
         *   1) Updates every 256-sample chunk (dt = n/fs = 5.333 ms) with zero extra chunk delay.
         *   2) 640-pt Hann-windowed real DFT (df = 75.0 Hz) + frequency-domain |H_tw(k*df)|^2.
         *   3) Perceptually weighted (1/f^1.5) arithmetic mean + 1.60 * SFM_dB tonality penalty.
         *   4) Zero-latency 12.0 dB deadband hysteresis + exact 3-state adaptive attack smoother
         *      (symmetric fast e_fast, asymmetric slow e_slow, alpha lerp via (e_fast - e_slow)/Range). */
        if (st->cfg.control_velocity && cs->cfg.bandwidth == 2 && st->dft640) {
            const double a_slow = (cs->cfg.mask_attack_s > 1e-6)
                                ? exp(-dt_chunk / cs->cfg.mask_attack_s) : 0.0;
            const double a_fast = (cs->cfg.mask_attack_fast_ms > 1e-4)
                                ? exp(-dt_chunk / (cs->cfg.mask_attack_fast_ms * 1e-3)) : 0.0;
            const double a_rel  = (cs->cfg.mask_release_s > 1e-6)
                                ? exp(-dt_chunk / cs->cfg.mask_release_s) : 0.0;
            const double rng    = fmax(cs->cfg.mask_attack_range_db, 1.0);
            const double hyst_db = 12.0;
            const double eps_med_p = 1.25e-21; /* exact 5e-31 / 4e-10 -> -203.0000 dB silence floor */
            const double mask_floor = -203.0;

            int chunk_nz = 0;
            for (size_t i = 0; i < n; i++) {
                float u = u_in[c][i];
                if (u != 0.0f) {
                    chunk_nz = 1;
                    cs->tw_active_cnt = MASK_DFT_LEN + 256;
                }
                cs->tw_in_ring[cs->tw_pos] = u;
                cs->tw_pos = (cs->tw_pos + 1) & TW_RING_MASK;
            }
            if (!chunk_nz && cs->tw_active_cnt > 0) {
                cs->tw_active_cnt -= (int)n;
                if (cs->tw_active_cnt < 0) cs->tw_active_cnt = 0;
            }

            double v_inst = mask_floor;
            int got_signal = 0;
            if (cs->tw_active_cnt > 0) {
                float in_re[MASK_DFT_LEN] __attribute__((aligned(64)));
                float in_im[MASK_DFT_LEN] __attribute__((aligned(64)));
                float out_re[MASK_DFT_LEN] __attribute__((aligned(64)));
                float out_im[MASK_DFT_LEN] __attribute__((aligned(64)));
                size_t base_in = (cs->tw_pos - MASK_WIN_LEN) & TW_RING_MASK;
                for (int k = 0; k < MASK_WIN_LEN; k++) {
                    size_t idx = (base_in + (size_t)k) & TW_RING_MASK;
                    in_re[k] = cs->tw_in_ring[idx] * st->hann640[k];
                    in_im[k] = 0.0f;
                }
                for (int k = MASK_WIN_LEN; k < MASK_DFT_LEN; k++) {
                    in_re[k] = 0.0f;
                    in_im[k] = 0.0f;
                }
                vDSP_DFT_Execute(st->dft640, in_re, in_im, out_re, out_im);

                const double p_ref2 = 4e-10;
                const double scale_pa = 2.0 / (st->mask_hann_norm * p_ref2);
                double sp[MASK_DFT_LEN / 2 + 1];
                double p_full = 0.0;
                double l1_full = 0.0;
                for (int k = 0; k <= MASK_DFT_LEN / 2; k++) {
                    double re = (double)out_re[k];
                    double im = (double)out_im[k];
                    double sc = (k == 0 || k == MASK_DFT_LEN / 2) ? (0.5 * scale_pa) : scale_pa;
                    double pk = (re * re + im * im) * sc * cs->tw_H2[k];
                    sp[k] = pk;
                    p_full += pk;
                    l1_full += sqrt(pk);
                }
                if (p_full > 0.0 && cs->mask_n_sb > 0) {
                    got_signal = 1;
                    /* Compute per-subband mean power across exact critical-band grid */
                    double sb_val[MASK_DFT_LEN / 2];
                    int n_sb = cs->mask_n_sb;
                    for (int s = 0; s < n_sb; s++) {
                        int k0 = cs->mask_sb_lo[s];
                        int k1 = cs->mask_sb_hi[s];
                        double acc = 0.0;
                        for (int k = k0; k < k1; k++) acc += sp[k];
                        sb_val[s] = acc / (double)(k1 - k0);
                    }
                    /* Insertion sort + exact even/odd linear-power median (proven via -3.03 dB steps!) */
                    for (int a = 1; a < n_sb; a++) {
                        double key = sb_val[a];
                        int j = a - 1;
                        while (j >= 0 && sb_val[j] > key) { sb_val[j + 1] = sb_val[j]; j--; }
                        sb_val[j + 1] = key;
                    }
                    double med_p = (n_sb & 1)
                                 ? sb_val[n_sb / 2]
                                 : 0.5 * (sb_val[n_sb / 2 - 1] + sb_val[n_sb / 2]);
                    double med_db = 10.0 * log10(med_p + eps_med_p);
                    /* Exact analytical tonality penalty over all N/2 + 1 = 321 real-DFT bins (k=0..320)
                     * with 1-pole smoothing on r (a_r = 0.10000, init 1.0, decays 0.1x on silence)
                     * and clamping r_sm to [1.0, 5.0]:
                     *   r_inst = sqrt(321) * sqrt(p_full) / (l1_full + 3.4e-5)
                     *   r_smooth = 0.1 * r_smooth + 0.9 * r_inst
                     *   v_inst = med_db + 10.0308921 - 4.0 * clamp(r_smooth, 1.0, 5.0) */
                    double r_inst = sqrt((double)(MASK_DFT_LEN / 2 + 1)) * sqrt(p_full) / (l1_full + 3.4e-5);
                    double r_sm = 0.1 * cs->mask_r_smooth + 0.9 * r_inst;
                    cs->mask_r_smooth = r_sm;
                    double r_cl = r_sm < 1.0 ? 1.0 : (r_sm > 5.0 ? 5.0 : r_sm);
                    v_inst = med_db + 10.0308921 - 4.0 * r_cl;
                }
            }
            if (!got_signal) {
                cs->mask_r_smooth = 0.1 * cs->mask_r_smooth;
                double r_cl = cs->mask_r_smooth < 1.0 ? 1.0 : (cs->mask_r_smooth > 5.0 ? 5.0 : cs->mask_r_smooth);
                v_inst = 10.0 * log10(eps_med_p) + 10.0308921 - 4.0 * r_cl;
            }

            /* 1) Zero-latency asymmetric deadband hysteresis (+3.0 dB up-jump, -12.0 dB down-track) */
            double vh = cs->mask_e_hyst;
            if (v_inst > vh + 3.0) {
                vh = v_inst;
            } else if (v_inst < vh - hyst_db) {
                vh = v_inst + hyst_db;
            }
            cs->mask_e_hyst = vh;

            /* 2) Update fast (symmetric LPF) & slow (asymmetric) references BEFORE output */
            double ef = a_fast * cs->mask_e_fast + (1.0 - a_fast) * vh;
            double es = (vh > cs->mask_e_slow)
                      ? (a_slow * cs->mask_e_slow + (1.0 - a_slow) * vh)
                      : (a_rel  * cs->mask_e_slow + (1.0 - a_rel)  * vh);
            cs->mask_e_fast = ef;
            cs->mask_e_slow = es;

            /* 3) Adaptive attack alpha lerp driven by (e_fast - e_slow) / MaskAttackRange */
            double delta = ef - es;
            double u_atk = delta > 0.0 ? fmin(delta / rng, 1.0) : 0.0;
            double a_eff = a_slow + u_atk * (a_fast - a_slow);
            double eo = (vh > cs->mask_e_smooth)
                      ? (a_eff * cs->mask_e_smooth + (1.0 - a_eff) * vh)
                      : (a_rel * cs->mask_e_smooth + (1.0 - a_rel) * vh);
            cs->mask_e_smooth = eo;
            cs->mask_e_db = fmax(eo, -20.0);
            if (st->trace_len < st->trace_cap) {
                if (c == 2 && st->trace_vinst2) {
                    st->trace_vinst2[st->trace_len] = v_inst;
                    st->trace_vhyst2[st->trace_len] = vh;
                    st->trace_esmooth2[st->trace_len] = eo;
                } else if (c == 3 && st->trace_vinst3) {
                    st->trace_vinst3[st->trace_len] = v_inst;
                    st->trace_vhyst3[st->trace_len] = vh;
                    st->trace_esmooth3[st->trace_len] = eo;
                }
            }
        }
    }
    if (st->trace_len < st->trace_cap) {
        if (st->trace_emask) {
            double em = st->ch[2].mask_e_db > st->ch[3].mask_e_db
                      ? st->ch[2].mask_e_db : st->ch[3].mask_e_db;
            st->trace_emask[st->trace_len] = em;
        }
        st->trace_len++;
    }

    /* Step B: Check if any mechanical limiter triggers on this chunk; run 5-band analysis */
    const double g_temp_cur_snap = st->cfg.control_temperature ? st->g_temp_cur : 1.0;
    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];
        const double eff_amp = cs->cfg.amplitude_limit - pilot_lin;
        const double eff_disp = cs->cfg.displacement_limit;
        const double g_vel_min = pow(10.0, -cs->cfg.max_vel_atten_db / 20.0);

        /* Determine effective velocity limit (cross-channel max across all tweeter channels) */
        double v_lim_raw = cs->cfg.velocity_limit[0];
        if (st->cfg.control_velocity && cs->cfg.bandwidth != 2) {
            double e_mask = -200.0;
            for (int m = 0; m < N_CH; m++) {
                if (st->ch[m].cfg.bandwidth == 2) {
                    if (st->ch[m].mask_e_db > e_mask) e_mask = st->ch[m].mask_e_db;
                }
            }
            v_lim_raw = eval_masked_vlim(&cs->cfg, e_mask);
        }
        /* Per-sample velocity limit profile across u_win[0 .. POST_DELAY + n - 1]:
         * On falling v_lim (v_lim_raw < v_lim_prev):
         *   v_start = max(v_lim_raw, 0.25 * (v_lim_prev - v1), v1) where v1 = min(v_peak_prev, v_lim_prev)
         *   v_lim_win[0..POST_DELAY-1] = v_start
         *   v_lim_win[POST_DELAY + i]  = linear ramp from v_start to v_lim_raw over i = 0..n-1.
         * On steady/rising v_lim: flat v_lim_raw (or v_lim_prev on i < POST_DELAY). */
        double v_lim_win[POST_DELAY + CHUNK_MAX];
        for (size_t i = 0; i < POST_DELAY; i++) v_lim_win[i] = cs->v_lim_delay[i];
        if (st->cfg.control_velocity && cs->cfg.bandwidth != 2 && v_lim_raw < cs->v_lim_prev) {
            double v1 = fmin(cs->v_peak_prev, cs->v_lim_prev);
            double v_start = fmax(v_lim_raw, fmax(0.25 * (cs->v_lim_prev - v1), v1));
            for (size_t i = 0; i < n; i++) {
                double frac = (double)i / (double)n;
                v_lim_win[POST_DELAY + i] = v_start + frac * (v_lim_raw - v_start);
            }
        } else {
            for (size_t i = 0; i < n; i++) v_lim_win[POST_DELAY + i] = v_lim_raw;
        }
        double v_lim_min = v_lim_raw;
        for (size_t i = 0; i < POST_DELAY + n; i++) {
            if (v_lim_win[i] < v_lim_min) v_lim_min = v_lim_win[i];
        }

        /* Quick peak pre-check over the latency-aligned analysis window [0 .. POST_DELAY + n - 1] */
        int need_analysis = st->active_mech[c];
        double max_u_win = 0.0, max_v_win = 0.0, max_v_full = 0.0, max_x_win = 0.0;
        size_t start_ring = (cs->ring_pos - n) & RING_MASK;
        for (int i = -POST_DELAY; i < (int)n; i++) {
            size_t center_idx = (start_ring + (size_t)i - 160) & RING_MASK;
            double au = fabs((double)cs->u_ring[center_idx]);
            if (au > max_u_win) max_u_win = au;
            double av = fabs((double)cs->v_ring[center_idx]);
            if (av > max_v_full) max_v_full = av;
            if (i >= -32) {
                if (av > max_v_win) max_v_win = av;
                if (st->cfg.control_displacement) {
                    double ax = fabs((double)cs->x_ring[center_idx]);
                    if (ax > max_x_win) max_x_win = ax;
                }
            }
        }

        int trig_pk  = (st->cfg.control_sample_peak && !st->cfg.use_fast_peak && max_u_win > eff_amp);
        int trig_vel = (st->cfg.control_velocity && cs->cfg.bandwidth != 2 && (max_v_win > 0.95 * v_lim_min || st->active_mech[c]));
        int trig_dsp = (st->cfg.control_displacement && (max_x_win > 0.95 * eff_disp || st->active_mech[c]));
        int pre_active = st->active_mech[c];
        if (st->dbg_k1 > 0 && c == st->dbg_ch && (int)st->chunk_idx >= st->dbg_k0 && (int)st->chunk_idx <= st->dbg_k1) {
            printf("DBG k=%4zu ch=%d: v_lim_raw=%.5f v_lim_prev=%.5f v_peak_prev=%.5f v_lim_win[48]=%.5f [192]=%.5f [447]=%.5f | max_v_win=%.5f max_v_full=%.5f pre_act=%d trig_v=%d\n",
                   st->chunk_idx, c, v_lim_raw, cs->v_lim_prev, cs->v_peak_prev,
                   v_lim_win[48], v_lim_win[192], v_lim_win[POST_DELAY + n - 1],
                   max_v_win, max_v_full, pre_active, trig_vel);
        }
        if (trig_pk || trig_vel || trig_dsp) {
            need_analysis = 1;
        }

        double g_tgt[N_BANDS] = {1.0, 1.0, 1.0, 1.0, 1.0};
        double g_min_floor[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
        int any_cut = 0;

        if (need_analysis) {
            /* If waking up from idle, backfill last POST_DELAY=192 samples into band_delay
             * so both synthesis AND zero-init H_v/H_x pre-roll have seamless 192-sample u_band history! */
            if (!pre_active) {
                for (int k = POST_DELAY; k >= 1; k--) {
                    size_t newest_hist = (start_ring - (size_t)k) & RING_MASK;
                    size_t dst = (cs->band_delay_pos - (size_t)k) & DELAY_MASK;
                    for (int b = 0; b < N_BANDS; b++) {
                        cs->band_delay[b][dst] = fir_ring_dot(cs->u_ring, newest_hist, cs->h_band[b]);
                    }
                }
            }

            /* Compute 5-band analysis for u and assemble unified 448-sample lookahead window
             * u_win[b][0..191] = band_delay[-192..-1] (t_out = blk*256 + 0 .. +191)
             * u_win[b][192..192+n-1] = u_band[0..n-1] (t_out = blk*256 + 192 .. +192+n-1) */
            const size_t n_uwin = (size_t)POST_DELAY + n;
            const size_t pre = 160; /* exact AttackTime pre-roll [0..159] (proven to 6 digits in p113/p114/p120!) */
            const size_t n_mwin = n_uwin - pre; /* 32 + n = 288 samples [160..447] (32 = SpeakerResponseLookAhead!) */
            for (int b = 0; b < N_BANDS; b++) {
                for (int k = 0; k < POST_DELAY; k++) {
                    size_t hidx = (cs->band_delay_pos - (size_t)(POST_DELAY - k)) & DELAY_MASK;
                    u_win[b][k] = cs->band_delay[b][hidx];
                }
            }
            for (size_t i = 0; i < n; i++) {
                size_t newest = (start_ring + i) & RING_MASK;
                for (int b = 0; b < N_BANDS; b++) {
                    float ub = fir_ring_dot(cs->u_ring, newest, cs->h_band[b]);
                    u_band[c][b][i] = ub;
                    u_win[b][POST_DELAY + i] = ub;
                }
            }

            /* Exact ZIR + ZSR speaker velocity decomposition over u_win[0..n_uwin-1]:
             *   v(i) = v_ZIR(i; hv_out_bq state at blk*256) + sum_b g_b * v_ZSR_b(i)
             * checked over i in [48 .. n_uwin-1] (400 samples for n=256). */
            const size_t v_start = (n_uwin > 48) ? 48 : 0;
            if (trig_vel) {
                const double vfs_c = cs->cfg.volts_full_scale;
                const double vb0 = cs->hv_bq.b0;
                const double vb2 = cs->hv_bq.b2;
                const double va1 = cs->hv_bq.a1;
                const double va2 = cs->hv_bq.a2;
                /* ZIR from actual post-limiter output state at start of chunk:
                 * active ONLY on the transition window [48..159]; zero on [160..n_uwin-1]! */
                double z1 = cs->hv_out_bq.z1;
                double z2 = cs->hv_out_bq.z2;
                for (size_t i = 0; i < n_uwin; i++) {
                    double y = z1;
                    z1 = -va1 * y + z2;
                    z2 = -va2 * y;
                    v_zir[i] = (i < 160) ? y : 0.0;
                }
                /* ZSR per band from zero initial state on u_win[b][0..n_uwin-1] */
                for (int b = 0; b < N_BANDS; b++) {
                    double bz1 = 0.0, bz2 = 0.0;
                    for (size_t i = 0; i < n_uwin; i++) {
                        double vv = (double)u_win[b][i] * vfs_c;
                        double y = vb0 * vv + bz1;
                        bz1 = -va1 * y + bz2;
                        bz2 = vb2 * vv - va2 * y;
                        v_win[b][i] = (float)y;
                    }
                }
            }

            /* Exact ZIR + ZSR speaker displacement decomposition over u_win[0..n_uwin-1] */
            if (trig_dsp) {
                const double vfs_c = cs->cfg.volts_full_scale;
                const double xb0 = cs->hx_bq.b0;
                const double xb1 = cs->hx_bq.b1;
                const double xb2 = cs->hx_bq.b2;
                const double xa1 = cs->hx_bq.a1;
                const double xa2 = cs->hx_bq.a2;
                double z1 = cs->hx_out_bq.z1;
                double z2 = cs->hx_out_bq.z2;
                for (size_t i = 0; i < n_uwin; i++) {
                    double y = z1;
                    z1 = -xa1 * y + z2;
                    z2 = -xa2 * y;
                    x_zir[i] = y;
                }
                for (int b = 0; b < N_BANDS; b++) {
                    double bz1 = 0.0, bz2 = 0.0;
                    for (size_t i = 0; i < n_uwin; i++) {
                        double vv = (double)u_win[b][i] * vfs_c;
                        double y = xb0 * vv + bz1;
                        bz1 = xb1 * vv - xa1 * y + bz2;
                        bz2 = xb2 * vv - xa2 * y;
                        x_win[b][i] = (float)y;
                    }
                }
            }

            /* Sequential cascade: Velocity -> Displacement -> SamplePeak!
             * Proven in p162/p163: Peak operates on bands ALREADY attenuated by Vel & Disp
             * (on Stress Peak+Vel, Vel cuts 521Hz first so Peak cuts 100Hz LESS: 0.733 vs 0.639!). */

            /* 1) Iterative worst-peak water-filling for Velocity with exact C^1 exponential soft-knee
             *    + Pass-2 releasing-band coupling (bands with g_cur < -3 dB of Pass-1 g_wf hold at
             *      their end-of-chunk released gain while non-fixed bands share the remaining budget). */
            if (trig_vel) {
                int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
                double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
                double gv_acc[N_BANDS];
                for (int b = 0; b < N_BANDS; b++) gv_acc[b] = g_tgt[b];
                for (int iter = 0; iter < 64; iter++) {
                    double worst_val = 0.0;
                    size_t worst_i = v_start;
                    for (size_t i = v_start; i < n_uwin; i++) {
                        double s = v_zir[i];
                        for (int b = 0; b < N_BANDS; b++) s += gv_acc[b] * (double)v_win[b][i];
                        if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
                    }
                    double vl_i = v_lim_win[worst_i];
                    double worst_ratio = worst_val / vl_i;
                    if (worst_ratio <= (iter == 0 ? 0.95 : 0.999999)) break;
                    double s = v_zir[worst_i];
                    for (int b = 0; b < N_BANDS; b++) s += gv_acc[b] * (double)v_win[b][worst_i];
                    double sgn = (s >= 0.0) ? 1.0 : -1.0;
                    double cb[N_BANDS], gd[N_BANDS];
                    for (int b = 0; b < N_BANDS; b++) {
                        cb[b] = sgn * gv_acc[b] * (double)v_win[b][worst_i];
                    }
                    double x_norm = worst_ratio;
                    double L_soft = (iter == 0 && x_norm > 0.95)
                                  ? vl_i * (1.0 - 0.05 * exp(-20.0 * (x_norm - 0.95)))
                                  : vl_i;
                    double L_bands = L_soft - sgn * v_zir[worst_i];
                    if (L_bands < 0.0) L_bands = 0.0;
                    waterfill_solve(cb, fixed_none, L_bands, gmin_zero, gd);
                    int changed = 0;
                    for (int b = 0; b < N_BANDS; b++) {
                        double ng = gv_acc[b] * gd[b];
                        if (ng < gv_acc[b] - 1e-8) changed = 1;
                        gv_acc[b] = ng;
                    }
                    if (!changed) break;
                }
                /* Pass-2 releasing-band coupling (g_cur < 0.70710678 * g_wf): */
                {
                    int is_rel[N_BANDS] = {0, 0, 0, 0, 0};
                    double g_rel_cap[N_BANDS];
                    double gv_p2[N_BANDS];
                    int n_fix = 0;
                    for (int b = 0; b < N_BANDS; b++) {
                        if (cs->g_cur[b] < 0.7071067811865476 * gv_acc[b]) {
                            double al = (b == 0) ? st->alpha_rel_low : st->alpha_rel_fast;
                            double al_n = pow(al, (double)n);
                            double g_rel_end = gv_acc[b] - al_n * (gv_acc[b] - cs->g_cur[b]);
                            is_rel[b] = 1;
                            g_rel_cap[b] = g_rel_end;
                            gv_p2[b] = g_rel_end;
                            n_fix++;
                        } else {
                            g_rel_cap[b] = g_tgt[b];
                            gv_p2[b] = g_tgt[b];
                        }
                    }
                    if (n_fix > 0) {
                        for (int iter = 0; iter < 64; iter++) {
                            double worst_val = 0.0;
                            size_t worst_i = v_start;
                            for (size_t i = v_start; i < n_uwin; i++) {
                                double s = v_zir[i];
                                for (int b = 0; b < N_BANDS; b++) s += gv_p2[b] * (double)v_win[b][i];
                                if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
                            }
                            double vl_i = v_lim_win[worst_i];
                            double worst_ratio = worst_val / vl_i;
                            if (worst_ratio <= (iter == 0 ? 0.95 : 0.999999)) break;
                            double s = v_zir[worst_i];
                            for (int b = 0; b < N_BANDS; b++) s += gv_p2[b] * (double)v_win[b][worst_i];
                            double sgn = (s >= 0.0) ? 1.0 : -1.0;
                            double cb[N_BANDS], gd[N_BANDS];
                            for (int b = 0; b < N_BANDS; b++) {
                                cb[b] = sgn * gv_p2[b] * (double)v_win[b][worst_i];
                            }
                            double x_norm = worst_ratio;
                            double L_soft = (iter == 0 && x_norm > 0.95)
                                          ? vl_i * (1.0 - 0.05 * exp(-20.0 * (x_norm - 0.95)))
                                          : vl_i;
                            double L_bands = L_soft - sgn * v_zir[worst_i];
                            if (L_bands < 0.0) L_bands = 0.0;
                            waterfill_solve(cb, fixed_none, L_bands, gmin_zero, gd);
                            int changed = 0;
                            for (int b = 0; b < N_BANDS; b++) {
                                double ng = gv_p2[b] * gd[b];
                                if (ng < gv_p2[b] - 1e-8) changed = 1;
                                gv_p2[b] = ng;
                            }
                            if (!changed) break;
                        }
                        for (int b = 0; b < N_BANDS; b++) {
                            if (!is_rel[b] || gv_p2[b] < g_rel_cap[b] - 1e-8) {
                                gv_acc[b] = gv_p2[b];
                            }
                        }
                    }
                }
                /* Apply VelocityIgnoreLowBand / IgnoreHighBand and MaxVelocityAttenuation floor */
                for (int b = 0; b < N_BANDS; b++) {
                    if ((b == 0 && cs->cfg.vel_ignore_low) || (b == N_BANDS - 1 && cs->cfg.vel_ignore_high)) {
                        gv_acc[b] = 1.0;
                    } else if (gv_acc[b] < g_vel_min) {
                        gv_acc[b] = g_vel_min;
                    }
                }
                for (int b = 0; b < N_BANDS; b++) {
                    if (gv_acc[b] < g_tgt[b]) {
                        g_tgt[b] = gv_acc[b];
                        g_min_floor[b] = g_vel_min;
                        any_cut = 1;
                    }
                }
                if (st->dbg_k1 > 0 && c == st->dbg_ch && (int)st->chunk_idx >= st->dbg_k0 && (int)st->chunk_idx <= st->dbg_k1) {
                    printf("    -> g_tgt=[%.4f %.4f %.4f %.4f %.4f] g_cur_in=[%.4f %.4f %.4f %.4f %.4f] any_cut=%d\n",
                           g_tgt[0], g_tgt[1], g_tgt[2], g_tgt[3], g_tgt[4],
                           cs->g_cur[0], cs->g_cur[1], cs->g_cur[2], cs->g_cur[3], cs->g_cur[4], any_cut);
                }
            }

            /* 2) Iterative worst-peak water-filling for Displacement (cascaded on g_tgt!) */
            if (trig_dsp) {
                int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
                double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
                double gx_acc[N_BANDS];
                for (int b = 0; b < N_BANDS; b++) gx_acc[b] = g_tgt[b];
                for (int iter = 0; iter < 64; iter++) {
                    double worst_val = 0.0;
                    size_t worst_i = v_start;
                    for (size_t i = v_start; i < n_uwin; i++) {
                        double s = x_zir[i];
                        for (int b = 0; b < N_BANDS; b++) s += gx_acc[b] * (double)x_win[b][i];
                        if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
                    }
                    if (worst_val <= (iter == 0 ? 0.95 : 0.999999) * eff_disp) break;
                    double s = x_zir[worst_i];
                    for (int b = 0; b < N_BANDS; b++) s += gx_acc[b] * (double)x_win[b][worst_i];
                    double sgn = (s >= 0.0) ? 1.0 : -1.0;
                    double cb[N_BANDS], gd[N_BANDS];
                    for (int b = 0; b < N_BANDS; b++) cb[b] = sgn * gx_acc[b] * (double)x_win[b][worst_i];
                    double x_norm = worst_val / eff_disp;
                    double L_soft = (iter == 0 && x_norm > 0.95)
                                  ? eff_disp * (1.0 - 0.05 * exp(-20.0 * (x_norm - 0.95)))
                                  : eff_disp;
                    double L_bands = L_soft - sgn * x_zir[worst_i];
                    if (L_bands < 0.0) L_bands = 0.0;
                    waterfill_solve(cb, fixed_none, L_bands, gmin_zero, gd);
                    for (int b = 0; b < N_BANDS; b++) gx_acc[b] *= gd[b];
                    any_cut = 1;
                }
                for (int b = 0; b < N_BANDS; b++) {
                    if (gx_acc[b] < g_tgt[b]) {
                        g_tgt[b] = gx_acc[b];
                        g_min_floor[b] = 0.0;
                    }
                }
            }

            /* 3) Iterative worst-peak water-filling for SamplePeak over u_win[0..447] (cascaded on g_tgt!) */
            if (trig_pk) {
                int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
                double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
                double gp_acc[N_BANDS];
                for (int b = 0; b < N_BANDS; b++) gp_acc[b] = g_tgt[b];
                for (int iter = 0; iter < 64; iter++) {
                    double worst_val = 0.0;
                    size_t worst_i = 0;
                    for (size_t i = 0; i < n_uwin; i++) {
                        double s = 0.0;
                        for (int b = 0; b < N_BANDS; b++) s += gp_acc[b] * (double)u_win[b][i];
                        if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
                    }
                    if (worst_val <= eff_amp * (1.0 + 1e-7)) break;
                    double s = 0.0;
                    for (int b = 0; b < N_BANDS; b++) s += gp_acc[b] * (double)u_win[b][worst_i];
                    double sgn = (s >= 0.0) ? 1.0 : -1.0;
                    double cb[N_BANDS], gd[N_BANDS];
                    for (int b = 0; b < N_BANDS; b++) cb[b] = sgn * gp_acc[b] * (double)u_win[b][worst_i];
                    waterfill_solve(cb, fixed_none, eff_amp, gmin_zero, gd);
                    for (int b = 0; b < N_BANDS; b++) gp_acc[b] *= gd[b];
                    any_cut = 1;
                }
                /* Pass-2 releasing-band coupling (g_cur < 0.70710678 * g_wf): */
                {
                    int fixed_rel[N_BANDS] = {0, 0, 0, 0, 0};
                    double gp_p2[N_BANDS];
                    int n_fix = 0;
                    for (int b = 0; b < N_BANDS; b++) {
                        if (cs->g_cur[b] < 0.7071067811865476 * gp_acc[b]) {
                            double al = (b == 0) ? st->alpha_rel_low : st->alpha_rel_fast;
                            double al_n = pow(al, (double)n);
                            double g_rel_end = gp_acc[b] - al_n * (gp_acc[b] - cs->g_cur[b]);
                            fixed_rel[b] = 1;
                            gp_p2[b] = g_rel_end;
                            n_fix++;
                        } else {
                            gp_p2[b] = g_tgt[b];
                        }
                    }
                    if (n_fix > 0 && n_fix < N_BANDS) {
                        for (int iter = 0; iter < 64; iter++) {
                            double worst_val = 0.0;
                            size_t worst_i = 0;
                            for (size_t i = 0; i < n_uwin; i++) {
                                double s = 0.0;
                                for (int b = 0; b < N_BANDS; b++) s += gp_p2[b] * (double)u_win[b][i];
                                if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
                            }
                            if (worst_val <= eff_amp * (1.0 + 1e-7)) break;
                            double s = 0.0;
                            for (int b = 0; b < N_BANDS; b++) s += gp_p2[b] * (double)u_win[b][worst_i];
                            double sgn = (s >= 0.0) ? 1.0 : -1.0;
                            double cb[N_BANDS], gd[N_BANDS];
                            for (int b = 0; b < N_BANDS; b++) cb[b] = sgn * gp_p2[b] * (double)u_win[b][worst_i];
                            waterfill_solve(cb, fixed_rel, eff_amp, gmin_zero, gd);
                            int changed = 0;
                            for (int b = 0; b < N_BANDS; b++) {
                                if (!fixed_rel[b]) {
                                    double ng = gp_p2[b] * gd[b];
                                    if (ng < gp_p2[b] - 1e-8) changed = 1;
                                    gp_p2[b] = ng;
                                }
                            }
                            if (!changed) break;
                        }
                        for (int b = 0; b < N_BANDS; b++) {
                            if (!fixed_rel[b]) gp_acc[b] = gp_p2[b];
                        }
                    }
                }
                for (int b = 0; b < N_BANDS; b++) {
                    if (gp_acc[b] < g_tgt[b]) {
                        g_tgt[b] = gp_acc[b];
                        g_min_floor[b] = 0.0;
                    }
                }
            }

            if (!pre_active && !any_cut) {
                /* Zero false wakeups: stay in 0-ULP byte-exact bypass! */
                for (size_t i = 0; i < n; i++) {
                    y_out[c][i] = bypass_out[c][i];
                }
            } else {
                st->active_mech[c] = 1;
                /* Exact attack/release law (proven to 6 digits in p100/p113/p114/p120!):
                 *   - If g_tgt[b] < g_cur[b]: attack over 160 samples to 0.99*g_tgt[b] (clamped at g_min),
                 *     then hold flat through end of this chunk.
                 *   - Else: release exponentially toward g_floor = g_tgt[b]! */
                double g_floor_b[N_BANDS];
                int attacking[N_BANDS];
                for (int b = 0; b < N_BANDS; b++) {
                    g_floor_b[b] = g_tgt[b];
                    if (g_tgt[b] < cs->g_cur[b] - 1e-9) {
                        cs->g_ramp_start[b] = cs->g_cur[b];
                        double t99 = 0.99 * g_tgt[b];
                        cs->g_ramp_target[b] = t99;
                        cs->ramp_pos[b] = 0;
                        attacking[b] = 1;
                    } else {
                        cs->ramp_pos[b] = -1;
                        attacking[b] = 0;
                    }
                }

                int still_active = 0;
                for (size_t i = 0; i < n; i++) {
                    double sum = 0.0;
                    for (int b = 0; b < N_BANDS; b++) {
                        size_t ridx = (cs->band_delay_pos - POST_DELAY) & DELAY_MASK;
                        float delayed_ub = cs->band_delay[b][ridx];
                        cs->band_delay[b][cs->band_delay_pos] = u_band[c][b][i];

                        double gb;
                        if (attacking[b]) {
                            if (cs->ramp_pos[b] >= 0 && cs->ramp_pos[b] < st->attack_len) {
                                double frac = st->ramp_lut[cs->ramp_pos[b]];
                                gb = cs->g_ramp_start[b] + frac * (cs->g_ramp_target[b] - cs->g_ramp_start[b]);
                                cs->g_cur[b] = gb;
                                cs->ramp_pos[b]++;
                            } else {
                                gb = cs->g_ramp_target[b];
                                cs->g_cur[b] = gb;
                                cs->ramp_pos[b] = -1;
                            }
                        } else {
                            double alpha = (b == 0) ? st->alpha_rel_low : st->alpha_rel_fast;
                            double gf = g_floor_b[b];
                            if (cs->g_cur[b] < gf) {
                                cs->g_cur[b] = gf - alpha * (gf - cs->g_cur[b]);
                                if (gf - cs->g_cur[b] < 1e-8) {
                                    cs->g_cur[b] = gf;
                                }
                            }
                            gb = cs->g_cur[b];
                        }
                        if (gb < 1.0 - 1e-7 || g_tgt[b] < 1.0 - 1e-7) {
                            still_active = 1;
                        }
                        double g_eff_b = (g_temp_cur_snap < gb) ? g_temp_cur_snap : gb;
                        sum += g_eff_b * (double)delayed_ub;
                    }
                    cs->band_delay_pos = (cs->band_delay_pos + 1) & DELAY_MASK;
                    y_out[c][i] = (float)sum;
                }
                for (int b = 0; b < N_BANDS; b++) {
                    cs->g_prev_wf[b] = g_tgt[b];
                }
                if (!still_active && !any_cut) {
                    st->active_mech[c] = 0;
                }
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                y_out[c][i] = bypass_out[c][i];
            }
        }

        /* Advance post-limiter actual-output H_v / H_x state for next chunk's exact ZIR! */
        cs->v_lim_prev = v_lim_raw;
        cs->v_peak_prev = max_v_full;
        for (size_t i = 0; i < POST_DELAY; i++) cs->v_lim_delay[i] = v_lim_win[n + i];
        if (st->cfg.control_velocity && cs->cfg.bandwidth != 2) {
            const double vfs_c = cs->cfg.volts_full_scale;
            for (size_t i = 0; i < n; i++) {
                (void)bq64_step(&cs->hv_out_bq, (double)y_out[c][i] * vfs_c);
            }
        }
        if (st->cfg.control_displacement) {
            const double vfs_c = cs->cfg.volts_full_scale;
            for (size_t i = 0; i < n; i++) {
                (void)bq64_step(&cs->hx_out_bq, (double)y_out[c][i] * vfs_c);
            }
        }

        /* Optional zero-lookahead FastPeak limiter (UseFastPeakSampleControl == 1)
         * Exact 0-ULP float32 recurrence: release first, instant attack with
         * copysignf(lim_f, s) when |s| * g > lim_f, snap >= 0.99f -> 1.0f after apply. */
        if (st->cfg.control_sample_peak && st->cfg.use_fast_peak) {
            const float alpha_fp = (float)st->alpha_fast_peak;
            const float one_minus_a = 1.0f - alpha_fp;
            const float lim_f = (float)eff_amp;
            float gfp = (float)cs->g_fast_peak;
            for (size_t i = 0; i < n; i++) {
                float s = y_out[c][i];
                float as = fabsf(s);
                if (gfp < 1.0f) {
                    float prod = alpha_fp * gfp;
                    gfp = prod + one_minus_a;
                }
                if (as * gfp > lim_f) {
                    gfp = lim_f / as;
                    y_out[c][i] = copysignf(lim_f, s);
                } else if (gfp < 1.0f) {
                    y_out[c][i] = s * gfp;
                    if (gfp >= 0.99f) {
                        gfp = 1.0f;
                    }
                }
            }
            cs->g_fast_peak = (double)gfp;
        }
    }

    /* Step C: Thermal protection (ControlTemperature == 1)
     * Proven in p144-p161:
     *   1) Exact thermal speaker electrical model from bank hi=6 (woofer) / hi=7 (tweeter)
     *      with EnableLR2Inductance (RLe2, Le, Le2) via 4th-order bilinear admittance Y(z)=1/Ze(z).
     *   2) Exact electrical power P_elec = mean(v[n]*i[n]) = Re(V*I*) on un-delayed u_in * vfs
     *      (no Rpar, no 1.035 fudge factor), scaled by g_applied^2.
     *   3) Exact 2-node Foster RC (bank hi=18/19): T_vc = T_amb + dT_vc + dT_mag.
     *   4) Soft zone [T_soft, T_hard+T_headroom): continuous power-law g_tgt(T) triggering
     *      160-sample cosine attack ramp to 0.99*g_tgt whenever g_tgt < g_cur.
     *   5) Hard zone T_vc >= T_hard + T_headroom: equilibrium power cut to hold T_vc <= T_hard
     *      (4-block smooth convergence), plus sustained 2nd hard cut on re-crossing.
     *   6) Exact SlowReleaseTime cooldown alpha = 1 - exp(-ln(100)*dt / SlowReleaseTime). */
    if (st->cfg.control_temperature) {
        const double slow_rel_s = fmax(st->cfg.slow_release_ms * 1e-3, 0.5);
        const double alpha_slow = 1.0 - exp(-log(100.0) * dt_chunk / slow_rel_s);
        double g_temp_min = 1.0;
        int any_hard = 0;

        for (int c = 0; c < N_CH; c++) {
            LsmChState *cs = &st->ch[c];
            const double vfs = cs->cfg.volts_full_scale;
            const double g_floor = pow(10.0, -cs->cfg.max_temp_atten_db / 20.0);
            const double *yb = cs->cfg.therm_y_b;
            const double *ya = cs->cfg.therm_y_a;
            double z0 = cs->therm_y_z[0], z1 = cs->therm_y_z[1];
            double z2 = cs->therm_y_z[2], z3 = cs->therm_y_z[3];

            /* 1) Compute 160-sample delayed unit-gain electrical power via Y(z) Re(V*I*) = mean_hann(v*i)
             *    (proven via sample-offset drop test: thermal block boundary is 160 samples behind u_in,
             *    192 samples ahead of y_out; Hann-weighted to eliminate chunk-edge phase beating!) */
            double sum_vi = 0.0;
            double sum_w = 0.0;
            const double two_pi_n = 2.0 * M_PI / (double)n;
            size_t th_start = (cs->ring_pos - n - 160) & RING_MASK;
            for (size_t i = 0; i < n; i++) {
                double v = (double)cs->u_ring[(th_start + i) & RING_MASK] * vfs;
                double curr = yb[0] * v + z0;
                z0 = yb[1] * v - ya[1] * curr + z1;
                z1 = yb[2] * v - ya[2] * curr + z2;
                z2 = yb[3] * v - ya[3] * curr + z3;
                z3 = yb[4] * v - ya[4] * curr;
                double w = 0.5 * (1.0 - cos(two_pi_n * ((double)i + 0.5)));
                sum_vi += w * (v * curr);
                sum_w += w;
            }
            cs->therm_y_z[0] = z0; cs->therm_y_z[1] = z1;
            cs->therm_y_z[2] = z2; cs->therm_y_z[3] = z3;

            double p_unit = (sum_w > 0.0) ? (sum_vi / sum_w) : 0.0;
            if (p_unit < 0.0) p_unit = 0.0;

            /* Effective applied gain on this channel (true RMS of applied thermal ramp + mechanical limiter) */
            double g_app = st->g_temp_rms;
            if (st->active_mech[c]) {
                double e_in = 0.0, e_out = 0.0;
                for (size_t i = 0; i < n; i++) {
                    double b = (double)bypass_out[c][i];
                    double y = (double)y_out[c][i];
                    e_in += b * b;
                    e_out += y * y;
                }
                if (e_in > 1e-12) {
                    double g_mech = sqrt(e_out / e_in);
                    if (g_mech < g_app) g_app = g_mech;
                }
            }
            double p_act = p_unit * g_app * g_app;

            /* 2) Advance exact 2-node Foster RC */
            double t_prev = cs->cfg.ambient_c + cs->dt_vc + cs->dt_mag;
            double d_vc  = exp(-dt_chunk / fmax(cs->cfg.tau_vc, 1e-3));
            double d_mag = exp(-dt_chunk / fmax(cs->cfg.tau_mag, 1e-3));
            cs->dt_vc  = cs->dt_vc  * d_vc  + cs->cfg.rth_vc  * p_act * (1.0 - d_vc);
            cs->dt_mag = cs->dt_mag * d_mag + cs->cfg.rth_mag * p_act * (1.0 - d_mag);
            double t_vc = cs->cfg.ambient_c + cs->dt_vc + cs->dt_mag;

            double t_soft = cs->cfg.temp_soft_limit;
            double t_hard = cs->cfg.temp_hard_limit;
            double t_lim  = t_hard + cs->cfg.temp_headroom;

            /* 2-stage smoothed gain history (only starts decaying once hard_stage >= 1) */
            if (cs->hard_stage >= 1) {
                double d_ga = exp(-dt_chunk / fmax(0.55 * cs->cfg.tau_vc, 0.05));
                cs->g_therm_avg1 = cs->g_therm_avg1 * d_ga + g_app * (1.0 - d_ga);
                cs->g_therm_avg2 = cs->g_therm_avg2 * d_ga + cs->g_therm_avg1 * (1.0 - d_ga);
            } else {
                cs->g_therm_avg1 = 1.0;
                cs->g_therm_avg2 = 1.0;
            }

            /* 3) Compute target gain g_tgt for this channel */
            double g_cur_ch = cs->g_temp_target;
            double g_tgt = 1.0;
            int is_hard = 0;
            if (t_vc >= t_lim) {
                is_hard = 1;
                any_hard = 1;
                double t_ref = t_lim - 3.5;
                double p_allow = fmax((t_ref - cs->cfg.ambient_c - cs->dt_mag)
                                      / fmax(cs->cfg.rth_vc, 0.1), 1e-6);
                if (cs->hard_stage == 1 && cs->g_therm_avg2 < 0.91) {
                    double g_eq = sqrt(fmin(p_allow / fmax(p_unit, 1e-9), 1.0));
                    cs->hard_stage = 2;
                    g_tgt = cs->g_therm_avg2 * g_eq;
                } else if (p_act > p_allow) {
                    double frac = 1.0;
                    if (t_prev < t_lim && t_vc > t_prev) {
                        frac = (t_vc - t_lim) / (t_vc - t_prev);
                    }
                    g_tgt = g_cur_ch * pow(p_allow / p_act, 0.22 * frac);
                    if (cs->hard_stage == 0) cs->hard_stage = 1;
                } else {
                    g_tgt = g_cur_ch;
                }
            } else if (t_vc >= t_soft) {
                /* Exact zero-parameter analytical quadratic soft-knee on temperature rise:
                 *   g_tgt(T) = 1 / sqrt(1 + (T - T_soft)^2 / (2 * (T_hard - T_soft) * (T - T_amb))) */
                double dt_s = t_vc - t_soft;
                double w_th = fmax(t_hard - t_soft, 1.0);
                double t_rise = fmax(t_vc - cs->cfg.ambient_c, 1.0);
                g_tgt = 1.0 / sqrt(1.0 + (dt_s * dt_s) / (2.0 * w_th * t_rise));
            }
            if (g_tgt < g_floor) g_tgt = g_floor;

            if (g_tgt < g_cur_ch - 1e-9) {
                double t_next = is_hard ? g_tgt : (0.99 * g_tgt);
                if (t_next < g_floor) t_next = g_floor;
                cs->g_temp_target = t_next;
            } else if (g_cur_ch < g_tgt) {
                /* Proven to 6 digits across SlowReleaseTime = 200..5000 ms:
                 * pure alpha_slow exponential release directly toward g_tgt! */
                cs->g_temp_target = g_cur_ch + alpha_slow * (g_tgt - g_cur_ch);
                if (cs->g_temp_target > 1.0 - 1e-7 && t_vc < t_soft - 5.0) {
                    cs->g_temp_target = 1.0;
                    cs->hard_stage = 0;
                }
            }

            if (cs->g_temp_target < g_temp_min) g_temp_min = cs->g_temp_target;
        }
        (void)any_hard;

        /* LinkSlowGainsAcrossChannels: apply min thermal gain via 160-sample cosine ramp */
        double tgt = st->cfg.link_slow_gains ? g_temp_min : st->ch[0].g_temp_target;
        if (tgt < st->g_temp_cur - 1e-6) {
            st->g_temp_ramp_start = st->g_temp_cur;
            st->g_temp_ramp_target = tgt;
            st->temp_ramp_pos = 0;
        } else if (st->temp_ramp_pos < 0) {
            st->g_temp_cur = tgt;
        }

        if (st->g_temp_cur < 1.0 || st->temp_ramp_pos >= 0) {
            double sum_g2 = 0.0;
            for (size_t i = 0; i < n; i++) {
                double gt;
                if (st->temp_ramp_pos >= 0) {
                    gt = st->g_temp_ramp_start +
                         st->ramp_lut[st->temp_ramp_pos] * (st->g_temp_ramp_target - st->g_temp_ramp_start);
                    st->g_temp_cur = gt;
                    st->temp_ramp_pos++;
                    if (st->temp_ramp_pos >= st->attack_len) {
                        st->temp_ramp_pos = -1;
                        st->g_temp_cur = st->g_temp_ramp_target;
                    }
                } else {
                    gt = st->g_temp_cur;
                }
                sum_g2 += gt * gt;
                for (int c = 0; c < N_CH; c++) {
                    /* Channels already in 5-band mechanical synthesis applied min(g_mech[b], g_temp)! */
                    if (!st->active_mech[c]) {
                        y_out[c][i] = (float)((double)y_out[c][i] * gt);
                    }
                }
            }
            st->g_temp_rms = sqrt(sum_g2 / (double)n);
        } else {
            st->g_temp_rms = 1.0;
        }
    }
    st->chunk_idx++;
}

/* =========================================================================
 * Helper: Backfill 192-sample band_delay when waking up from quiet bypass
 * ========================================================================= */
/* Note: To guarantee ZERO wake-up transient when transitioning from quiet bypass
 * to active filterbank, we can backfill band_delay inside process_chunk right
 * before the first active chunk! Let's add a helper called on 0->1 transition. */

/* =========================================================================
 * Main entry point: process interleaved 4-ch (or 2-ch) audio
 * ========================================================================= */
void lsm_pdef_process_interleaved(
    LsmPdefState *st,
    const float *in_buf,
    int in_ch,
    float *out4,
    size_t n_frames,
    size_t block_size
) {
    if (!st || n_frames == 0) return;
    if (block_size == 0) block_size = n_frames;

    float x_blk[N_CH][CHUNK_MAX];
    float u_blk[N_CH][CHUNK_MAX];
    float y_blk[N_CH][CHUNK_MAX];

    /* Process in caller blocks, slicing each caller block into chunks of <= 256 */
    for (size_t bpos = 0; bpos < n_frames; bpos += block_size) {
        size_t brem = (bpos + block_size <= n_frames) ? block_size : (n_frames - bpos);
        size_t off = 0;
        while (off < brem) {
            size_t n = (brem - off > CHUNK_MAX) ? CHUNK_MAX : (brem - off);
            /* Deinterleave input */
            if (in_ch == 4) {
                for (size_t i = 0; i < n; i++) {
                    const size_t ib = (bpos + off + i) * 4;
                    x_blk[0][i] = in_buf[ib + 0];
                    x_blk[1][i] = in_buf[ib + 1];
                    x_blk[2][i] = in_buf[ib + 2];
                    x_blk[3][i] = in_buf[ib + 3];
                }
            } else {
                for (size_t i = 0; i < n; i++) {
                    const size_t ib = (bpos + off + i) * 2;
                    float L = in_buf[ib + 0];
                    float R = in_buf[ib + 1];
                    x_blk[0][i] = L;
                    x_blk[1][i] = R;
                    x_blk[2][i] = L;
                    x_blk[3][i] = R;
                }
            }

            /* Step 1: Resonator compensation (exact 0-ULP 3-tier TDF-II biquad) */
            for (int c = 0; c < N_CH; c++) {
                if (st->cfg.compensate_resonators && st->ch[c].cfg.use_comp) {
                    bq3_process(&st->ch[c].comp_bq, x_blk[c], u_blk[c], n);
                } else {
                    memcpy(u_blk[c], x_blk[c], n * sizeof(float));
                }
            }

            /* Step 2: Protection chunk */
            process_chunk(st, u_blk, y_blk, n);

            /* Interleave output with -0.0f -> +0.0f canonicalization */
            for (size_t i = 0; i < n; i++) {
                const size_t ob = (bpos + off + i) * 4;
                out4[ob + 0] = y_blk[0][i] + 0.0f;
                out4[ob + 1] = y_blk[1][i] + 0.0f;
                out4[ob + 2] = y_blk[2][i] + 0.0f;
                out4[ob + 3] = y_blk[3][i] + 0.0f;
            }
            off += n;
        }
    }
}
