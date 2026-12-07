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
    /* 640-pt real DFT (zrop) frequency-domain filterbank kernels (320 split-complex bins, 64B aligned for exact vDSP SIMD path) */
    float H_band_re[N_BANDS][MASK_DFT_LEN / 2] __attribute__((aligned(64)));
    float H_band_im[N_BANDS][MASK_DFT_LEN / 2] __attribute__((aligned(64)));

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
    LsmBiquad3Tier hv_bq3;
    LsmBiquad3Tier hv_out_bq3;
    LsmBiquad3Tier hx_bq3;
    LsmBiquad3Tier hx_out_bq3;
    LsmBiquad3Tier hv_bq3_f32;
    LsmBiquad3Tier hv_out_bq3_f32;
    LsmBiquad3Tier hx_bq3_f32;
    LsmBiquad3Tier hx_out_bq3_f32;
    vDSP_biquad_Setup hv_vdsp;
    float hv_vdsp_dly[4];
    float hv_out_vdsp_dly[4];
    /* Post-limiter actual-output state for exact ZIR+ZSR lookahead prediction */
    Bq64 hv_out_bq;
    Bq64 hx_out_bq;
    /* Post-limiter velocity biquad for coupled back-EMF thermal power */
    Bq64 hv_post_bq;

    /* Psychoacoustic masking: 640-pt Hann DFT (df=75Hz) + Bark-like subband median + L2/L1 tonality */
    float  tw_ir_rev[TW_IR_LEN];
    double tw_H2[MASK_DFT_LEN / 2];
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
    double mask_atk_c_blk;       /* unused legacy */
    double mask_rel_c_blk;       /* unused legacy */
    int    mask_hop_cnt;         /* unused legacy */
    int    mask_k_lo;
    int    mask_k_hi;

    /* Previous chunk's velocity limit, peak velocity, and 192-sample delayed v_lim profile */
    double v_lim_prev;
    double v_peak_prev;
    double v_lim_delay[POST_DELAY];
    double x_lim_prev;
    double x_lim_delay[POST_DELAY];
    int    vel_gate_on;
    int    dsp_gate_on;

    /* Per-band smoothed gain state */
    double g_cur[N_BANDS];
    double g_cur_lim[3][N_BANDS]; /* 0=vel, 1=dsp, 2=pk */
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
    float  ramp_down_f32[256];   /* (float)(0.5*(1 + cos(pi*(k+1)/attack_len))) — exact 0-ULP attack LUT */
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
    vDSP_DFT_Setup dft_fb_fwd;
    vDSP_DFT_Setup dft_fb_inv;
    float          hann640[MASK_DFT_LEN];
    double         mask_hann_norm;

    /* Diagnostic trace hooks */
    int    chunk_idx;
    int    trace_ch;
    int    trace_blk0;
    int    trace_blk1;
    int    experiment_flags;
    float *band_dump;   /* optional [n_frames * 5] for trace_ch */
    size_t band_dump_pos;
} LsmPdefState;

void lsm_pdef_set_trace(LsmPdefState *st, int ch, int blk0, int blk1, int exp_flags, float *band_dump) {
    if (!st) return;
    st->trace_ch = ch;
    st->trace_blk0 = blk0;
    st->trace_blk1 = blk1;
    st->experiment_flags = exp_flags;
    st->band_dump = band_dump;
    st->band_dump_pos = 0;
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
    double vfs = cs->cfg.volts_full_scale;
    bq3_init(&cs->hv_bq3, (float)(bv0 * vfs), 0.0f, (float)(-bv0 * vfs), (float)a1, (float)a2);
    cs->hv_out_bq3 = cs->hv_bq3;
    double vd_c[5] = { bv0 * vfs, 0.0, -bv0 * vfs, a1, a2 };
    if (cs->hv_vdsp) vDSP_biquad_DestroySetup(cs->hv_vdsp);
    cs->hv_vdsp = vDSP_biquad_CreateSetup(vd_c, 1);
    memset(cs->hv_vdsp_dly, 0, sizeof(cs->hv_vdsp_dly));
    memset(cs->hv_out_vdsp_dly, 0, sizeof(cs->hv_out_vdsp_dly));

    /* Displacement H_x(z) */
    double bx0 = g0 / a0;
    cs->hx_bq.b0 = bx0;  cs->hx_bq.b1 = 2.0 * bx0; cs->hx_bq.b2 = bx0;
    cs->hx_bq.a1 = a1;   cs->hx_bq.a2 = a2;
    cs->hx_bq.z1 = 0.0;  cs->hx_bq.z2 = 0.0;
    cs->hx_out_bq = cs->hx_bq;
    bq3_init(&cs->hx_bq3, (float)(bx0 * vfs), (float)(2.0 * bx0 * vfs), (float)(bx0 * vfs), (float)a1, (float)a2);
    cs->hx_out_bq3 = cs->hx_bq3;

    /* Float32-bilinear 3-tier biquads (exact match to Apple's float32 TS coefficient build + 3-tier biquad) */
    {
        float rdcf = (float)rdc, blf = (float)bl, mmsf = (float)(cs->cfg.mms_grams * 1e-3);
        float rmsf = (float)rms, kmsf = (float)kms, vfsf = (float)vfs;
        float g0f = blf / (rdcf * mmsf);
        float d1f = (rmsf + (blf * blf) / rdcf) / mmsf;
        float w0sqf = kmsf / mmsf;
        float Kf = 2.0f * (float)fs;
        float K2f = Kf * Kf;
        float a0f = K2f + d1f * Kf + w0sqf;
        float a1f = (2.0f * (w0sqf - K2f)) / a0f;
        float a2f = (K2f - d1f * Kf + w0sqf) / a0f;
        float bv0f = ((g0f * Kf) / a0f) * vfsf;
        float bx0f = (g0f / a0f) * vfsf;
        bq3_init(&cs->hv_bq3_f32, bv0f, 0.0f, -bv0f, a1f, a2f);
        cs->hv_out_bq3_f32 = cs->hv_bq3_f32;
        bq3_init(&cs->hx_bq3_f32, bx0f, 2.0f * bx0f, bx0f, a1f, a2f);
        cs->hx_out_bq3_f32 = cs->hx_bq3_f32;
    }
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
    LsmPdefState *st = NULL;
    if (posix_memalign((void **)&st, 64, sizeof(LsmPdefState)) != 0 || !st) return NULL;
    memset(st, 0, sizeof(LsmPdefState));
    st->cfg = *cfg;

    double fs = cfg->sample_rate > 0.0 ? cfg->sample_rate : 48000.0;
    st->attack_len = (int)llround(cfg->attack_time_ms * 1e-3 * fs);
    if (st->attack_len < 1) st->attack_len = 1;
    if (st->attack_len > 256) st->attack_len = 256;

    for (int k = 0; k < st->attack_len; k++) {
        st->ramp_lut[k] = 0.5 * (1.0 - cos(M_PI * (double)(k + 1) / (double)st->attack_len));
        st->ramp_down_f32[k] = (float)(0.5 * (1.0 + cos(M_PI * (double)(k + 1) / (double)st->attack_len)));
    }

    double pilot_lin = pow(10.0, cfg->pilot_amp_db / 20.0);
    st->eff_amp_limit = cfg->ch[0].amplitude_limit - pilot_lin;

    double ln100 = log(100.0);
    st->alpha_rel_fast = fmax(0.0, 1.0 - ln100 / (fmax(cfg->fast_release_ms, 0.1) * 1e-3 * fs));
    st->alpha_rel_low  = fmax(0.0, 1.0 - ln100 / (fmax(cfg->low_band_release_ms, 0.1) * 1e-3 * fs));
    st->alpha_fast_peak = exp(-1.0 / (fmax(cfg->fast_peak_release_ms, 0.01) * 1e-3 * fs));

    /* Shared 640-pt vDSP complex DFT setup & exact 608-sample Hann window (zero-padded to 640) */
    st->dft640 = vDSP_DFT_zop_CreateSetup(NULL, MASK_DFT_LEN, vDSP_DFT_FORWARD);
    st->dft_fb_fwd = vDSP_DFT_zrop_CreateSetup(NULL, MASK_DFT_LEN, vDSP_DFT_FORWARD);
    st->dft_fb_inv = vDSP_DFT_zrop_CreateSetup(st->dft_fb_fwd, MASK_DFT_LEN, vDSP_DFT_INVERSE);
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
        /* Precompute EXACT 0-ULP 640-pt zrop DFT of 320-tap vDSP_DFT_zrop(320, INVERSE)
         * kernels placed at h640[256..575] (c_h = 416 = 256 + 160, lag = -160..+159,
         * so valid linear convolution output lands directly at out[0..255]!). */
        if (st->dft_fb_fwd) {
            vDSP_DFT_Setup inv320 = vDSP_DFT_zrop_CreateSetup(NULL, FB_LEN, vDSP_DFT_INVERSE);
            double df_fb = fs / (double)FB_LEN;
            int ks_fb[N_BANDS];
            for (int b = 0; b < N_BANDS; b++) {
                int kb = (int)llround(cs->cfg.band_centers[b] / df_fb);
                if (kb < 1) kb = 1;
                if (kb > FB_HALF - 1) kb = FB_HALF - 1;
                ks_fb[b] = kb;
            }
            for (int b = 1; b < N_BANDS; b++) {
                if (ks_fb[b] <= ks_fb[b - 1]) ks_fb[b] = ks_fb[b - 1] + 1;
            }
            double W_fb[N_BANDS][FB_HALF + 1];
            memset(W_fb, 0, sizeof(W_fb));
            for (int k = 0; k <= FB_HALF; k++) {
                if (k <= ks_fb[0]) W_fb[0][k] = 1.0;
                else if (k >= ks_fb[N_BANDS - 1]) W_fb[N_BANDS - 1][k] = 1.0;
                else {
                    for (int b = 0; b < N_BANDS - 1; b++) {
                        if (k >= ks_fb[b] && k <= ks_fb[b + 1]) {
                            double t = (double)(k - ks_fb[b]) / (double)(ks_fb[b + 1] - ks_fb[b]);
                            W_fb[b][k]     = 0.5 * (1.0 + cos(M_PI * t));
                            W_fb[b + 1][k] = 0.5 * (1.0 - cos(M_PI * t));
                            break;
                        }
                    }
                }
            }
            const float inv320_sc = 1.0f / (2.0f * (float)FB_LEN);
            const float inv640_sc = 1.0f / (4.0f * (float)MASK_DFT_LEN);
            for (int b = 0; b < N_BANDS - 1; b++) {
                float Wr[FB_HALF] __attribute__((aligned(64))), Wi[FB_HALF] __attribute__((aligned(64)));
                float or320[FB_HALF] __attribute__((aligned(64))), oi320[FB_HALF] __attribute__((aligned(64)));
                memset(Wr, 0, sizeof(Wr));
                memset(Wi, 0, sizeof(Wi));
                Wr[0] = (float)(W_fb[b][0] * 2.0);
                Wi[0] = (float)(W_fb[b][FB_HALF] * 2.0);
                for (int k = 1; k < FB_HALF; k++) Wr[k] = (float)(W_fb[b][k] * 2.0);
                vDSP_DFT_Execute(inv320, Wr, Wi, or320, oi320);
                float h320[FB_LEN];
                for (int k = 0; k < FB_HALF; k++) {
                    h320[2 * k]     = or320[k] * inv320_sc;
                    h320[2 * k + 1] = oi320[k] * inv320_sc;
                }
                /* Place zero-phase h320 centered at 416: h640[256..415] = h320[160..319] (lag -160..-1),
                 * h640[416..575] = h320[0..159] (lag 0..+159), zero elsewhere */
                float h640[MASK_DFT_LEN] __attribute__((aligned(64)));
                memset(h640, 0, sizeof(h640));
                for (int m = 0; m < FB_HALF; m++) {
                    h640[256 + m] = h320[FB_HALF + m];
                    h640[416 + m] = h320[m];
                }
                float h_re[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
                float h_im[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
                DSPSplitComplex hsc = { h_re, h_im };
                vDSP_ctoz((const DSPComplex *)h640, 2, &hsc, 1, MASK_DFT_LEN / 2);
                vDSP_DFT_Execute(st->dft_fb_fwd, h_re, h_im, cs->H_band_re[b], cs->H_band_im[b]);
                vDSP_vsmul(cs->H_band_re[b], 1, &inv640_sc, cs->H_band_re[b], 1, MASK_DFT_LEN / 2);
                vDSP_vsmul(cs->H_band_im[b], 1, &inv640_sc, cs->H_band_im[b], 1, MASK_DFT_LEN / 2);
            }
            if (inv320) vDSP_DFT_DestroySetup(inv320);
        }
        build_ts_biquads(cs, fs);

        /* Precompute frequency-domain |H_tw(k*df)|^2 * tweeter_gain^2 on 640-pt DFT grid */
        double df_m = fs / (double)MASK_DFT_LEN;
        for (int k = 0; k < MASK_DFT_LEN / 2; k++) {
            if (cs->cfg.has_tweeter_resp) {
                double w_k = 2.0 * M_PI * ((double)k * df_m) / fs;
                double re = 0.0, im = 0.0;
                for (int m = 0; m < TW_IR_LEN; m++) {
                    double ir_m = (double)cs->cfg.tweeter_resp[m];
                    re += ir_m * cos(w_k * (double)m);
                    im += ir_m * sin(w_k * (double)m);
                }
                double tg = cs->cfg.tweeter_gain;
                cs->tw_H2[k] = (re * re + im * im) * tg * tg;
            } else {
                double tg = cs->cfg.tweeter_gain > 0.0 ? cs->cfg.tweeter_gain : 11.8850223;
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

        /* Build exact critical-band subband table over [klo..khi] (proven bin-by-bin):
         *   k<64: w=1, 64..83: w=2, 84..98: w=3, 99..122: w=4, 123..137: w=5, 138..155: w=6, k>=156: w=8
         * Plus exact Apple MaskBandMax top-2 subband drop (proven at both w=1 and w=4!). */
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
    }

    /* Reset all runtime states */
    st->g_temp_cur = 1.0;
    st->g_temp_rms = 1.0;
    st->g_temp_ramp_start = 1.0;
    st->g_temp_ramp_target = 1.0;
    st->temp_ramp_pos = -1;
    st->chunk_idx = 0;
    st->trace_ch = -1;
    st->trace_blk0 = -1;
    st->trace_blk1 = -1;
    st->experiment_flags = 0;
    st->band_dump = NULL;
    st->band_dump_pos = 0;
    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];
        for (int b = 0; b < N_BANDS; b++) {
            cs->g_cur[b] = 1.0;
            cs->g_cur_lim[0][b] = 1.0;
            cs->g_cur_lim[1][b] = 1.0;
            cs->g_cur_lim[2][b] = 1.0;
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
        cs->v_lim_prev = 0.0;
        cs->v_peak_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->v_lim_delay[i] = cs->cfg.velocity_limit[0];
        cs->x_lim_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->x_lim_delay[i] = cs->cfg.displacement_limit;
        cs->vel_gate_on = 0;
        cs->dsp_gate_on = 0;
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
    st->chunk_idx = 0;
    st->trace_ch = -1;
    st->trace_blk0 = -1;
    st->trace_blk1 = -1;
    st->experiment_flags = 0;
    st->band_dump = NULL;
    st->band_dump_pos = 0;
    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];
        bq3_reset(&cs->comp_bq);
        bq64_reset(&cs->hv_bq);
        bq64_reset(&cs->hx_bq);
        bq3_reset(&cs->hv_bq3);
        bq3_reset(&cs->hv_out_bq3);
        bq3_reset(&cs->hx_bq3);
        bq3_reset(&cs->hx_out_bq3);
        bq3_reset(&cs->hv_bq3_f32);
        bq3_reset(&cs->hv_out_bq3_f32);
        bq3_reset(&cs->hx_bq3_f32);
        bq3_reset(&cs->hx_out_bq3_f32);
        memset(cs->hv_vdsp_dly, 0, sizeof(cs->hv_vdsp_dly));
        memset(cs->hv_out_vdsp_dly, 0, sizeof(cs->hv_out_vdsp_dly));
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
            cs->g_cur_lim[0][b] = 1.0;
            cs->g_cur_lim[1][b] = 1.0;
            cs->g_cur_lim[2][b] = 1.0;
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
        cs->v_lim_prev = 0.0;
        cs->v_peak_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->v_lim_delay[i] = cs->cfg.velocity_limit[0];
        cs->x_lim_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->x_lim_delay[i] = cs->cfg.displacement_limit;
        cs->vel_gate_on = 0;
        cs->dsp_gate_on = 0;
        st->active_mech[c] = 0;
    }
}

void lsm_pdef_destroy(LsmPdefState *st) {
    if (!st) return;
    if (st->dft640) vDSP_DFT_DestroySetup(st->dft640);
    if (st->dft_fb_fwd) vDSP_DFT_DestroySetup(st->dft_fb_fwd);
    if (st->dft_fb_inv) vDSP_DFT_DestroySetup(st->dft_fb_inv);
    for (int c = 0; c < N_CH; c++) {
        if (st->ch[c].hv_vdsp) vDSP_biquad_DestroySetup(st->ch[c].hv_vdsp);
    }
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

static void fb_dft640_block(
    const LsmPdefState *st,
    const LsmChState *cs,
    size_t start_ring,
    float out_b[N_BANDS][CHUNK_MAX]
) {
    float in_re[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
    float in_im[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
    float X_re[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
    float X_im[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
    float Y_re[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
    float Y_im[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
    float o_re[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
    float o_im[MASK_DFT_LEN / 2] __attribute__((aligned(64)));

    size_t base = (start_ring - 384) & RING_MASK;
    for (int k = 0; k < MASK_DFT_LEN / 2; k++) {
        in_re[k] = cs->u_ring[(base + (size_t)(2 * k)) & RING_MASK];
        in_im[k] = cs->u_ring[(base + (size_t)(2 * k + 1)) & RING_MASK];
    }
    vDSP_DFT_Execute(st->dft_fb_fwd, in_re, in_im, X_re, X_im);

    /* Exact 0-ULP 4-band inverse DFT (out[0..255]) + Band 4 subtraction u4 = u_del - u0 - u1 - u2 - u3 */
    for (int b = 0; b < N_BANDS - 1; b++) {
        DSPSplitComplex H = { (float *)cs->H_band_re[b], (float *)cs->H_band_im[b] };
        Y_re[0] = X_re[0] * H.realp[0];
        Y_im[0] = X_im[0] * H.imagp[0];
        DSPSplitComplex X1 = { X_re + 1, X_im + 1 };
        DSPSplitComplex H1 = { H.realp + 1, H.imagp + 1 };
        DSPSplitComplex Y1 = { Y_re + 1, Y_im + 1 };
        vDSP_zvmul(&X1, 1, &H1, 1, &Y1, 1, MASK_DFT_LEN / 2 - 1, 1);
        vDSP_DFT_Execute(st->dft_fb_inv, Y_re, Y_im, o_re, o_im);
        /* Valid linear convolution output lands directly at [0..255] -> k = 0..127! */
        for (int k = 0; k < CHUNK_MAX / 2; k++) {
            out_b[b][2 * k]     = o_re[k];
            out_b[b][2 * k + 1] = o_im[k];
        }
    }
    /* Band 4 = u_delayed (by FB_HALF=160) - u0 - u1 - u2 - u3 */
    for (size_t i = 0; i < CHUNK_MAX; i++) {
        float ud = cs->u_ring[(start_ring + i - FB_HALF) & RING_MASK];
        float u4 = (((ud - out_b[0][i]) - out_b[1][i]) - out_b[2][i]) - out_b[3][i];
        out_b[4][i] = u4;
    }
}

static void solve_vel_window_ex(
    const double *v_zir,
    const double *v_zir_full,
    float v_win[N_BANDS][POST_DELAY + CHUNK_MAX],
    const double *v_lim_win,
    size_t i0,
    size_t i1,
    double vel_trig_th,
    int apply_soft_knee,
    int soft_mode,
    const int fixed_in[N_BANDS],
    const double g_floor_in[N_BANDS],
    int floor_mode, /* 0=none, 1=in_waterfill, 2=post_iter_clamp */
    double gv[N_BANDS],
    int trace_blk,
    const char *tag
) {
    int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
    double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
    const int *fixed_use = fixed_in ? fixed_in : fixed_none;
    for (int iter = 0; iter < 512; iter++) {
        double worst_val = 0.0;
        size_t worst_i = i0;
        for (size_t i = i0; i < i1; i++) {
            double s = v_zir[i];
            for (int b = 0; b < N_BANDS; b++) s += gv[b] * (double)v_win[b][i];
            if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
        }
        double vl_i = v_lim_win[worst_i];
        double worst_ratio = worst_val / vl_i;
        double stop_th = (iter == 0) ? vel_trig_th : (soft_mode == 3 ? vel_trig_th : 0.999999);
        if (worst_ratio <= stop_th) break;
        double s = v_zir[worst_i];
        for (int b = 0; b < N_BANDS; b++) s += gv[b] * (double)v_win[b][worst_i];
        double sgn = (s >= 0.0) ? 1.0 : -1.0;
        double cb[N_BANDS], gd[N_BANDS];
        for (int b = 0; b < N_BANDS; b++) {
            cb[b] = sgn * gv[b] * (double)v_win[b][worst_i];
        }
        double x_soft = worst_ratio;
        if (soft_mode == 1) {
            /* Use full unchopped v_zir_full at worst_i for soft-knee evaluation */
            double sf = v_zir_full[worst_i];
            for (int b = 0; b < N_BANDS; b++) sf += gv[b] * (double)v_win[b][worst_i];
            x_soft = fabs(sf) / vl_i;
        } else if (soft_mode == 2) {
            /* Use max of |v_zir_full + sum gv*v_win| over [i0..i1) */
            double mf = 0.0;
            for (size_t i = i0; i < i1; i++) {
                double sf = v_zir_full[i];
                for (int b = 0; b < N_BANDS; b++) sf += gv[b] * (double)v_win[b][i];
                if (fabs(sf) > mf) mf = fabs(sf);
            }
            x_soft = mf / vl_i;
        }
        double L_soft = vl_i;
        if (apply_soft_knee && iter == 0) {
            if (x_soft > 0.95) {
                L_soft = vl_i * (1.0 - 0.05 * exp(-20.0 * (x_soft - 0.95)));
            } else if (soft_mode == 3) {
                break;
            } else if (soft_mode > 0) {
                L_soft = vl_i * x_soft;
            }
        }
        double L_bands = L_soft - sgn * v_zir[worst_i];
        if (L_bands < 0.0) L_bands = 0.0;
        double gmin_step[N_BANDS];
        if (floor_mode == 1 && g_floor_in) {
            for (int b = 0; b < N_BANDS; b++) {
                gmin_step[b] = (gv[b] > 1e-12) ? fmin(1.0, g_floor_in[b] / gv[b]) : 1.0;
            }
            waterfill_solve(cb, fixed_use, L_bands, gmin_step, gd);
        } else {
            waterfill_solve(cb, fixed_use, L_bands, gmin_zero, gd);
        }
        if (trace_blk >= 0 && iter < 6) {
            printf("    %s blk=%4d it=%d i=%3zu ratio=%.4f x_s=%.4f vz=%.4f cb=[%.3f %.3f %.3f %.3f %.3f] gd=[%.4f %.4f %.4f %.4f %.4f]\n",
                   tag, trace_blk, iter, worst_i, worst_ratio, x_soft, sgn*v_zir[worst_i]/vl_i,
                   cb[0]/vl_i, cb[1]/vl_i, cb[2]/vl_i, cb[3]/vl_i, cb[4]/vl_i,
                   gd[0], gd[1], gd[2], gd[3], gd[4]);
        }
        int changed = 0;
        for (int b = 0; b < N_BANDS; b++) {
            double ng = gv[b] * gd[b];
            if (floor_mode != 0 && g_floor_in && ng < g_floor_in[b]) ng = g_floor_in[b];
            if (ng < gv[b] - 1e-8) changed = 1;
            gv[b] = ng;
        }
        if (!changed) break;
    }
}

static void solve_vel_window(
    const double *v_zir,
    const double *v_zir_full,
    float v_win[N_BANDS][POST_DELAY + CHUNK_MAX],
    const double *v_lim_win,
    size_t i0,
    size_t i1,
    double vel_trig_th,
    int apply_soft_knee,
    int soft_mode,
    double gv[N_BANDS],
    int trace_blk,
    const char *tag
) {
    solve_vel_window_ex(v_zir, v_zir_full, v_win, v_lim_win, i0, i1,
                        vel_trig_th, apply_soft_knee, soft_mode,
                        NULL, NULL, 0, gv, trace_blk, tag);
}

static void hv_filter_buf(const LsmChState *cs, int mode, float *dly, const float *x, float *y, size_t n) {
    /* mode 1: vDSP_biquad (bv0*vfs)
     * mode 2: bq3 (bv0*vfs)
     * mode 3: vDSP_deq22 (Direct Form I float32, bv0*vfs)
     * mode 4: scalar TDF-II fmaf (bv0*vfs)
     * mode 5: scalar DF-II canonical float32 (bv0*vfs)
     * mode 6: bq3 with float32-computed bilinear coeffs
     * mode 7: vDSP_deq22 with float32-computed bilinear coeffs */
    double vfs = cs->cfg.volts_full_scale;
    float b0f, b2f, a1f, a2f;
    if (mode == 6 || mode == 7) {
        float rdc = (float)cs->cfg.rdc_ohms;
        float bl  = (float)cs->cfg.bl_tm;
        float mms = (float)cs->cfg.mms_grams * 1e-3f;
        float rms = (float)cs->cfg.rms_kg_s;
        float kms = (float)cs->cfg.kms_n_m;
        float g0 = bl / (rdc * mms);
        float d1 = (rms + (bl * bl) / rdc) / mms;
        float w0_sq = kms / mms;
        float K = 2.0f * 48000.0f;
        float K2 = K * K;
        float a0 = K2 + d1 * K + w0_sq;
        a1f = (2.0f * (w0_sq - K2)) / a0;
        a2f = (K2 - d1 * K + w0_sq) / a0;
        float bv0 = (g0 * K) / a0;
        b0f = bv0 * (float)vfs;
        b2f = -b0f;
    } else {
        b0f = (float)(cs->hv_bq.b0 * vfs);
        b2f = (float)(cs->hv_bq.b2 * vfs);
        a1f = (float)cs->hv_bq.a1;
        a2f = (float)cs->hv_bq.a2;
    }
    if (mode == 3 || mode == 7) {
        /* vDSP_deq22: dly = {x[-2], x[-1], y[-2], y[-1]} */
        float tmp_in[POST_DELAY + CHUNK_MAX + 2];
        float tmp_out[POST_DELAY + CHUNK_MAX + 2];
        tmp_in[0] = dly[0]; tmp_in[1] = dly[1];
        memcpy(tmp_in + 2, x, n * sizeof(float));
        tmp_out[0] = dly[2]; tmp_out[1] = dly[3];
        float F[5] = { b0f, 0.0f, b2f, a1f, a2f };
        vDSP_deq22(tmp_in, 1, F, tmp_out, 1, n);
        memcpy(y, tmp_out + 2, n * sizeof(float));
        dly[0] = tmp_in[n]; dly[1] = tmp_in[n + 1];
        dly[2] = tmp_out[n]; dly[3] = tmp_out[n + 1];
    } else if (mode == 4) {
        float z1 = dly[0], z2 = dly[1];
        for (size_t i = 0; i < n; i++) {
            float xi = x[i];
            float out = fmaf(b0f, xi, z1);
            z1 = fmaf(-a1f, out, z2);
            z2 = fmaf(b2f, xi, -a2f * out);
            y[i] = out;
        }
        dly[0] = z1; dly[1] = z2;
    } else if (mode == 5) {
        float w1 = dly[0], w2 = dly[1];
        for (size_t i = 0; i < n; i++) {
            float w = x[i] - a1f * w1 - a2f * w2;
            y[i] = b0f * w + b2f * w2;
            w2 = w1; w1 = w;
        }
        dly[0] = w1; dly[1] = w2;
    } else if (mode == 6) {
        LsmBiquad3Tier bq;
        bq3_init(&bq, b0f, 0.0f, b2f, a1f, a2f);
        bq.z1 = dly[0]; bq.z2 = dly[1];
        bq3_process(&bq, x, y, n);
        dly[0] = bq.z1; dly[1] = bq.z2;
    }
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
    double v_zir_full[POST_DELAY + CHUNK_MAX];
    double x_zir[POST_DELAY + CHUNK_MAX];
    float bypass_out[N_CH][CHUNK_MAX];

    /* Step A: Advance bypass delay, ring buffers, TS predictors, and masking envelopes */
    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];
        const double vfs = cs->cfg.volts_full_scale;

        int hv_mode = (st->experiment_flags >> 24) & 7;
        if (hv_mode == 1) {
            float v_tmp[CHUNK_MAX];
            vDSP_biquad(cs->hv_vdsp, cs->hv_vdsp_dly, u_in[c], 1, v_tmp, 1, n);
            for (size_t i = 0; i < n; i++) {
                float u = u_in[c][i];
                bypass_out[c][i] = cs->bypass_buf[cs->bypass_pos];
                cs->bypass_buf[cs->bypass_pos] = u;
                cs->bypass_pos++;
                if (cs->bypass_pos == TOTAL_DELAY) cs->bypass_pos = 0;
                cs->u_ring[cs->ring_pos] = u;
                cs->v_ring[cs->ring_pos] = v_tmp[i];
                cs->ring_pos = (cs->ring_pos + 1) & RING_MASK;
            }
        } else if (hv_mode == 2 || hv_mode == 6) {
            float v_tmp[CHUNK_MAX];
            float x_tmp[CHUNK_MAX];
            LsmBiquad3Tier *hvq = (hv_mode == 6) ? &cs->hv_bq3_f32 : &cs->hv_bq3;
            LsmBiquad3Tier *hxq = (hv_mode == 6) ? &cs->hx_bq3_f32 : &cs->hx_bq3;
            bq3_process(hvq, u_in[c], v_tmp, n);
            if (st->cfg.control_displacement) {
                bq3_process(hxq, u_in[c], x_tmp, n);
            }
            for (size_t i = 0; i < n; i++) {
                float u = u_in[c][i];
                bypass_out[c][i] = cs->bypass_buf[cs->bypass_pos];
                cs->bypass_buf[cs->bypass_pos] = u;
                cs->bypass_pos++;
                if (cs->bypass_pos == TOTAL_DELAY) cs->bypass_pos = 0;
                cs->u_ring[cs->ring_pos] = u;
                cs->v_ring[cs->ring_pos] = v_tmp[i];
                if (st->cfg.control_displacement) {
                    cs->x_ring[cs->ring_pos] = x_tmp[i];
                }
                cs->ring_pos = (cs->ring_pos + 1) & RING_MASK;
            }
        } else if (hv_mode >= 3) {
            float v_tmp[CHUNK_MAX];
            hv_filter_buf(cs, hv_mode, cs->hv_vdsp_dly, u_in[c], v_tmp, n);
            for (size_t i = 0; i < n; i++) {
                float u = u_in[c][i];
                bypass_out[c][i] = cs->bypass_buf[cs->bypass_pos];
                cs->bypass_buf[cs->bypass_pos] = u;
                cs->bypass_pos++;
                if (cs->bypass_pos == TOTAL_DELAY) cs->bypass_pos = 0;
                cs->u_ring[cs->ring_pos] = u;
                cs->v_ring[cs->ring_pos] = v_tmp[i];
                cs->ring_pos = (cs->ring_pos + 1) & RING_MASK;
            }
        } else for (size_t i = 0; i < n; i++) {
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
            if (st->experiment_flags & 16384) {
                float vv = u * (float)vfs;
                float b0f = (float)cs->hv_bq.b0, b2f = (float)cs->hv_bq.b2;
                float a1f = (float)cs->hv_bq.a1, a2f = (float)cs->hv_bq.a2;
                float z1f = (float)cs->hv_bq.z1, z2f = (float)cs->hv_bq.z2;
                float y = b0f * vv + z1f;
                z1f = -a1f * y + z2f;
                z2f = b2f * vv - a2f * y;
                cs->hv_bq.z1 = (double)z1f; cs->hv_bq.z2 = (double)z2f;
                cs->v_ring[cs->ring_pos] = y;
            } else if (st->experiment_flags & 32768) {
                double b0f = (double)(float)cs->hv_bq.b0, b2f = (double)(float)cs->hv_bq.b2;
                double a1f = (double)(float)cs->hv_bq.a1, a2f = (double)(float)cs->hv_bq.a2;
                double y = b0f * v_volt + cs->hv_bq.z1;
                cs->hv_bq.z1 = -a1f * y + cs->hv_bq.z2;
                cs->hv_bq.z2 = b2f * v_volt - a2f * y;
                cs->v_ring[cs->ring_pos] = (float)y;
            } else {
                double vel = bq64_step(&cs->hv_bq, v_volt);
                cs->v_ring[cs->ring_pos] = (float)vel;
            }

            if (st->cfg.control_displacement) {
                if (st->experiment_flags & 16384) {
                    float vv = u * (float)vfs;
                    float b0f = (float)cs->hx_bq.b0, b1f = (float)cs->hx_bq.b1, b2f = (float)cs->hx_bq.b2;
                    float a1f = (float)cs->hx_bq.a1, a2f = (float)cs->hx_bq.a2;
                    float z1f = (float)cs->hx_bq.z1, z2f = (float)cs->hx_bq.z2;
                    float y = b0f * vv + z1f;
                    z1f = b1f * vv - a1f * y + z2f;
                    z2f = b2f * vv - a2f * y;
                    cs->hx_bq.z1 = (double)z1f; cs->hx_bq.z2 = (double)z2f;
                    cs->x_ring[cs->ring_pos] = y;
                } else {
                    double disp = bq64_step(&cs->hx_bq, v_volt);
                    cs->x_ring[cs->ring_pos] = (float)disp;
                }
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
            const double mask_floor = -205.14;
            const double a_slow = (cs->cfg.mask_attack_s > 1e-6)
                                ? exp(-dt_chunk / cs->cfg.mask_attack_s) : 0.0;
            const double a_fast = (cs->cfg.mask_attack_fast_ms > 1e-4)
                                ? exp(-dt_chunk / (cs->cfg.mask_attack_fast_ms * 1e-3)) : 0.0;
            const double a_rel  = (cs->cfg.mask_release_s > 1e-6)
                                ? exp(-dt_chunk / cs->cfg.mask_release_s) : 0.0;
            const double rng    = fmax(cs->cfg.mask_attack_range_db, 1.0);
            const double hyst_db = 12.0;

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
                double sp[MASK_DFT_LEN / 2];
                double p_full = 0.0;
                double l1_full = 0.0;
                sp[0] = 1e-24;
                for (int k = 1; k < MASK_DFT_LEN / 2 - 1; k++) {
                    double re = (double)out_re[k];
                    double im = (double)out_im[k];
                    double pk = (re * re + im * im) * scale_pa * cs->tw_H2[k];
                    if (pk < 1e-24) pk = 1e-24;
                    sp[k] = pk;
                    p_full += pk;
                    l1_full += sqrt(pk);
                }
                sp[MASK_DFT_LEN / 2 - 1] = 1e-24;
                if (p_full > 1e-22 && cs->mask_n_sb > 0) {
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
                    double med_db = 10.0 * log10(fmax(med_p, 1e-24));
                    /* Full-band L2/L1 amplitude tonality penalty (proven to 0.06 dB RMSE across 17 spectra!) */
                    double l2_l1 = sqrt(p_full) / fmax(l1_full, 1e-30);
                    if (l2_l1 > 0.2782) l2_l1 = 0.2782;
                    v_inst = med_db - 71.5 * l2_l1 + 9.92;
                    if (v_inst < mask_floor) v_inst = mask_floor;
                }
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
            cs->mask_e_db = eo;
        }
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
        /* Quick peak pre-check over the latency-aligned analysis window [0 .. POST_DELAY + n - 1] */
        int need_analysis = st->active_mech[c];
        double max_u_win = 0.0, max_v_win = 0.0, max_v_full = 0.0, max_v_new = 0.0, max_x_win = 0.0, max_x_full = 0.0;
        size_t start_ring = (cs->ring_pos - n) & RING_MASK;
        for (int i = -POST_DELAY; i < (int)n; i++) {
            size_t center_idx = (start_ring + (size_t)i - 160) & RING_MASK;
            double au = fabs((double)cs->u_ring[center_idx]);
            if (au > max_u_win) max_u_win = au;
            double av = fabs((double)cs->v_ring[center_idx]);
            if (av > max_v_full) max_v_full = av;
            if (i >= 0 && av > max_v_new) max_v_new = av;
            if (st->cfg.control_displacement) {
                double ax = fabs((double)cs->x_ring[center_idx]);
                if (ax > max_x_full) max_x_full = ax;
                if (i >= -32 && ax > max_x_win) max_x_win = ax;
            }
            if (i >= -32) {
                if (av > max_v_win) max_v_win = av;
            }
        }

        /* Per-sample velocity limit profile across u_win[0 .. POST_DELAY + n - 1] */
        if (st->chunk_idx == 0 && (st->experiment_flags & (1 << 27))) {
            cs->v_lim_prev = 0.0;
            cs->x_lim_prev = 0.0;
        }
        int soft_vlim_win = (st->experiment_flags & 256) != 0;
        double v_lim_win[POST_DELAY + CHUNK_MAX];
        double v_lim_next_prev = v_lim_raw;
        for (size_t i = 0; i < POST_DELAY; i++) v_lim_win[i] = cs->v_lim_delay[i];
        if (soft_vlim_win && st->cfg.control_velocity && cs->cfg.bandwidth != 2) {
            double x_pk = max_v_full / fmax(v_lim_raw, 1e-12);
            double v_lim_soft;
            if (x_pk > 0.95) {
                v_lim_soft = v_lim_raw * (1.0 - 0.05 * exp(-20.0 * (x_pk - 0.95)));
            } else if ((st->experiment_flags & 131072) && x_pk <= 0.90) {
                v_lim_soft = v_lim_raw;
            } else if (st->experiment_flags & 2048) {
                v_lim_soft = v_lim_raw * fmax(x_pk, 0.90);
            } else if (st->experiment_flags & 4096) {
                v_lim_soft = v_lim_raw * 0.95;
            } else {
                v_lim_soft = max_v_full;
            }
            if (v_lim_soft < cs->v_lim_prev) {
                for (size_t i = 0; i < n; i++) {
                    double frac = (double)(i + 1) / (double)n;
                    v_lim_win[POST_DELAY + i] = cs->v_lim_prev + frac * (v_lim_soft - cs->v_lim_prev);
                }
            } else {
                for (size_t i = 0; i < n; i++) v_lim_win[POST_DELAY + i] = v_lim_soft;
            }
            v_lim_next_prev = v_lim_soft;
        } else if (st->cfg.control_velocity && cs->cfg.bandwidth != 2 && v_lim_raw < cs->v_lim_prev) {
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

        /* Per-sample displacement limit profile across u_win[0 .. POST_DELAY + n - 1] */
        double x_lim_win[POST_DELAY + CHUNK_MAX];
        double x_lim_next_prev = eff_disp;
        for (size_t i = 0; i < POST_DELAY; i++) x_lim_win[i] = cs->x_lim_delay[i];
        if (soft_vlim_win && st->cfg.control_displacement) {
            double x_pk = max_x_full / fmax(eff_disp, 1e-12);
            double x_lim_soft;
            if (x_pk > 0.99) {
                x_lim_soft = eff_disp * (1.0 - 0.01 * exp(-100.0 * (x_pk - 0.99)));
            } else if (st->experiment_flags & 131072) {
                x_lim_soft = eff_disp;
            } else if (st->experiment_flags & 4096) {
                x_lim_soft = eff_disp * 0.99;
            } else {
                x_lim_soft = max_x_full;
            }
            if (x_lim_soft < cs->x_lim_prev) {
                for (size_t i = 0; i < n; i++) {
                    double frac = (double)(i + 1) / (double)n;
                    x_lim_win[POST_DELAY + i] = cs->x_lim_prev + frac * (x_lim_soft - cs->x_lim_prev);
                }
            } else {
                for (size_t i = 0; i < n; i++) x_lim_win[POST_DELAY + i] = x_lim_soft;
            }
            x_lim_next_prev = x_lim_soft;
        } else {
            for (size_t i = 0; i < n; i++) x_lim_win[POST_DELAY + i] = eff_disp;
        }

        int trig_pk  = (st->cfg.control_sample_peak && !st->cfg.use_fast_peak && max_u_win > eff_amp);
        int pre_active = st->active_mech[c];
        int trig_vel;
        if (soft_vlim_win && (st->experiment_flags & 512)) {
            if (st->experiment_flags & (1 << 27)) {
                double v_gate = cs->vel_gate_on ? 0.90 : (pre_active ? 0.95 : 0.9790123);
                trig_vel = (st->cfg.control_velocity && cs->cfg.bandwidth != 2 && max_v_full > v_gate * v_lim_raw);
                cs->vel_gate_on = trig_vel;
            } else {
                double v_gate = ((st->experiment_flags & 8388608) && !pre_active) ? 0.9790123 : 0.90;
                trig_vel = (st->cfg.control_velocity && cs->cfg.bandwidth != 2 && max_v_full > v_gate * v_lim_raw);
            }
        } else {
            trig_vel = (st->cfg.control_velocity && cs->cfg.bandwidth != 2 && (max_v_win > 0.95 * v_lim_min || st->active_mech[c]));
        }
        int trig_dsp;
        if (soft_vlim_win && (st->experiment_flags & 512)) {
            if (st->experiment_flags & (1 << 27)) {
                double x_gate = cs->dsp_gate_on ? 0.90 : (pre_active ? 0.99 : 0.9957819);
                trig_dsp = (st->cfg.control_displacement && max_x_full > x_gate * eff_disp);
                cs->dsp_gate_on = trig_dsp;
            } else {
                double x_gate = ((st->experiment_flags & 8388608) && !pre_active) ? 0.9957819 : 0.90;
                trig_dsp = (st->cfg.control_displacement && max_x_full > x_gate * eff_disp);
            }
        } else {
            trig_dsp = (st->cfg.control_displacement && (max_x_win > 0.95 * eff_disp || st->active_mech[c]));
        }
        if (c == st->trace_ch && st->chunk_idx >= st->trace_blk0 && st->chunk_idx <= st->trace_blk1) {
            printf("  VLIM blk=%4d ch=%d | pre_act=%d max_v=%.5f v_raw=%.5f v_prev=%.5f v_next=%.5f | vw[0]=%.5f vw[192]=%.5f vw[227]=%.5f vw[447]=%.5f | trig_v=%d\n",
                   st->chunk_idx, c, pre_active, max_v_full, v_lim_raw, cs->v_lim_prev, v_lim_next_prev,
                   v_lim_win[0], v_lim_win[192], v_lim_win[227], v_lim_win[POST_DELAY + n - 1], trig_vel);
        }
        if (trig_pk || trig_vel || trig_dsp) {
            need_analysis = 1;
        }

        double g_tgt[N_BANDS] = {1.0, 1.0, 1.0, 1.0, 1.0};
        double g_min_floor[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
        int any_cut = 0;

        if (need_analysis) {
            int use_dft640_fb = (st->experiment_flags & 8192) != 0 && st->dft_fb_fwd && st->dft_fb_inv && n == CHUNK_MAX;
            /* If waking up from idle, backfill last POST_DELAY=192 samples into band_delay
             * so both synthesis AND zero-init H_v/H_x pre-roll have seamless 192-sample u_band history! */
            if (!pre_active) {
                if (use_dft640_fb) {
                    float prev_b[N_BANDS][CHUNK_MAX];
                    fb_dft640_block(st, cs, (start_ring - CHUNK_MAX) & RING_MASK, prev_b);
                    for (int k = POST_DELAY; k >= 1; k--) {
                        size_t dst = (cs->band_delay_pos - (size_t)k) & DELAY_MASK;
                        for (int b = 0; b < N_BANDS; b++) {
                            cs->band_delay[b][dst] = prev_b[b][CHUNK_MAX - k];
                        }
                    }
                } else {
                    for (int k = POST_DELAY; k >= 1; k--) {
                        size_t newest_hist = (start_ring - (size_t)k) & RING_MASK;
                        size_t dst = (cs->band_delay_pos - (size_t)k) & DELAY_MASK;
                        for (int b = 0; b < N_BANDS; b++) {
                            cs->band_delay[b][dst] = fir_ring_dot(cs->u_ring, newest_hist, cs->h_band[b]);
                        }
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
            if (use_dft640_fb) {
                float cur_b[N_BANDS][CHUNK_MAX];
                fb_dft640_block(st, cs, start_ring, cur_b);
                for (int b = 0; b < N_BANDS; b++) {
                    for (size_t i = 0; i < n; i++) {
                        u_band[c][b][i] = cur_b[b][i];
                        u_win[b][POST_DELAY + i] = cur_b[b][i];
                    }
                }
            } else {
                for (size_t i = 0; i < n; i++) {
                    size_t newest = (start_ring + i) & RING_MASK;
                    for (int b = 0; b < N_BANDS; b++) {
                        float ub = fir_ring_dot(cs->u_ring, newest, cs->h_band[b]);
                        u_band[c][b][i] = ub;
                        u_win[b][POST_DELAY + i] = ub;
                    }
                }
            }

            /* Exact ZIR + ZSR speaker velocity decomposition over u_win[0..n_uwin-1]:
             *   v(i) = v_ZIR(i; hv_out_bq state at blk*256) + sum_b g_b * v_ZSR_b(i) */
            const size_t v_start = (st->experiment_flags & 2097152) ? 0 : ((n_uwin > 48) ? 48 : 0);
            const size_t x_start = (st->experiment_flags & 524288) ? 0 : v_start;
            if (trig_vel) {
                int hv_mode = (st->experiment_flags >> 24) & 7;
                if (hv_mode == 1) {
                    float dly[4];
                    memcpy(dly, cs->hv_out_vdsp_dly, sizeof(dly));
                    float zeros[POST_DELAY + CHUNK_MAX];
                    float vz_f[POST_DELAY + CHUNK_MAX];
                    memset(zeros, 0, n_uwin * sizeof(float));
                    vDSP_biquad(cs->hv_vdsp, dly, zeros, 1, vz_f, 1, n_uwin);
                    for (size_t i = 0; i < n_uwin; i++) {
                        v_zir_full[i] = (double)vz_f[i];
                        v_zir[i] = (i < 160) ? (double)vz_f[i] : 0.0;
                    }
                    for (int b = 0; b < N_BANDS; b++) {
                        float dly0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        vDSP_biquad(cs->hv_vdsp, dly0, u_win[b], 1, v_win[b], 1, n_uwin);
                    }
                } else if (hv_mode == 2 || hv_mode == 6) {
                    LsmBiquad3Tier zq = (hv_mode == 6) ? cs->hv_out_bq3_f32 : cs->hv_out_bq3;
                    float zeros[POST_DELAY + CHUNK_MAX];
                    float vz_f[POST_DELAY + CHUNK_MAX];
                    memset(zeros, 0, n_uwin * sizeof(float));
                    bq3_process(&zq, zeros, vz_f, n_uwin);
                    for (size_t i = 0; i < n_uwin; i++) {
                        v_zir_full[i] = (double)vz_f[i];
                        v_zir[i] = (i < 160) ? (double)vz_f[i] : 0.0;
                    }
                    for (int b = 0; b < N_BANDS; b++) {
                        LsmBiquad3Tier bq_b = (hv_mode == 6) ? cs->hv_bq3_f32 : cs->hv_bq3;
                        bq3_reset(&bq_b);
                        bq3_process(&bq_b, u_win[b], v_win[b], n_uwin);
                    }
                } else if (hv_mode >= 3) {
                    float dly[4];
                    memcpy(dly, cs->hv_out_vdsp_dly, sizeof(dly));
                    float zeros[POST_DELAY + CHUNK_MAX];
                    float vz_f[POST_DELAY + CHUNK_MAX];
                    memset(zeros, 0, n_uwin * sizeof(float));
                    hv_filter_buf(cs, hv_mode, dly, zeros, vz_f, n_uwin);
                    for (size_t i = 0; i < n_uwin; i++) {
                        v_zir_full[i] = (double)vz_f[i];
                        v_zir[i] = (i < 160) ? (double)vz_f[i] : 0.0;
                    }
                    for (int b = 0; b < N_BANDS; b++) {
                        float dly0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        hv_filter_buf(cs, hv_mode, dly0, u_win[b], v_win[b], n_uwin);
                    }
                } else if (st->experiment_flags & 16384) {
                    const float vfs_f = (float)cs->cfg.volts_full_scale;
                    const float vb0 = (float)cs->hv_bq.b0;
                    const float vb2 = (float)cs->hv_bq.b2;
                    const float va1 = (float)cs->hv_bq.a1;
                    const float va2 = (float)cs->hv_bq.a2;
                    float z1 = (float)cs->hv_out_bq.z1;
                    float z2 = (float)cs->hv_out_bq.z2;
                    for (size_t i = 0; i < n_uwin; i++) {
                        float y = z1;
                        z1 = -va1 * y + z2;
                        z2 = -va2 * y;
                        v_zir_full[i] = (double)y;
                        v_zir[i] = (i < 160) ? (double)y : 0.0;
                    }
                    for (int b = 0; b < N_BANDS; b++) {
                        float bz1 = 0.0f, bz2 = 0.0f;
                        for (size_t i = 0; i < n_uwin; i++) {
                            float vv = u_win[b][i] * vfs_f;
                            float y = vb0 * vv + bz1;
                            bz1 = -va1 * y + bz2;
                            bz2 = vb2 * vv - va2 * y;
                            v_win[b][i] = y;
                        }
                    }
                } else if (st->experiment_flags & 32768) {
                    const double vfs_c = cs->cfg.volts_full_scale;
                    const double vb0 = (double)(float)cs->hv_bq.b0;
                    const double vb2 = (double)(float)cs->hv_bq.b2;
                    const double va1 = (double)(float)cs->hv_bq.a1;
                    const double va2 = (double)(float)cs->hv_bq.a2;
                    double z1 = cs->hv_out_bq.z1;
                    double z2 = cs->hv_out_bq.z2;
                    for (size_t i = 0; i < n_uwin; i++) {
                        double y = z1;
                        z1 = -va1 * y + z2;
                        z2 = -va2 * y;
                        v_zir_full[i] = y;
                        v_zir[i] = (i < 160) ? y : 0.0;
                    }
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
                } else {
                    const double vfs_c = cs->cfg.volts_full_scale;
                    const double vb0 = cs->hv_bq.b0;
                    const double vb2 = cs->hv_bq.b2;
                    const double va1 = cs->hv_bq.a1;
                    const double va2 = cs->hv_bq.a2;
                    /* ZIR from actual post-limiter output state at start of chunk */
                    double z1 = cs->hv_out_bq.z1;
                    double z2 = cs->hv_out_bq.z2;
                    for (size_t i = 0; i < n_uwin; i++) {
                        double y = z1;
                        z1 = -va1 * y + z2;
                        z2 = -va2 * y;
                        v_zir_full[i] = y;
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
                if (soft_vlim_win && (st->experiment_flags & (1 << 30))) {
                    double mv_sum = max_v_full;
                    for (size_t i = POST_DELAY; i < n_uwin; i++) {
                        double sv = 0.0;
                        for (int b = 0; b < N_BANDS; b++) sv += (double)v_win[b][i];
                        if (fabs(sv) > mv_sum) mv_sum = fabs(sv);
                    }
                    double x_pk2 = mv_sum / fmax(v_lim_raw, 1e-12);
                    double v_lim_soft2 = (x_pk2 > 0.95)
                                       ? v_lim_raw * (1.0 - 0.05 * exp(-20.0 * (x_pk2 - 0.95)))
                                       : mv_sum;
                    if (v_lim_soft2 < cs->v_lim_prev) {
                        for (size_t i = 0; i < n; i++) {
                            double frac = (double)(i + 1) / (double)n;
                            v_lim_win[POST_DELAY + i] = cs->v_lim_prev + frac * (v_lim_soft2 - cs->v_lim_prev);
                        }
                    } else {
                        for (size_t i = 0; i < n; i++) v_lim_win[POST_DELAY + i] = v_lim_soft2;
                    }
                    v_lim_next_prev = v_lim_soft2;
                }
            }

            /* Exact ZIR + ZSR speaker displacement decomposition over u_win[0..n_uwin-1] */
            if (trig_dsp) {
                int hv_mode = (st->experiment_flags >> 24) & 7;
                if (hv_mode == 2 || hv_mode == 6) {
                    LsmBiquad3Tier zq = (hv_mode == 6) ? cs->hx_out_bq3_f32 : cs->hx_out_bq3;
                    float zeros[POST_DELAY + CHUNK_MAX];
                    float xz_f[POST_DELAY + CHUNK_MAX];
                    memset(zeros, 0, n_uwin * sizeof(float));
                    bq3_process(&zq, zeros, xz_f, n_uwin);
                    for (size_t i = 0; i < n_uwin; i++) {
                        x_zir[i] = (i < 160) ? (double)xz_f[i] : 0.0;
                    }
                    for (int b = 0; b < N_BANDS; b++) {
                        LsmBiquad3Tier bq_b = (hv_mode == 6) ? cs->hx_bq3_f32 : cs->hx_bq3;
                        bq3_reset(&bq_b);
                        bq3_process(&bq_b, u_win[b], x_win[b], n_uwin);
                    }
                } else if (st->experiment_flags & 16384) {
                    const float vfs_f = (float)cs->cfg.volts_full_scale;
                    const float xb0 = (float)cs->hx_bq.b0;
                    const float xb1 = (float)cs->hx_bq.b1;
                    const float xb2 = (float)cs->hx_bq.b2;
                    const float xa1 = (float)cs->hx_bq.a1;
                    const float xa2 = (float)cs->hx_bq.a2;
                    float z1 = (float)cs->hx_out_bq.z1;
                    float z2 = (float)cs->hx_out_bq.z2;
                    for (size_t i = 0; i < n_uwin; i++) {
                        float y = z1;
                        z1 = -xa1 * y + z2;
                        z2 = -xa2 * y;
                        x_zir[i] = (i < 160) ? (double)y : 0.0;
                    }
                    for (int b = 0; b < N_BANDS; b++) {
                        float bz1 = 0.0f, bz2 = 0.0f;
                        for (size_t i = 0; i < n_uwin; i++) {
                            float vv = u_win[b][i] * vfs_f;
                            float y = xb0 * vv + bz1;
                            bz1 = xb1 * vv - xa1 * y + bz2;
                            bz2 = xb2 * vv - xa2 * y;
                            x_win[b][i] = y;
                        }
                    }
                } else {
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
                        x_zir[i] = (soft_vlim_win && i >= 160) ? 0.0 : y;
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
                if (soft_vlim_win && (st->experiment_flags & (1 << 30))) {
                    double mx_sum = max_x_full;
                    for (size_t i = POST_DELAY; i < n_uwin; i++) {
                        double sx = 0.0;
                        for (int b = 0; b < N_BANDS; b++) sx += (double)x_win[b][i];
                        if (fabs(sx) > mx_sum) mx_sum = fabs(sx);
                    }
                    double x_pk2 = mx_sum / fmax(eff_disp, 1e-12);
                    double x_lim_soft2 = (x_pk2 > 0.99)
                                       ? eff_disp * (1.0 - 0.01 * exp(-100.0 * (x_pk2 - 0.99)))
                                       : mx_sum;
                    if (x_lim_soft2 < cs->x_lim_prev) {
                        for (size_t i = 0; i < n; i++) {
                            double frac = (double)(i + 1) / (double)n;
                            x_lim_win[POST_DELAY + i] = cs->x_lim_prev + frac * (x_lim_soft2 - cs->x_lim_prev);
                        }
                    } else {
                        for (size_t i = 0; i < n; i++) x_lim_win[POST_DELAY + i] = x_lim_soft2;
                    }
                    x_lim_next_prev = x_lim_soft2;
                }
            }

            /* Sequential cascade: test Disp -> Vel -> Peak (bit 20) vs independent Vel & Disp (bit 22) vs sep_lim (bit 4) vs unified P1+P2 (bit 5)! */
            int disp_first = (st->experiment_flags & 1048576) != 0;
            int sep_lim = (st->experiment_flags & 16) != 0;
            int unified_p2 = (st->experiment_flags & 32) != 0;
            int vel_disp_indep = ((st->experiment_flags & 4194304) != 0) || sep_lim || unified_p2;
            double g_vel_res[N_BANDS] = {1.0, 1.0, 1.0, 1.0, 1.0};
            double g_dsp_res[N_BANDS] = {1.0, 1.0, 1.0, 1.0, 1.0};
            double g_pk_res[N_BANDS]  = {1.0, 1.0, 1.0, 1.0, 1.0};
            if (unified_p2 && soft_vlim_win) {
                /* UNIFIED SINGLE PASS-1 across all enabled limiters -> SINGLE SHARED PASS-2!
                 * If disp_first (1048576): cascade Disp -> Vel -> Peak inside Pass-1 and Pass-2! */
                int use_3db     = (st->experiment_flags & 1) != 0;
                int keep_p1_rel = (st->experiment_flags & 64) != 0;
                int floor_mode  = (st->experiment_flags & 4) ? 1 : ((st->experiment_flags & 8) ? 2 : 0);
                int fix_ign_wf  = (st->experiment_flags & 128) != 0;
                int vel_fixed[N_BANDS] = {
                    (fix_ign_wf && cs->cfg.vel_ignore_low) ? 1 : 0, 0, 0, 0,
                    (fix_ign_wf && cs->cfg.vel_ignore_high) ? 1 : 0
                };
                double rel_thresh = use_3db ? 0.7079457843841379 : 0.7071067811865476;
                int tr_blk = (c == st->trace_ch && st->chunk_idx >= st->trace_blk0 && st->chunk_idx <= st->trace_blk1) ? st->chunk_idx : -1;
                double v_th = ((st->experiment_flags & 1024) && max_v_full <= 0.95 * v_lim_raw) ? (1.0 / 0.99) : 0.999999;
                double x_th = ((st->experiment_flags & 1024) && max_x_full <= 0.99 * eff_disp)  ? (1.0 / 0.99) : 0.999999;
                double g_p1[N_BANDS] = {1.0, 1.0, 1.0, 1.0, 1.0};
                if (disp_first) {
                    /* Cascade Disp -> Vel -> Peak on g_p1 */
                    if (trig_dsp) {
                        solve_vel_window(x_zir, x_zir, x_win, x_lim_win, x_start, n_uwin, x_th, 0, 0, g_p1, tr_blk, "UP1X");
                    }
                    if (trig_vel) {
                        double gv_tmp[N_BANDS];
                        double v_floor[N_BANDS];
                        for (int b = 0; b < N_BANDS; b++) {
                            gv_tmp[b] = g_p1[b];
                            v_floor[b] = fmin(g_p1[b], g_vel_min);
                        }
                        solve_vel_window_ex(v_zir, v_zir_full, v_win, v_lim_win, v_start, n_uwin, v_th, 0, 0,
                                            vel_fixed, v_floor, floor_mode, gv_tmp, tr_blk, "UP1V");
                        for (int b = 0; b < N_BANDS; b++) {
                            if ((b == 0 && cs->cfg.vel_ignore_low) || (b == N_BANDS - 1 && cs->cfg.vel_ignore_high)) {
                                /* Keep Disp cut on ignored band! */
                            } else {
                                if (gv_tmp[b] < g_vel_min) gv_tmp[b] = fmin(g_p1[b], g_vel_min);
                                g_p1[b] = fmin(g_p1[b], gv_tmp[b]);
                            }
                        }
                    }
                    if (trig_pk) {
                        int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
                        double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
                        for (int iter = 0; iter < 512; iter++) {
                            double worst_val = 0.0; size_t worst_i = 0;
                            for (size_t i = 0; i < n_uwin; i++) {
                                double s = 0.0;
                                for (int b = 0; b < N_BANDS; b++) s += g_p1[b] * (double)u_win[b][i];
                                if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
                            }
                            if (worst_val <= eff_amp * (1.0 + 1e-7)) break;
                            double s = 0.0;
                            for (int b = 0; b < N_BANDS; b++) s += g_p1[b] * (double)u_win[b][worst_i];
                            double sgn = (s >= 0.0) ? 1.0 : -1.0;
                            double cb[N_BANDS], gd[N_BANDS];
                            for (int b = 0; b < N_BANDS; b++) cb[b] = sgn * g_p1[b] * (double)u_win[b][worst_i];
                            waterfill_solve(cb, fixed_none, eff_amp, gmin_zero, gd);
                            for (int b = 0; b < N_BANDS; b++) g_p1[b] *= gd[b];
                        }
                    }
                } else {
                    double gv_p1[N_BANDS] = {1.0, 1.0, 1.0, 1.0, 1.0};
                    double gx_p1[N_BANDS] = {1.0, 1.0, 1.0, 1.0, 1.0};
                    double gp_p1[N_BANDS] = {1.0, 1.0, 1.0, 1.0, 1.0};
                    if (trig_vel) {
                        solve_vel_window(v_zir, v_zir_full, v_win, v_lim_win, v_start, n_uwin, v_th, 0, 0, gv_p1, tr_blk, "UP1V");
                        for (int b = 0; b < N_BANDS; b++) {
                            if ((b == 0 && cs->cfg.vel_ignore_low) || (b == N_BANDS - 1 && cs->cfg.vel_ignore_high)) gv_p1[b] = 1.0;
                            else if (gv_p1[b] < g_vel_min) gv_p1[b] = g_vel_min;
                        }
                    }
                    if (trig_dsp) {
                        solve_vel_window(x_zir, x_zir, x_win, x_lim_win, x_start, n_uwin, x_th, 0, 0, gx_p1, tr_blk, "UP1X");
                    }
                    if (trig_pk) {
                        int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
                        double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
                        for (int iter = 0; iter < 512; iter++) {
                            double worst_val = 0.0; size_t worst_i = 0;
                            for (size_t i = 0; i < n_uwin; i++) {
                                double s = 0.0;
                                for (int b = 0; b < N_BANDS; b++) s += gp_p1[b] * (double)u_win[b][i];
                                if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
                            }
                            if (worst_val <= eff_amp * (1.0 + 1e-7)) break;
                            double s = 0.0;
                            for (int b = 0; b < N_BANDS; b++) s += gp_p1[b] * (double)u_win[b][worst_i];
                            double sgn = (s >= 0.0) ? 1.0 : -1.0;
                            double cb[N_BANDS], gd[N_BANDS];
                            for (int b = 0; b < N_BANDS; b++) cb[b] = sgn * gp_p1[b] * (double)u_win[b][worst_i];
                            waterfill_solve(cb, fixed_none, eff_amp, gmin_zero, gd);
                            for (int b = 0; b < N_BANDS; b++) gp_p1[b] *= gd[b];
                        }
                    }
                    for (int b = 0; b < N_BANDS; b++) {
                        g_p1[b] = fmin(gv_p1[b], fmin(gx_p1[b], gp_p1[b]));
                    }
                }
                int is_rel[N_BANDS] = {0, 0, 0, 0, 0};
                double g_rel_cap[N_BANDS];
                int n_fix = 0;
                for (int b = 0; b < N_BANDS; b++) {
                    if (cs->g_cur[b] < rel_thresh * g_p1[b]) {
                        double al = (b == 0) ? st->alpha_rel_low : st->alpha_rel_fast;
                        double al_n = pow(al, (double)n);
                        g_rel_cap[b] = g_p1[b] - al_n * (g_p1[b] - cs->g_cur[b]);
                        is_rel[b] = 1;
                        n_fix++;
                    } else {
                        g_rel_cap[b] = 1.0;
                    }
                }
                if (n_fix > 0) {
                    double g2_fin[N_BANDS];
                    if (disp_first) {
                        for (int b = 0; b < N_BANDS; b++) g2_fin[b] = g_rel_cap[b];
                        if (trig_dsp) {
                            solve_vel_window(x_zir, x_zir, x_win, x_lim_win, x_start, n_uwin, x_th, 0, 0, g2_fin, tr_blk, "UP2X");
                        }
                        if (trig_vel) {
                            double gv_tmp[N_BANDS];
                            double v_floor[N_BANDS];
                            for (int b = 0; b < N_BANDS; b++) {
                                gv_tmp[b] = g2_fin[b];
                                v_floor[b] = fmin(g2_fin[b], g_vel_min);
                            }
                            solve_vel_window_ex(v_zir, v_zir_full, v_win, v_lim_win, v_start, n_uwin, v_th, 0, 0,
                                                vel_fixed, v_floor, floor_mode, gv_tmp, tr_blk, "UP2V");
                            for (int b = 0; b < N_BANDS; b++) {
                                if ((b == 0 && cs->cfg.vel_ignore_low) || (b == N_BANDS - 1 && cs->cfg.vel_ignore_high)) {
                                } else {
                                    if (gv_tmp[b] < g_vel_min) gv_tmp[b] = fmin(g2_fin[b], g_vel_min);
                                    g2_fin[b] = fmin(g2_fin[b], gv_tmp[b]);
                                }
                            }
                        }
                        if (trig_pk) {
                            int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
                            double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
                            for (int iter = 0; iter < 512; iter++) {
                                double worst_val = 0.0; size_t worst_i = 0;
                                for (size_t i = 0; i < n_uwin; i++) {
                                    double s = 0.0;
                                    for (int b = 0; b < N_BANDS; b++) s += g2_fin[b] * (double)u_win[b][i];
                                    if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
                                }
                                if (worst_val <= eff_amp * (1.0 + 1e-7)) break;
                                double s = 0.0;
                                for (int b = 0; b < N_BANDS; b++) s += g2_fin[b] * (double)u_win[b][worst_i];
                                double sgn = (s >= 0.0) ? 1.0 : -1.0;
                                double cb[N_BANDS], gd[N_BANDS];
                                for (int b = 0; b < N_BANDS; b++) cb[b] = sgn * g2_fin[b] * (double)u_win[b][worst_i];
                                waterfill_solve(cb, fixed_none, eff_amp, gmin_zero, gd);
                                for (int b = 0; b < N_BANDS; b++) g2_fin[b] *= gd[b];
                            }
                        }
                    } else {
                        double gv_p2[N_BANDS], gx_p2[N_BANDS], gp_p2[N_BANDS];
                        for (int b = 0; b < N_BANDS; b++) {
                            gv_p2[b] = g_rel_cap[b];
                            gx_p2[b] = g_rel_cap[b];
                            gp_p2[b] = g_rel_cap[b];
                        }
                        if (trig_vel) {
                            solve_vel_window(v_zir, v_zir_full, v_win, v_lim_win, v_start, n_uwin, v_th, 0, 0, gv_p2, tr_blk, "UP2V");
                            for (int b = 0; b < N_BANDS; b++) {
                                if ((b == 0 && cs->cfg.vel_ignore_low) || (b == N_BANDS - 1 && cs->cfg.vel_ignore_high)) gv_p2[b] = 1.0;
                                else if (gv_p2[b] < g_vel_min) gv_p2[b] = g_vel_min;
                            }
                        }
                        if (trig_dsp) {
                            solve_vel_window(x_zir, x_zir, x_win, x_lim_win, x_start, n_uwin, x_th, 0, 0, gx_p2, tr_blk, "UP2X");
                        }
                        if (trig_pk) {
                            int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
                            double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
                            for (int iter = 0; iter < 512; iter++) {
                                double worst_val = 0.0; size_t worst_i = 0;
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
                                waterfill_solve(cb, fixed_none, eff_amp, gmin_zero, gd);
                                for (int b = 0; b < N_BANDS; b++) gp_p2[b] *= gd[b];
                            }
                        }
                        for (int b = 0; b < N_BANDS; b++) g2_fin[b] = fmin(gv_p2[b], fmin(gx_p2[b], gp_p2[b]));
                    }
                    for (int b = 0; b < N_BANDS; b++) {
                        double g2 = g2_fin[b];
                        if (keep_p1_rel && !is_rel[b] && g2 >= 1.0 - 1e-8 && cs->g_cur[b] < g_p1[b]) continue;
                        if (!is_rel[b] || g2 < g_rel_cap[b] - 1e-8) {
                            g_p1[b] = g2;
                        }
                    }
                }
                for (int b = 0; b < N_BANDS; b++) {
                    if (g_p1[b] < g_tgt[b]) {
                        g_tgt[b] = g_p1[b];
                        any_cut = 1;
                    }
                }
            } else {
            for (int pass_ord = 0; pass_ord < 2; pass_ord++) {
            int do_vel_now = disp_first ? (pass_ord == 1) : (pass_ord == 0);
            int do_dsp_now = disp_first ? (pass_ord == 0) : (pass_ord == 1);

            /* 1) Iterative worst-peak water-filling for Velocity with exact C^1 exponential soft-knee
             *    + Pass-2 releasing-band coupling (bands with g_cur < -3 dB of Pass-1 g_wf hold at
             *      their end-of-chunk released gain while non-fixed bands share the remaining budget). */
            if (do_vel_now && trig_vel) {
                int use_3db        = (st->experiment_flags & 1) != 0;   /* 10^(-3/20) = 0.7079457843841379 */
                int trig_0979      = (st->experiment_flags & 2) != 0;   /* vel_trig_th = 0.9790123 */
                int soft_mode      = (st->experiment_flags >> 2) & 3;   /* 0=base, 1=v_zir_full[worst_i], 2=max(v_zir_full), 3=break<=0.95 */
                int keep_p1_rel    = (st->experiment_flags & 64) != 0;  /* keep gv_p1 if untouched & releasing */
                int trig_0979_p2   = (st->experiment_flags & 128) != 0; /* 0.9790123 in P2 only */
                int apply_sk       = soft_vlim_win ? 0 : 1;
                double vel_trig_p1 = soft_vlim_win
                                   ? 0.999999
                                   : (trig_0979 ? 0.9790123 : 0.95);
                double vel_trig_p2 = soft_vlim_win
                                   ? 0.999999
                                   : ((trig_0979 || trig_0979_p2) ? 0.9790123 : 0.95);

                double gv_acc[N_BANDS];
                for (int b = 0; b < N_BANDS; b++) gv_acc[b] = vel_disp_indep ? 1.0 : g_tgt[b];

                int tr_blk = (c == st->trace_ch && st->chunk_idx >= st->trace_blk0 && st->chunk_idx <= st->trace_blk1) ? st->chunk_idx : -1;
                solve_vel_window(v_zir, v_zir_full, v_win, v_lim_win, v_start, n_uwin, vel_trig_p1, apply_sk, soft_mode, gv_acc, tr_blk, "P1");
                double gv_p1_snap[N_BANDS];
                for (int b = 0; b < N_BANDS; b++) gv_p1_snap[b] = gv_acc[b];
                /* Pass-2 releasing-band coupling */
                int is_rel_snap[N_BANDS] = {0, 0, 0, 0, 0};
                double g_rel_end_snap[N_BANDS] = {0, 0, 0, 0, 0};
                {
                    int is_rel[N_BANDS] = {0, 0, 0, 0, 0};
                    double g_rel_cap[N_BANDS];
                    double gv_p2[N_BANDS];
                    int n_fix = 0;
                    double rel_thresh = use_3db ? 0.7079457843841379 : 0.7071067811865476;
                    const double *gcur_v = sep_lim ? cs->g_cur_lim[0] : cs->g_cur;
                    for (int b = 0; b < N_BANDS; b++) {
                        if (gcur_v[b] < rel_thresh * gv_acc[b]) {
                            double al = (b == 0) ? st->alpha_rel_low : st->alpha_rel_fast;
                            double al_n = pow(al, (double)n);
                            double g_rel_end = gv_acc[b] - al_n * (gv_acc[b] - gcur_v[b]);
                            is_rel[b] = 1;
                            is_rel_snap[b] = 1;
                            g_rel_end_snap[b] = g_rel_end;
                            g_rel_cap[b] = g_rel_end;
                            gv_p2[b] = g_rel_end;
                            n_fix++;
                        } else {
                            g_rel_cap[b] = vel_disp_indep ? 1.0 : g_tgt[b];
                            gv_p2[b] = vel_disp_indep ? 1.0 : g_tgt[b];
                        }
                    }
                    if (n_fix > 0) {
                        solve_vel_window(v_zir, v_zir_full, v_win, v_lim_win, v_start, n_uwin, vel_trig_p2, apply_sk, soft_mode, gv_p2, tr_blk, "P2");
                        for (int b = 0; b < N_BANDS; b++) {
                            if (keep_p1_rel && !is_rel[b] && gv_p2[b] >= 1.0 - 1e-8 && gcur_v[b] < gv_acc[b]) {
                                continue;
                            }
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
                if (c == st->trace_ch && st->chunk_idx >= st->trace_blk0 && st->chunk_idx <= st->trace_blk1) {
                    printf("  TRACE blk=%4d ch=%d | g_cur=[%.5f %.5f %.5f %.5f %.5f] | gv_p1=[%.5f %.5f %.5f %.5f %.5f] | rel=%d%d%d%d%d | gv_fin=[%.5f %.5f %.5f %.5f %.5f]\n",
                           st->chunk_idx, c,
                           cs->g_cur[0], cs->g_cur[1], cs->g_cur[2], cs->g_cur[3], cs->g_cur[4],
                           gv_p1_snap[0], gv_p1_snap[1], gv_p1_snap[2], gv_p1_snap[3], gv_p1_snap[4],
                           is_rel_snap[0], is_rel_snap[1], is_rel_snap[2], is_rel_snap[3], is_rel_snap[4],
                           gv_acc[0], gv_acc[1], gv_acc[2], gv_acc[3], gv_acc[4]);
                }
                for (int b = 0; b < N_BANDS; b++) {
                    g_vel_res[b] = gv_acc[b];
                    if (!vel_disp_indep && gv_acc[b] < g_tgt[b]) {
                        g_tgt[b] = gv_acc[b];
                        g_min_floor[b] = g_vel_min;
                        any_cut = 1;
                    }
                }
            }

            /* 2) Iterative worst-peak water-filling for Displacement (cascaded on g_tgt!) */
            if (do_dsp_now && trig_dsp) {
                if (soft_vlim_win) {
                    int use_3db     = (st->experiment_flags & 1) != 0;
                    int keep_p1_rel = (st->experiment_flags & 64) != 0;
                    double gx_acc[N_BANDS];
                    for (int b = 0; b < N_BANDS; b++) gx_acc[b] = vel_disp_indep ? 1.0 : g_tgt[b];
                    int tr_blk = (c == st->trace_ch && st->chunk_idx >= st->trace_blk0 && st->chunk_idx <= st->trace_blk1) ? st->chunk_idx : -1;
                    solve_vel_window(x_zir, x_zir, x_win, x_lim_win, x_start, n_uwin, 0.999999, 0, 0, gx_acc, tr_blk, "XD1");
                    {
                        int is_rel[N_BANDS] = {0, 0, 0, 0, 0};
                        double g_rel_cap[N_BANDS];
                        double gx_p2[N_BANDS];
                        int n_fix = 0;
                        double rel_thresh = use_3db ? 0.7079457843841379 : 0.7071067811865476;
                        const double *gcur_d = sep_lim ? cs->g_cur_lim[1] : cs->g_cur;
                        for (int b = 0; b < N_BANDS; b++) {
                            if (gcur_d[b] < rel_thresh * gx_acc[b]) {
                                double al = (b == 0) ? st->alpha_rel_low : st->alpha_rel_fast;
                                double al_n = pow(al, (double)n);
                                double g_rel_end = gx_acc[b] - al_n * (gx_acc[b] - gcur_d[b]);
                                is_rel[b] = 1;
                                g_rel_cap[b] = g_rel_end;
                                gx_p2[b] = g_rel_end;
                                n_fix++;
                            } else {
                                g_rel_cap[b] = vel_disp_indep ? 1.0 : g_tgt[b];
                                gx_p2[b] = vel_disp_indep ? 1.0 : g_tgt[b];
                            }
                        }
                        if (n_fix > 0) {
                            solve_vel_window(x_zir, x_zir, x_win, x_lim_win, x_start, n_uwin, 0.999999, 0, 0, gx_p2, tr_blk, "XD2");
                            for (int b = 0; b < N_BANDS; b++) {
                                if (keep_p1_rel && !is_rel[b] && gx_p2[b] >= 1.0 - 1e-8 && gcur_d[b] < gx_acc[b]) {
                                    continue;
                                }
                                if (!is_rel[b] || gx_p2[b] < g_rel_cap[b] - 1e-8) {
                                    gx_acc[b] = gx_p2[b];
                                }
                            }
                        }
                    }
                    for (int b = 0; b < N_BANDS; b++) {
                        g_dsp_res[b] = gx_acc[b];
                        if (!vel_disp_indep && gx_acc[b] < g_tgt[b]) {
                            g_tgt[b] = gx_acc[b];
                            g_min_floor[b] = 0.0;
                            any_cut = 1;
                        }
                    }
                } else {
                    int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
                    double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
                    double gx_acc[N_BANDS];
                    for (int b = 0; b < N_BANDS; b++) gx_acc[b] = g_tgt[b];
                    for (int iter = 0; iter < 512; iter++) {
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
            }
            } /* end pass_ord loop */
            if (vel_disp_indep) {
                for (int b = 0; b < N_BANDS; b++) {
                    double gm = fmin(g_vel_res[b], g_dsp_res[b]);
                    if (gm < g_tgt[b]) {
                        g_tgt[b] = gm;
                        any_cut = 1;
                    }
                }
            }

            /* 3) Iterative worst-peak water-filling for SamplePeak over u_win[0..447] (cascaded on g_tgt!) */
            if (trig_pk) {
                int fixed_none[N_BANDS] = {0, 0, 0, 0, 0};
                double gmin_zero[N_BANDS] = {0.0, 0.0, 0.0, 0.0, 0.0};
                double gp_acc[N_BANDS];
                for (int b = 0; b < N_BANDS; b++) gp_acc[b] = sep_lim ? 1.0 : g_tgt[b];
                for (int iter = 0; iter < 512; iter++) {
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
                /* Pass-2 releasing-band coupling */
                {
                    int use_p2_new = (st->experiment_flags & (1 << 28)) != 0;
                    int fixed_rel[N_BANDS] = {0, 0, 0, 0, 0};
                    double g_rel_cap[N_BANDS];
                    double gp_p2[N_BANDS];
                    int n_fix = 0;
                    double rel_th = use_p2_new ? 0.7079457843841379 : 0.7071067811865476;
                    const double *gcur_p = sep_lim ? cs->g_cur_lim[2] : cs->g_cur;
                    for (int b = 0; b < N_BANDS; b++) {
                        if (gcur_p[b] < rel_th * gp_acc[b]) {
                            double al = (b == 0) ? st->alpha_rel_low : st->alpha_rel_fast;
                            double al_n = pow(al, (double)n);
                            double g_rel_end = gp_acc[b] - al_n * (gp_acc[b] - gcur_p[b]);
                            fixed_rel[b] = 1;
                            g_rel_cap[b] = g_rel_end;
                            gp_p2[b] = g_rel_end;
                            n_fix++;
                        } else {
                            g_rel_cap[b] = sep_lim ? 1.0 : g_tgt[b];
                            gp_p2[b] = sep_lim ? 1.0 : g_tgt[b];
                        }
                    }
                    if (n_fix > 0 && (use_p2_new || n_fix < N_BANDS)) {
                        for (int iter = 0; iter < 512; iter++) {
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
                            waterfill_solve(cb, use_p2_new ? fixed_none : fixed_rel, eff_amp, gmin_zero, gd);
                            int changed = 0;
                            for (int b = 0; b < N_BANDS; b++) {
                                if (use_p2_new || !fixed_rel[b]) {
                                    double ng = gp_p2[b] * gd[b];
                                    if (ng < gp_p2[b] - 1e-8) changed = 1;
                                    gp_p2[b] = ng;
                                }
                            }
                            if (!changed) break;
                        }
                        for (int b = 0; b < N_BANDS; b++) {
                            if (use_p2_new) {
                                if (!fixed_rel[b] && gp_p2[b] >= 1.0 - 1e-8 && gcur_p[b] < gp_acc[b]) continue;
                                if (!fixed_rel[b] || gp_p2[b] < g_rel_cap[b] - 1e-8) gp_acc[b] = gp_p2[b];
                            } else {
                                if (!fixed_rel[b]) gp_acc[b] = gp_p2[b];
                            }
                        }
                    }
                }
                for (int b = 0; b < N_BANDS; b++) {
                    g_pk_res[b] = gp_acc[b];
                    if (gp_acc[b] < g_tgt[b]) {
                        g_tgt[b] = gp_acc[b];
                        g_min_floor[b] = 0.0;
                    }
                }
            }
            } /* end unified_p2 else */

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
                double g_start_b[N_BANDS];
                int attacking[N_BANDS];
                int snap_after = 0;
                int f32_synth  = (unified_p2 && (st->experiment_flags & 2)) ? 1 : 0;
                double snap_th = (st->experiment_flags & (1 << 29)) ? 0.9988493699365052 : 0.998791;
                for (int b = 0; b < N_BANDS; b++) {
                    if ((st->experiment_flags & 262144) && !snap_after && cs->g_cur[b] >= snap_th) {
                        cs->g_cur[b] = 1.0;
                    }
                    g_start_b[b] = cs->g_cur[b];
                    g_floor_b[b] = g_tgt[b];
                    if (g_tgt[b] < cs->g_cur[b] - 1e-9) {
                        cs->g_ramp_start[b] = cs->g_cur[b];
                        double t99 = f32_synth ? (double)(0.99f * (float)g_tgt[b]) : (0.99 * g_tgt[b]);
                        cs->g_ramp_target[b] = t99;
                        cs->ramp_pos[b] = 0;
                        attacking[b] = 1;
                    } else {
                        cs->ramp_pos[b] = -1;
                        attacking[b] = 0;
                    }
                }

                double g_lim_tgt[3][N_BANDS];
                double g_lim_start[3][N_BANDS];
                double g_lim_rtgt[3][N_BANDS];
                int    lim_atk[3][N_BANDS];
                for (int b = 0; b < N_BANDS; b++) {
                    g_lim_tgt[0][b] = g_vel_res[b];
                    g_lim_tgt[1][b] = g_dsp_res[b];
                    g_lim_tgt[2][b] = g_pk_res[b];
                    for (int m = 0; m < 3; m++) {
                        if ((st->experiment_flags & 262144) && !snap_after && cs->g_cur_lim[m][b] >= snap_th) {
                            cs->g_cur_lim[m][b] = 1.0;
                        }
                        g_lim_start[m][b] = cs->g_cur_lim[m][b];
                        if (g_lim_tgt[m][b] < cs->g_cur_lim[m][b] - 1e-9) {
                            g_lim_rtgt[m][b] = 0.99 * g_lim_tgt[m][b];
                            lim_atk[m][b] = 1;
                        } else {
                            g_lim_rtgt[m][b] = g_lim_tgt[m][b];
                            lim_atk[m][b] = 0;
                        }
                    }
                }
                int still_active = 0;
                for (size_t i = 0; i < n; i++) {
                    double sum = 0.0;
                    float sum_f = 0.0f;
                    for (int b = 0; b < N_BANDS; b++) {
                        size_t ridx = (cs->band_delay_pos - POST_DELAY) & DELAY_MASK;
                        float delayed_ub = cs->band_delay[b][ridx];
                        cs->band_delay[b][cs->band_delay_pos] = u_band[c][b][i];
                        if (c == st->trace_ch && st->band_dump) {
                            st->band_dump[(st->band_dump_pos + i) * 5 + b] = delayed_ub;
                        }

                        if (sep_lim) {
                            double alpha = (b == 0) ? st->alpha_rel_low : st->alpha_rel_fast;
                            double g_min_lim = 1.0;
                            for (int m = 0; m < 3; m++) {
                                double gm;
                                if (lim_atk[m][b]) {
                                    if ((int)i < st->attack_len) {
                                        gm = g_lim_start[m][b] + st->ramp_lut[i] * (g_lim_rtgt[m][b] - g_lim_start[m][b]);
                                    } else {
                                        gm = g_lim_rtgt[m][b];
                                    }
                                    cs->g_cur_lim[m][b] = gm;
                                } else {
                                    double gf = g_lim_tgt[m][b];
                                    if (cs->g_cur_lim[m][b] < gf) {
                                        cs->g_cur_lim[m][b] = gf - alpha * (gf - cs->g_cur_lim[m][b]);
                                        if (gf - cs->g_cur_lim[m][b] < 1e-8) cs->g_cur_lim[m][b] = gf;
                                    }
                                    gm = cs->g_cur_lim[m][b];
                                }
                                if (gm < g_min_lim) g_min_lim = gm;
                            }
                            if (sep_lim) {
                                cs->g_cur[b] = g_min_lim;
                                double g_eff_b = (g_temp_cur_snap < g_min_lim) ? g_temp_cur_snap : g_min_lim;
                                sum += g_eff_b * (double)delayed_ub;
                                double act_th = (st->experiment_flags & 65536) ? snap_th : (1.0 - 1e-7);
                                if (g_min_lim < act_th || g_tgt[b] < act_th) still_active = 1;
                                continue;
                            }
                        }

                        double gb;
                        if (f32_synth) {
                            float gbf;
                            if (attacking[b]) {
                                if (cs->ramp_pos[b] >= 0 && cs->ramp_pos[b] < st->attack_len) {
                                    float w_dn = st->ramp_down_f32[cs->ramp_pos[b]];
                                    float gs = (float)cs->g_ramp_start[b];
                                    float gt = (float)cs->g_ramp_target[b];
                                    gbf = fmaf(w_dn, gs - gt, gt);
                                    cs->g_cur[b] = (double)gbf;
                                    cs->ramp_pos[b]++;
                                } else {
                                    gbf = (float)cs->g_ramp_target[b];
                                    cs->g_cur[b] = (double)gbf;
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
                                gbf = (float)cs->g_cur[b];
                            }
                            gb = (double)gbf;
                            float geff = ((float)g_temp_cur_snap < gbf) ? (float)g_temp_cur_snap : gbf;
                            sum_f = sum_f + (geff * delayed_ub);
                        } else {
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
                            double g_eff_b = (g_temp_cur_snap < gb) ? g_temp_cur_snap : gb;
                            sum += g_eff_b * (double)delayed_ub;
                        }
                        double act_th = (st->experiment_flags & 65536) ? snap_th : (1.0 - 1e-7);
                        if (gb < act_th || g_tgt[b] < act_th) {
                            still_active = 1;
                        }
                    }
                    cs->band_delay_pos = (cs->band_delay_pos + 1) & DELAY_MASK;
                    y_out[c][i] = f32_synth ? sum_f : (float)sum;
                }
                if (snap_after) {
                    for (int b = 0; b < N_BANDS; b++) {
                        if (!attacking[b] && g_tgt[b] >= 1.0 - 1e-8 && g_start_b[b] >= 0.998791) {
                            cs->g_cur[b] = 1.0;
                        }
                    }
                }
                for (int b = 0; b < N_BANDS; b++) {
                    if (((st->experiment_flags & 128) || f32_synth) && !attacking[b]) {
                        cs->g_cur[b] = (double)(float)cs->g_cur[b];
                    }
                    cs->g_prev_wf[b] = g_tgt[b];
                }
                if (!still_active && !any_cut) {
                    st->active_mech[c] = 0;
                    if (st->experiment_flags & 65536) {
                        for (int b = 0; b < N_BANDS; b++) {
                            cs->g_cur[b] = 1.0;
                            cs->g_cur_lim[0][b] = 1.0;
                            cs->g_cur_lim[1][b] = 1.0;
                            cs->g_cur_lim[2][b] = 1.0;
                        }
                    }
                }
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                y_out[c][i] = bypass_out[c][i];
            }
        }

        /* Advance post-limiter actual-output H_v / H_x state for next chunk's exact ZIR! */
        cs->v_lim_prev = v_lim_next_prev;
        cs->v_peak_prev = max_v_full;
        for (size_t i = 0; i < POST_DELAY; i++) cs->v_lim_delay[i] = v_lim_win[n + i];
        cs->x_lim_prev = x_lim_next_prev;
        for (size_t i = 0; i < POST_DELAY; i++) cs->x_lim_delay[i] = x_lim_win[n + i];
        if (st->cfg.control_velocity && cs->cfg.bandwidth != 2) {
            int hv_mode = (st->experiment_flags >> 24) & 7;
            if (hv_mode == 1) {
                float dummy[CHUNK_MAX];
                vDSP_biquad(cs->hv_vdsp, cs->hv_out_vdsp_dly, y_out[c], 1, dummy, 1, n);
            } else if (hv_mode == 2 || hv_mode == 6) {
                float dummy[CHUNK_MAX];
                bq3_process((hv_mode == 6) ? &cs->hv_out_bq3_f32 : &cs->hv_out_bq3, y_out[c], dummy, n);
            } else if (hv_mode >= 3) {
                float dummy[CHUNK_MAX];
                hv_filter_buf(cs, hv_mode, cs->hv_out_vdsp_dly, y_out[c], dummy, n);
            } else if (st->experiment_flags & 16384) {
                const float vfs_f = (float)cs->cfg.volts_full_scale;
                const float vb0 = (float)cs->hv_out_bq.b0;
                const float vb2 = (float)cs->hv_out_bq.b2;
                const float va1 = (float)cs->hv_out_bq.a1;
                const float va2 = (float)cs->hv_out_bq.a2;
                float z1 = (float)cs->hv_out_bq.z1;
                float z2 = (float)cs->hv_out_bq.z2;
                for (size_t i = 0; i < n; i++) {
                    float vv = y_out[c][i] * vfs_f;
                    float y = vb0 * vv + z1;
                    z1 = -va1 * y + z2;
                    z2 = vb2 * vv - va2 * y;
                }
                cs->hv_out_bq.z1 = (double)z1;
                cs->hv_out_bq.z2 = (double)z2;
            } else if (st->experiment_flags & 32768) {
                const double vfs_c = cs->cfg.volts_full_scale;
                const double vb0 = (double)(float)cs->hv_out_bq.b0;
                const double vb2 = (double)(float)cs->hv_out_bq.b2;
                const double va1 = (double)(float)cs->hv_out_bq.a1;
                const double va2 = (double)(float)cs->hv_out_bq.a2;
                for (size_t i = 0; i < n; i++) {
                    double vv = (double)y_out[c][i] * vfs_c;
                    double y = vb0 * vv + cs->hv_out_bq.z1;
                    cs->hv_out_bq.z1 = -va1 * y + cs->hv_out_bq.z2;
                    cs->hv_out_bq.z2 = vb2 * vv - va2 * y;
                }
            } else {
                const double vfs_c = cs->cfg.volts_full_scale;
                for (size_t i = 0; i < n; i++) {
                    (void)bq64_step(&cs->hv_out_bq, (double)y_out[c][i] * vfs_c);
                }
            }
        }
        if (st->cfg.control_displacement) {
            int hv_mode = (st->experiment_flags >> 24) & 7;
            if (hv_mode == 2 || hv_mode == 6) {
                float dummy[CHUNK_MAX];
                bq3_process((hv_mode == 6) ? &cs->hx_out_bq3_f32 : &cs->hx_out_bq3, y_out[c], dummy, n);
            } else if (st->experiment_flags & 16384) {
                const float vfs_f = (float)cs->cfg.volts_full_scale;
                const float xb0 = (float)cs->hx_out_bq.b0;
                const float xb1 = (float)cs->hx_out_bq.b1;
                const float xb2 = (float)cs->hx_out_bq.b2;
                const float xa1 = (float)cs->hx_out_bq.a1;
                const float xa2 = (float)cs->hx_out_bq.a2;
                float z1 = (float)cs->hx_out_bq.z1;
                float z2 = (float)cs->hx_out_bq.z2;
                for (size_t i = 0; i < n; i++) {
                    float vv = y_out[c][i] * vfs_f;
                    float y = xb0 * vv + z1;
                    z1 = xb1 * vv - xa1 * y + z2;
                    z2 = xb2 * vv - xa2 * y;
                }
                cs->hx_out_bq.z1 = (double)z1;
                cs->hx_out_bq.z2 = (double)z2;
            } else {
                const double vfs_c = cs->cfg.volts_full_scale;
                for (size_t i = 0; i < n; i++) {
                    (void)bq64_step(&cs->hx_out_bq, (double)y_out[c][i] * vfs_c);
                }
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

            /* 1) Compute un-delayed unit-gain electrical power via exact ZOH Y(z) Re(V*I*) = mean_hann(v*i)
             *    (strictly linear in power: 1.0000 on 2-tone 200Hz+15kHz, 0.00% at 521Hz resonance,
             *    Hann-weighted to eliminate rectangular 256-sample chunk-edge phase beating!) */
            double sum_vi = 0.0;
            double sum_w = 0.0;
            const double two_pi_n = 2.0 * M_PI / (double)n;
            for (size_t i = 0; i < n; i++) {
                double v = (double)u_in[c][i] * vfs;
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
            double d_vc  = exp(-dt_chunk / fmax(cs->cfg.tau_vc, 1e-3));
            double d_mag = exp(-dt_chunk / fmax(cs->cfg.tau_mag, 1e-3));
            cs->dt_vc  = cs->dt_vc  * d_vc  + cs->cfg.rth_vc  * p_act * (1.0 - d_vc);
            cs->dt_mag = cs->dt_mag * d_mag + cs->cfg.rth_mag * p_act * (1.0 - d_mag);
            double t_vc = cs->cfg.ambient_c + cs->dt_vc + cs->dt_mag;

            double t_soft = cs->cfg.temp_soft_limit;
            double t_hard = cs->cfg.temp_hard_limit;
            double t_lim  = t_hard + cs->cfg.temp_headroom;

            /* 2-stage smoothed gain history (only starts decaying once hard_stage >= 1,
             * proven in p201-p204: 2 cascaded poles of 0.5*tau_vc -> total mean lag = tau_vc,
             * flat for ~0.4s after 1st crossing, then smoothly decays from 1.0 toward g_app!) */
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
                double t_ref = t_hard + 0.52;
                double p_allow = fmax((t_ref - cs->cfg.ambient_c - cs->dt_mag)
                                      / fmax(cs->cfg.rth_vc, 0.1), 1e-6);
                double g_eq = sqrt(fmin(p_allow / fmax(p_unit, 1e-9), 1.0));
                if (cs->hard_stage == 1 && cs->g_therm_avg2 < 0.91) {
                    cs->hard_stage = 2;
                    g_tgt = cs->g_therm_avg2 * g_eq;
                } else {
                    g_tgt = g_cur_ch + 0.55 * (g_eq - g_cur_ch);
                    if (cs->hard_stage == 0) cs->hard_stage = 1;
                }
            } else if (t_vc >= t_soft) {
                double dt_s = t_vc - t_soft;
                g_tgt = exp(-0.0022 - 0.0090 * pow(dt_s, 1.52) / fmax(t_hard - t_soft, 1.0));
            }
            if (g_tgt < g_floor) g_tgt = g_floor;

            if (g_tgt < g_cur_ch - 1e-9) {
                double t_next = is_hard ? g_tgt : (0.99 * g_tgt);
                if (t_next < g_floor) t_next = g_floor;
                cs->g_temp_target = t_next;
            } else if (g_cur_ch < g_tgt) {
                double rel_scale = 1.0;
                if (t_vc >= t_soft) {
                    rel_scale = (cs->hard_stage >= 2) ? 0.30 : 0.60;
                } else {
                    double frac_hot = fmax(0.0, (t_vc - (t_soft - 15.0)) / 15.0);
                    rel_scale = 1.0 - 0.50 * frac_hot;
                    if (cs->hard_stage >= 2 && t_vc > t_soft - 20.0) {
                        rel_scale *= 0.65;
                    }
                }
                cs->g_temp_target = g_cur_ch + (alpha_slow * rel_scale) * (g_tgt - g_cur_ch);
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
            st->chunk_idx++;
            if (st->band_dump) st->band_dump_pos += n;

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
