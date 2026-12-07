/*
 * Clean-room C kernel for 10b_LSM (Protection = default, Pilot = off).
 *
 * Derived strictly via black-box AudioUnit probing (see probes/probe11_lsm_pdef.py):
 *   - Quiet regime (no active limiting): 100% 0-ULP byte-exact match to 10a_LSM (Poff),
 *     reusing the exact 3-tier vectorized TDF-II resonator compensation biquad, 352-sample
 *     delay line, and -0.0 -> +0.0 canonicalization.
 *   - Active protection (256-sample internal chunking):
 *       1) Pre-protection resonator compensation biquad (ch0/ch1 on AID37).
 *       2) Exact 0-ULP 640-pt vDSP_DFT_zrop overlap-save 5-band linear-phase analysis
 *          filterbank (320-pt unwindowed zrop IDFT raised-cosine kernels, df = 150 Hz,
 *          k_b = round(BandCenter_b / 150), 4 inverse DFTs + u4 = u_del - u0..u3,
 *          with direct 320-tap FIR fallback for partial chunks n < 256).
 *       3) 192-sample post-filterbank delay (160 AttackTime + 32 LookAhead -> 352 total).
 *       4) Float32-bilinear 3-tier vectorized TDF-II Thiele-Small velocity H_v(z) &
 *          displacement H_x(z) predictors (bank hi=12+tuning), exact ZIR+ZSR lookahead.
 *       5) Cross-channel psychoacoustic velocity masking (tweeter ch2/ch3 -> woofer ch0/ch1):
 *          exact float32 Accelerate vDSP_DFT_zrop(640) (reusing dft_fb_fwd) on 608-sample
 *          Hann-windowed tweeter audio + 640-pt truncated TweeterResponse scaled by
 *          VoltsFullScale, vDSP_zvmags + vDSP_sve with uniform bin scaling across all 321 bins,
 *          critical-band median power + smoothed L2/L1 tonality penalty (gain_off=10.03089987 dB),
 *          float32 +3/-12 dB deadband hysteresis & 3-state adaptive attack smoother, and
 *          piecewise-linear (MaskEnergy0..3 -> VelocityLimit0..2 -> linear continuation).
 *       6) Unified Pass-1 + Pass-2 (-3 dB releasing-band coupling + KEEP_P1_REL guard)
 *          iterative worst-peak water-filling solver in Disp -> Vel -> SamplePeak cascade,
 *          with per-sample soft-knee v_lim_win / x_lim_win (192-sample delay + falling ramp),
 *          3-chunk filterbank idle cooldown (fb_idle_cnt: warm 0.90 gate while <3, -96 sample
 *          pre-bypass backfill shift on exact 3rd quiet chunk wakeup fb_idle_cnt==2),
 *          IgnoreLowBand/IgnoreHighBand, and MaxVelocityAttenuation.
 *       7) Exact 0-ULP float32 160-sample raised-cosine attack ramp fmaf(ramp_down_f32, gs-gt, gt)
 *          to 0.99f*(float)g_tgt, 1-pole exponential release (LowBandReleaseTime / FastReleaseTime,
 *          tau = T / ln(100)), -0.01 dB release-to-unity & bypass deactivation snap, and
 *          left-to-right non-FMA float32 5-band synthesis.
 *       8) Optional zero-lookahead FastPeak limiter (UseFastPeakSampleControl=1, 0-ULP float32).
 *       9) Open-loop 2-node Foster RC thermal model driven by 160-sample delayed ZOH/LR2
 *          electrical admittance Re(V*I*) power, analytical quadratic soft-knee, fractional-crossing
 *          hard-panic controller, exact SlowReleaseTime cooldown, LinkSlowGainsAcrossChannels,
 *          and unified per-band min(g_mech[b], g_temp).
 */

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define N_CH          4
#define N_BANDS       5
#define FB_LEN        320
#define FB_HALF       160
#define FB_TAPS       320   /* exact 320-pt IDFT: lag_u = -159..+160 -> imp resp lag_out = -160..+159 */
#define POST_DELAY    192   /* 160 (AttackTime) + 32 (SpeakerResponseLookAhead) */
#define TOTAL_DELAY   352   /* 160 + 192 */
#define CHUNK_MAX     256
#define RING_LEN      1024  /* power-of-2 ring buffer >= FB_TAPS + CHUNK_MAX */
#define RING_MASK     (RING_LEN - 1)
#define DELAY_RING    512
#define DELAY_MASK    (DELAY_RING - 1)
#define TW_IR_LEN     1024  /* aid37-aufx-flow-appl.plist TweeterResponse IR length */
#define TW_RING_LEN   2048  /* power-of-2 ring >= TW_IR_LEN + MASK_DFT_LEN */
#define TW_RING_MASK  (TW_RING_LEN - 1)
#define MASK_DFT_LEN  640   /* exact 640-pt DFT (df = 75.0 Hz) */
#define MASK_WIN_LEN  608   /* exact 608-sample Hann window zero-padded to 640 */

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
    /* Exact 4th-order ZOH/bilinear admittance Y(z)=1/Ze(z) from bank hi=6+speaker_type + LR2 */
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

    /* 5-band 320-tap symmetric linear-phase FIR kernels (fallback for n < 256) */
    float h_band[N_BANDS][FB_TAPS];
    /* 640-pt real DFT (zrop) frequency-domain filterbank kernels (64B aligned for exact vDSP SIMD path) */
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

    /* Float32-bilinear 3-tier TDF-II velocity & displacement predictors (pre- and post-limiter) */
    LsmBiquad3Tier hv_bq3;
    LsmBiquad3Tier hv_out_bq3;
    LsmBiquad3Tier hx_bq3;
    LsmBiquad3Tier hx_out_bq3;

    /* Psychoacoustic masking: 640-pt real DFT (zrop, df=75Hz) + critical-band median + L2/L1 tonality */
    float  tw_H2[MASK_DFT_LEN / 2 + 1];
    int    mask_sb_lo[MASK_DFT_LEN / 2];
    int    mask_sb_hi[MASK_DFT_LEN / 2];
    int    mask_n_sb;
    float  tw_in_ring[TW_RING_LEN];
    size_t tw_pos;
    int    tw_active_cnt;
    float  mask_e_db;
    float  mask_e_hyst;          /* zero-latency +3/-12 dB deadband state */
    float  mask_e_fast;          /* symmetric 1-pole fast envelope (MaskAttackFast) */
    float  mask_e_slow;          /* slow reference envelope (MaskAttack / MaskRelease) */
    float  mask_e_smooth;        /* adaptive-attack output E_mask (dB) */
    float  mask_r_smooth;        /* 1-pole smoothed tonality ratio r (a_r = 0.1, init 1.0) */
    int    mask_k_lo;
    int    mask_k_hi;

    /* Previous chunk's soft velocity/displacement limits and 192-sample delayed limit profiles */
    double v_lim_prev;
    double v_lim_delay[POST_DELAY];
    double x_lim_prev;
    double x_lim_delay[POST_DELAY];

    /* Per-band smoothed gain state */
    double g_cur[N_BANDS];
    double g_ramp_start[N_BANDS];
    double g_ramp_target[N_BANDS];
    int    ramp_pos[N_BANDS];    /* 0..attack_len-1 when ramping down, -1 otherwise */
    int    fb_idle_cnt;          /* 3-chunk filterbank idle cooldown counter (0=warm, 4=cold) */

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
    double alpha_rel_fast;       /* 1 - ln(100) / (FastReleaseTime * fs) */
    double alpha_rel_low;        /* 1 - ln(100) / (LowBandReleaseTime * fs) */
    double alpha_fast_peak;      /* exp(-1 / (FastPeakSampleReleaseTime * fs)) */

    /* Global linked thermal gain smoother */
    double g_temp_cur;
    double g_temp_rms;
    double g_temp_ramp_start;
    double g_temp_ramp_target;
    int    temp_ramp_pos;

    /* Track whether any channel filterbank is active (for 0-ULP quiet bypass) */
    int    active_mech[N_CH];

    /* Shared 640-pt real vDSP DFT setups (used by both 5-band filterbank and MaskingDetector) */
    vDSP_DFT_Setup dft_fb_fwd;
    vDSP_DFT_Setup dft_fb_inv;
    float          hann640[MASK_DFT_LEN];
    double         mask_hann_norm;
} LsmPdefState;

/* =========================================================================
 * Build exact 320-pt unwindowed IDFT raised-cosine 5-band kernels
 * (both 320-tap time-domain fallback and 640-pt zrop frequency-domain kernels)
 * ========================================================================= */
static void build_band_kernels(const LsmPdefState *st, LsmChState *cs, double fs) {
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

    /* 320-tap direct FIR fallback for partial chunks n < 256 */
    for (int b = 0; b < N_BANDS; b++) {
        for (int lag = -159; lag <= 160; lag++) {
            double s = W[b][0] + W[b][FB_HALF] * ((lag & 1) ? -1.0 : 1.0);
            for (int k = 1; k < FB_HALF; k++) {
                s += 2.0 * W[b][k] * cos(2.0 * M_PI * (double)k * (double)lag / (double)FB_LEN);
            }
            cs->h_band[b][lag + 159] = (float)(s / (double)FB_LEN);
        }
    }

    /* Exact 0-ULP 640-pt zrop DFT of 320-tap vDSP_DFT_zrop(320, INVERSE) kernels
     * placed at h640[256..575] (center = 416 = 256 + 160, lag = -160..+159,
     * so valid linear convolution output lands directly at out[0..255]). */
    if (st->dft_fb_fwd) {
        vDSP_DFT_Setup inv320 = vDSP_DFT_zrop_CreateSetup(NULL, FB_LEN, vDSP_DFT_INVERSE);
        const float inv320_sc = 1.0f / (2.0f * (float)FB_LEN);
        const float inv640_sc = 1.0f / (4.0f * (float)MASK_DFT_LEN);
        for (int b = 0; b < N_BANDS - 1; b++) {
            float Wr[FB_HALF] __attribute__((aligned(64)));
            float Wi[FB_HALF] __attribute__((aligned(64)));
            float or320[FB_HALF] __attribute__((aligned(64)));
            float oi320[FB_HALF] __attribute__((aligned(64)));
            memset(Wr, 0, sizeof(Wr));
            memset(Wi, 0, sizeof(Wi));
            Wr[0] = (float)(W[b][0] * 2.0);
            Wi[0] = (float)(W[b][FB_HALF] * 2.0);
            for (int k = 1; k < FB_HALF; k++) Wr[k] = (float)(W[b][k] * 2.0);
            vDSP_DFT_Execute(inv320, Wr, Wi, or320, oi320);

            float h320[FB_LEN];
            for (int k = 0; k < FB_HALF; k++) {
                h320[2 * k]     = or320[k] * inv320_sc;
                h320[2 * k + 1] = oi320[k] * inv320_sc;
            }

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
}

/* =========================================================================
 * Build exact float32-bilinear 3-tier TDF-II Thiele-Small H_v(z) and H_x(z)
 * ========================================================================= */
static void build_ts_biquads(LsmChState *cs, double fs) {
    float rdc = (float)cs->cfg.rdc_ohms;
    float bl  = (float)cs->cfg.bl_tm;
    float mms = (float)(cs->cfg.mms_grams * 1e-3);
    float rms = (float)cs->cfg.rms_kg_s;
    float kms = (float)cs->cfg.kms_n_m;
    float vfs = (float)cs->cfg.volts_full_scale;

    float g0    = bl / (rdc * mms);
    float d1    = (rms + (bl * bl) / rdc) / mms;
    float w0_sq = kms / mms;

    float K  = 2.0f * (float)fs;
    float K2 = K * K;
    float a0 = K2 + d1 * K + w0_sq;
    float a1 = (2.0f * (w0_sq - K2)) / a0;
    float a2 = (K2 - d1 * K + w0_sq) / a0;

    float bv0 = ((g0 * K) / a0) * vfs;
    float bx0 = (g0 / a0) * vfs;

    bq3_init(&cs->hv_bq3, bv0, 0.0f, -bv0, a1, a2);
    cs->hv_out_bq3 = cs->hv_bq3;
    bq3_init(&cs->hx_bq3, bx0, 2.0f * bx0, bx0, a1, a2);
    cs->hx_out_bq3 = cs->hx_bq3;
}

/* =========================================================================
 * Exact water-filling solver:
 *   Given contributions c[0..4] aligned with sign of peak and target ceiling L,
 *   find unique water level C >= 0 so sum_b min(c_b, C) == L (over positive c_b).
 * ========================================================================= */
static void waterfill_solve(
    const double c_in[N_BANDS],
    double L,
    double g_out[N_BANDS]
) {
    double sum_all = 0.0;
    for (int b = 0; b < N_BANDS; b++) {
        sum_all += c_in[b];
        g_out[b] = 1.0;
    }
    if (sum_all <= L) return;

    double rem_L = L;
    double max_c = 0.0;
    int active[N_BANDS];
    for (int b = 0; b < N_BANDS; b++) {
        if (c_in[b] <= 0.0) {
            rem_L -= c_in[b];
            active[b] = 0;
        } else {
            active[b] = 1;
            if (c_in[b] > max_c) max_c = c_in[b];
        }
    }

    if (rem_L <= 0.0) {
        for (int b = 0; b < N_BANDS; b++) {
            if (active[b]) g_out[b] = 0.0;
        }
        return;
    }

    double lo = 0.0, hi = max_c;
    for (int iter = 0; iter < 54; iter++) {
        double mid = 0.5 * (lo + hi);
        double val = 0.0;
        for (int b = 0; b < N_BANDS; b++) {
            if (!active[b]) continue;
            val += (mid > c_in[b]) ? c_in[b] : mid;
        }
        if (val < rem_L) lo = mid;
        else hi = mid;
    }
    double C = 0.5 * (lo + hi);
    for (int b = 0; b < N_BANDS; b++) {
        if (!active[b]) continue;
        double gb = C / c_in[b];
        if (gb < 0.0) gb = 0.0;
        if (gb > 1.0) gb = 1.0;
        g_out[b] = gb;
    }
}

/* =========================================================================
 * Iterative worst-peak water-filling over a lookahead window [i0..i1)
 * with per-sample limit profile lim_win[i] and ZIR offset zir[i].
 * ========================================================================= */
static void solve_mech_window(
    const double *zir,
    float win[N_BANDS][POST_DELAY + CHUNK_MAX],
    const double *lim_win,
    size_t i0,
    size_t i1,
    double trig_th,
    double g[N_BANDS]
) {
    for (int iter = 0; iter < 512; iter++) {
        double worst_val = 0.0;
        size_t worst_i = i0;
        for (size_t i = i0; i < i1; i++) {
            double s = zir[i];
            for (int b = 0; b < N_BANDS; b++) s += g[b] * (double)win[b][i];
            if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
        }
        double lim_i = lim_win[worst_i];
        double worst_ratio = worst_val / lim_i;
        double stop_th = (iter == 0) ? trig_th : 0.999999;
        if (worst_ratio <= stop_th) break;

        double s = zir[worst_i];
        for (int b = 0; b < N_BANDS; b++) s += g[b] * (double)win[b][worst_i];
        double sgn = (s >= 0.0) ? 1.0 : -1.0;
        double cb[N_BANDS], gd[N_BANDS];
        for (int b = 0; b < N_BANDS; b++) {
            cb[b] = sgn * g[b] * (double)win[b][worst_i];
        }
        double L_bands = lim_i - sgn * zir[worst_i];
        if (L_bands < 0.0) L_bands = 0.0;
        waterfill_solve(cb, L_bands, gd);

        int changed = 0;
        for (int b = 0; b < N_BANDS; b++) {
            double ng = g[b] * gd[b];
            if (ng < g[b] - 1e-8) changed = 1;
            g[b] = ng;
        }
        if (!changed) break;
    }
}

static void solve_peak_window(
    float u_win[N_BANDS][POST_DELAY + CHUNK_MAX],
    size_t n_uwin,
    double eff_amp,
    double g[N_BANDS]
) {
    for (int iter = 0; iter < 512; iter++) {
        double worst_val = 0.0;
        size_t worst_i = 0;
        for (size_t i = 0; i < n_uwin; i++) {
            double s = 0.0;
            for (int b = 0; b < N_BANDS; b++) s += g[b] * (double)u_win[b][i];
            if (fabs(s) > worst_val) { worst_val = fabs(s); worst_i = i; }
        }
        if (worst_val <= eff_amp * (1.0 + 1e-7)) break;

        double s = 0.0;
        for (int b = 0; b < N_BANDS; b++) s += g[b] * (double)u_win[b][worst_i];
        double sgn = (s >= 0.0) ? 1.0 : -1.0;
        double cb[N_BANDS], gd[N_BANDS];
        for (int b = 0; b < N_BANDS; b++) {
            cb[b] = sgn * g[b] * (double)u_win[b][worst_i];
        }
        waterfill_solve(cb, eff_amp, gd);

        int changed = 0;
        for (int b = 0; b < N_BANDS; b++) {
            double ng = g[b] * gd[b];
            if (ng < g[b] - 1e-8) changed = 1;
            g[b] = ng;
        }
        if (!changed) break;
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
        st->ramp_lut[k]      = 0.5 * (1.0 - cos(M_PI * (double)(k + 1) / (double)st->attack_len));
        st->ramp_down_f32[k] = (float)(0.5 * (1.0 + cos(M_PI * (double)(k + 1) / (double)st->attack_len)));
    }

    double ln100 = log(100.0);
    st->alpha_rel_fast  = fmax(0.0, 1.0 - ln100 / (fmax(cfg->fast_release_ms, 0.1) * 1e-3 * fs));
    st->alpha_rel_low   = fmax(0.0, 1.0 - ln100 / (fmax(cfg->low_band_release_ms, 0.1) * 1e-3 * fs));
    st->alpha_fast_peak = exp(-1.0 / (fmax(cfg->fast_peak_release_ms, 0.01) * 1e-3 * fs));

    /* Shared 640-pt real vDSP DFT setups & exact 608-sample Hann window (zero-padded to 640) */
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
        build_band_kernels(st, cs, fs);
        build_ts_biquads(cs, fs);

        /* Precompute frequency-domain |H_tw(k*df)|^2 * vfs^2 on 640-pt real DFT grid
         * (640-pt zrop DFT of truncated TweeterResponse[0..639] scaled by VoltsFullScale, k = 0..320). */
        double df_m = fs / (double)MASK_DFT_LEN;
        if (cs->cfg.has_tweeter_resp && st->dft_fb_fwd) {
            float ir_re[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
            float ir_im[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
            float H_re[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
            float H_im[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
            for (int k = 0; k < MASK_DFT_LEN / 2; k++) {
                ir_re[k] = cs->cfg.tweeter_resp[2 * k];
                ir_im[k] = cs->cfg.tweeter_resp[2 * k + 1];
            }
            vDSP_DFT_Execute(st->dft_fb_fwd, ir_re, ir_im, H_re, H_im);
            /* vDSP_DFT_zrop output is 2*X -> scale by 0.25 to recover |X|^2 */
            float sc_h2 = 0.25f * (float)cs->cfg.volts_full_scale * (float)cs->cfg.volts_full_scale;
            cs->tw_H2[0] = H_re[0] * H_re[0] * sc_h2;
            cs->tw_H2[MASK_DFT_LEN / 2] = H_im[0] * H_im[0] * sc_h2;
            float mag2_h[MASK_DFT_LEN / 2];
            DSPSplitComplex H1 = { H_re + 1, H_im + 1 };
            vDSP_zvmags(&H1, 1, mag2_h, 1, MASK_DFT_LEN / 2 - 1);
            for (int k = 1; k < MASK_DFT_LEN / 2; k++) {
                cs->tw_H2[k] = mag2_h[k - 1] * sc_h2;
            }
        } else {
            float tg = (float)(cs->cfg.volts_full_scale > 0.0 ? cs->cfg.volts_full_scale : 11.89);
            float g_fb = 0.038f * tg;
            float h2_fb = g_fb * g_fb;
            for (int k = 0; k <= MASK_DFT_LEN / 2; k++) {
                cs->tw_H2[k] = h2_fb;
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

        /* Critical-band subband table over [klo..khi] + top-2 subband drop */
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
            cs->g_ramp_start[b] = 1.0;
            cs->g_ramp_target[b] = 1.0;
            cs->ramp_pos[b] = -1;
        }
        cs->g_fast_peak = 1.0;
        cs->g_temp_target = 1.0;
        cs->g_therm_avg1 = 1.0;
        cs->g_therm_avg2 = 1.0;
        cs->hard_stage = 0;
        cs->mask_e_db = 0.0f;
        cs->mask_e_hyst = 0.0f;
        cs->mask_e_fast = 0.0f;
        cs->mask_e_slow = 0.0f;
        cs->mask_e_smooth = 0.0f;
        cs->mask_r_smooth = 1.0f;
        cs->v_lim_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->v_lim_delay[i] = cs->cfg.velocity_limit[0];
        cs->x_lim_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->x_lim_delay[i] = cs->cfg.displacement_limit;
        cs->fb_idle_cnt = 4;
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
        bq3_reset(&cs->hv_bq3);
        bq3_reset(&cs->hv_out_bq3);
        bq3_reset(&cs->hx_bq3);
        bq3_reset(&cs->hx_out_bq3);
        memset(cs->u_ring, 0, sizeof(cs->u_ring));
        memset(cs->v_ring, 0, sizeof(cs->v_ring));
        memset(cs->x_ring, 0, sizeof(cs->x_ring));
        memset(cs->bypass_buf, 0, sizeof(cs->bypass_buf));
        memset(cs->band_delay, 0, sizeof(cs->band_delay));
        memset(cs->tw_in_ring, 0, sizeof(cs->tw_in_ring));
        cs->ring_pos = 0;
        cs->bypass_pos = 0;
        cs->band_delay_pos = 0;
        cs->tw_pos = 0;
        cs->tw_active_cnt = 0;
        for (int b = 0; b < N_BANDS; b++) {
            cs->g_cur[b] = 1.0;
            cs->g_ramp_start[b] = 1.0;
            cs->g_ramp_target[b] = 1.0;
            cs->ramp_pos[b] = -1;
        }
        cs->g_fast_peak = 1.0;
        cs->dt_vc = 0.0;
        cs->dt_mag = 0.0;
        memset(cs->therm_y_z, 0, sizeof(cs->therm_y_z));
        cs->g_temp_target = 1.0;
        cs->g_therm_avg1 = 1.0;
        cs->g_therm_avg2 = 1.0;
        cs->hard_stage = 0;
        cs->mask_e_db = 0.0f;
        cs->mask_e_hyst = 0.0f;
        cs->mask_e_fast = 0.0f;
        cs->mask_e_slow = 0.0f;
        cs->mask_e_smooth = 0.0f;
        cs->mask_r_smooth = 1.0f;
        cs->v_lim_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->v_lim_delay[i] = cs->cfg.velocity_limit[0];
        cs->x_lim_prev = 0.0;
        for (size_t i = 0; i < POST_DELAY; i++) cs->x_lim_delay[i] = cs->cfg.displacement_limit;
        cs->fb_idle_cnt = 4;
        st->active_mech[c] = 0;
    }
}

void lsm_pdef_destroy(LsmPdefState *st) {
    if (!st) return;
    if (st->dft_fb_fwd) vDSP_DFT_DestroySetup(st->dft_fb_fwd);
    if (st->dft_fb_inv) vDSP_DFT_DestroySetup(st->dft_fb_inv);
    free(st);
}

/* =========================================================================
 * Helper: evaluate piecewise-linear masked VelocityLimit(E_mask)
 * ========================================================================= */
static double eval_masked_vlim(const LsmChConfig *cfg, double e_db) {
    const double *me = cfg->mask_energy;
    const double *vl = cfg->velocity_limit;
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
        double t = (e_db - me[2]) / fmax(me[3] - me[2], 1e-6);
        return vl[2] + t * (2.0 - vl[2]);
    }
}

/* =========================================================================
 * Helper: 5-band analysis filterbank (exact 0-ULP 640-pt zrop overlap-save
 * + 320-tap direct FIR fallback for partial chunks n < 256)
 * ========================================================================= */
static inline float fir_ring_dot(const float *ring, size_t newest_idx, const float *h) {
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

    /* Exact 0-ULP 4-band inverse DFT (out[0..255]) + Band 4 subtraction u4 = u_del - u0..u3 */
    for (int b = 0; b < N_BANDS - 1; b++) {
        DSPSplitComplex H = { (float *)cs->H_band_re[b], (float *)cs->H_band_im[b] };
        Y_re[0] = X_re[0] * H.realp[0];
        Y_im[0] = X_im[0] * H.imagp[0];
        DSPSplitComplex X1 = { X_re + 1, X_im + 1 };
        DSPSplitComplex H1 = { H.realp + 1, H.imagp + 1 };
        DSPSplitComplex Y1 = { Y_re + 1, Y_im + 1 };
        vDSP_zvmul(&X1, 1, &H1, 1, &Y1, 1, MASK_DFT_LEN / 2 - 1, 1);
        vDSP_DFT_Execute(st->dft_fb_inv, Y_re, Y_im, o_re, o_im);
        for (int k = 0; k < CHUNK_MAX / 2; k++) {
            out_b[b][2 * k]     = o_re[k];
            out_b[b][2 * k + 1] = o_im[k];
        }
    }
    for (size_t i = 0; i < CHUNK_MAX; i++) {
        float ud = cs->u_ring[(start_ring + i - FB_HALF) & RING_MASK];
        out_b[4][i] = (((ud - out_b[0][i]) - out_b[1][i]) - out_b[2][i]) - out_b[3][i];
    }
}

/* Backfill variant for exact 3rd quiet chunk wakeup (fb_idle_cnt == 2):
 * samples prior to bypass_buf (p < 288 = 640 - 352) read -96 (256 - 352) samples earlier. */
static void fb_dft640_block_sh96(
    const LsmPdefState *st,
    const LsmChState *cs,
    size_t prev_start_ring,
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

    const size_t base = (prev_start_ring - 384) & RING_MASK;
    const size_t cut_point = (size_t)(MASK_DFT_LEN - TOTAL_DELAY); /* 640 - 352 = 288 */
    for (int k = 0; k < MASK_DFT_LEN / 2; k++) {
        size_t p0 = (size_t)(2 * k);
        size_t p1 = (size_t)(2 * k + 1);
        size_t idx0 = (p0 < cut_point) ? ((base + p0 - 96) & RING_MASK) : ((base + p0) & RING_MASK);
        size_t idx1 = (p1 < cut_point) ? ((base + p1 - 96) & RING_MASK) : ((base + p1) & RING_MASK);
        in_re[k] = cs->u_ring[idx0];
        in_im[k] = cs->u_ring[idx1];
    }
    vDSP_DFT_Execute(st->dft_fb_fwd, in_re, in_im, X_re, X_im);

    for (int b = 0; b < N_BANDS - 1; b++) {
        DSPSplitComplex H = { (float *)cs->H_band_re[b], (float *)cs->H_band_im[b] };
        Y_re[0] = X_re[0] * H.realp[0];
        Y_im[0] = X_im[0] * H.imagp[0];
        DSPSplitComplex X1 = { X_re + 1, X_im + 1 };
        DSPSplitComplex H1 = { H.realp + 1, H.imagp + 1 };
        DSPSplitComplex Y1 = { Y_re + 1, Y_im + 1 };
        vDSP_zvmul(&X1, 1, &H1, 1, &Y1, 1, MASK_DFT_LEN / 2 - 1, 1);
        vDSP_DFT_Execute(st->dft_fb_inv, Y_re, Y_im, o_re, o_im);
        for (int k = 0; k < CHUNK_MAX / 2; k++) {
            out_b[b][2 * k]     = o_re[k];
            out_b[b][2 * k + 1] = o_im[k];
        }
    }
    for (size_t i = 0; i < CHUNK_MAX; i++) {
        float ud = cs->u_ring[(prev_start_ring + i - FB_HALF) & RING_MASK];
        out_b[4][i] = (((ud - out_b[0][i]) - out_b[1][i]) - out_b[2][i]) - out_b[3][i];
    }
}

/* =========================================================================
 * Helper: Unified Disp -> Vel -> SamplePeak cascade solver pass
 * ========================================================================= */
static void run_mech_cascade(
    const LsmChState *cs,
    int trig_dsp,
    int trig_vel,
    int trig_pk,
    const double *x_zir,
    float x_win[N_BANDS][POST_DELAY + CHUNK_MAX],
    const double *x_lim_win,
    double x_th,
    const double *v_zir,
    float v_win[N_BANDS][POST_DELAY + CHUNK_MAX],
    const double *v_lim_win,
    size_t v_start,
    double v_th,
    double g_vel_min,
    float u_win[N_BANDS][POST_DELAY + CHUNK_MAX],
    size_t n_uwin,
    double eff_amp,
    double g[N_BANDS]
) {
    if (trig_dsp) {
        solve_mech_window(x_zir, x_win, x_lim_win, 0, n_uwin, x_th, g);
    }
    if (trig_vel) {
        double gv_tmp[N_BANDS];
        for (int b = 0; b < N_BANDS; b++) gv_tmp[b] = g[b];
        solve_mech_window(v_zir, v_win, v_lim_win, v_start, n_uwin, v_th, gv_tmp);
        for (int b = 0; b < N_BANDS; b++) {
            if ((b == 0 && cs->cfg.vel_ignore_low) || (b == N_BANDS - 1 && cs->cfg.vel_ignore_high)) {
                /* Keep Displacement cut on velocity-ignored band */
            } else {
                if (gv_tmp[b] < g_vel_min) gv_tmp[b] = fmin(g[b], g_vel_min);
                g[b] = fmin(g[b], gv_tmp[b]);
            }
        }
    }
    if (trig_pk) {
        solve_peak_window(u_win, n_uwin, eff_amp, g);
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
    const double rel_thresh = 0.7079457843841379; /* 10^(-3/20) */
    const double snap_th    = 0.9988493699365052; /* 10^(-0.01/20) */

    float u_band[N_CH][N_BANDS][CHUNK_MAX];
    float u_win[N_BANDS][POST_DELAY + CHUNK_MAX];
    float v_win[N_BANDS][POST_DELAY + CHUNK_MAX];
    float x_win[N_BANDS][POST_DELAY + CHUNK_MAX];
    double v_zir[POST_DELAY + CHUNK_MAX];
    double x_zir[POST_DELAY + CHUNK_MAX];
    float bypass_out[N_CH][CHUNK_MAX];

    /* Step A: Advance bypass delay, ring buffers, float32-bilinear 3-tier TS predictors, and masking */
    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];

        float v_tmp[CHUNK_MAX];
        float x_tmp[CHUNK_MAX];
        bq3_process(&cs->hv_bq3, u_in[c], v_tmp, n);
        if (st->cfg.control_displacement) {
            bq3_process(&cs->hx_bq3, u_in[c], x_tmp, n);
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

        /* Psychoacoustic masking energy E_mask on tweeter channels (bandwidth == 2)
         * Exact float32 / Accelerate vDSP_DFT_zrop(640) + vDSP_zvmags + vDSP_sve path. */
        if (st->cfg.control_velocity && cs->cfg.bandwidth == 2 && st->dft_fb_fwd) {
            const float a_slow = (cs->cfg.mask_attack_s > 1e-6)
                               ? (float)exp(-dt_chunk / cs->cfg.mask_attack_s) : 0.0f;
            const float a_fast = (cs->cfg.mask_attack_fast_ms > 1e-4)
                               ? (float)exp(-dt_chunk / (cs->cfg.mask_attack_fast_ms * 1e-3)) : 0.0f;
            const float a_rel  = (cs->cfg.mask_release_s > 1e-6)
                               ? (float)exp(-dt_chunk / cs->cfg.mask_release_s) : 0.0f;
            const float rng    = (float)fmax(cs->cfg.mask_attack_range_db, 1.0);
            const float hyst_db = 12.0f;
            const float eps_med_p = 1.25e-21f; /* 5e-31 / 4e-10 -> -203.0 dB silence floor */
            const float gain_off_db = 10.03089987f; /* 1.0 + 10*log10(8) = 11.0 - 10*log10(1.25) */
            const float mask_floor = -203.0f;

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

            float v_inst = mask_floor;
            int got_signal = 0;
            if (cs->tw_active_cnt > 0) {
                float in_re[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
                float in_im[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
                float out_re[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
                float out_im[MASK_DFT_LEN / 2] __attribute__((aligned(64)));
                size_t base_in = (cs->tw_pos - MASK_WIN_LEN) & TW_RING_MASK;
                for (int k = 0; k < MASK_DFT_LEN / 2; k++) {
                    int p0 = 2 * k;
                    int p1 = 2 * k + 1;
                    in_re[k] = (p0 < MASK_WIN_LEN)
                             ? (cs->tw_in_ring[(base_in + (size_t)p0) & TW_RING_MASK] * st->hann640[p0])
                             : 0.0f;
                    in_im[k] = (p1 < MASK_WIN_LEN)
                             ? (cs->tw_in_ring[(base_in + (size_t)p1) & TW_RING_MASK] * st->hann640[p1])
                             : 0.0f;
                }
                vDSP_DFT_Execute(st->dft_fb_fwd, in_re, in_im, out_re, out_im);

                /* zrop output is 2*X -> |2*X|^2 = 4*|X|^2; uniform scale across all 321 bins */
                const float scale_pa = (float)(2.0 / (4.0 * st->mask_hann_norm * 4e-10));
                float mag2[MASK_DFT_LEN / 2 + 1];
                float sp[MASK_DFT_LEN / 2 + 1];
                mag2[0] = out_re[0] * out_re[0];
                mag2[MASK_DFT_LEN / 2] = out_im[0] * out_im[0];
                DSPSplitComplex Z1 = { out_re + 1, out_im + 1 };
                vDSP_zvmags(&Z1, 1, mag2 + 1, 1, MASK_DFT_LEN / 2 - 1);
                for (int k = 0; k <= MASK_DFT_LEN / 2; k++) {
                    sp[k] = mag2[k] * scale_pa * cs->tw_H2[k];
                }
                float p_full = 0.0f;
                vDSP_sve(sp, 1, &p_full, MASK_DFT_LEN / 2 + 1);
                float l1_full = 0.0f;
                for (int k = 0; k <= MASK_DFT_LEN / 2; k++) {
                    l1_full += sqrtf(sp[k]);
                }

                if (p_full > 0.0f && cs->mask_n_sb > 0) {
                    got_signal = 1;
                    float sb_val[MASK_DFT_LEN / 2];
                    int n_sb = cs->mask_n_sb;
                    for (int s = 0; s < n_sb; s++) {
                        int k0 = cs->mask_sb_lo[s];
                        int k1 = cs->mask_sb_hi[s];
                        float acc = 0.0f;
                        vDSP_sve(sp + k0, 1, &acc, (vDSP_Length)(k1 - k0));
                        sb_val[s] = acc / (float)(k1 - k0);
                    }
                    for (int a = 1; a < n_sb; a++) {
                        float key = sb_val[a];
                        int j = a - 1;
                        while (j >= 0 && sb_val[j] > key) { sb_val[j + 1] = sb_val[j]; j--; }
                        sb_val[j + 1] = key;
                    }
                    float med_p = (n_sb & 1)
                                ? sb_val[n_sb / 2]
                                : 0.5f * (sb_val[n_sb / 2 - 1] + sb_val[n_sb / 2]);
                    float med_db = 10.0f * log10f(med_p + eps_med_p);
                    float r_inst = sqrtf((float)(MASK_DFT_LEN / 2 + 1)) * sqrtf(p_full) / (l1_full + 3.4e-5f);
                    float r_sm = 0.1f * cs->mask_r_smooth + 0.9f * r_inst;
                    cs->mask_r_smooth = r_sm;
                    float r_cl = r_sm < 1.0f ? 1.0f : (r_sm > 5.0f ? 5.0f : r_sm);
                    v_inst = med_db + gain_off_db - 4.0f * r_cl;
                }
            }
            if (!got_signal) {
                cs->mask_r_smooth = 0.1f * cs->mask_r_smooth;
                float r_cl = cs->mask_r_smooth < 1.0f ? 1.0f : (cs->mask_r_smooth > 5.0f ? 5.0f : cs->mask_r_smooth);
                v_inst = 10.0f * log10f(eps_med_p) + gain_off_db - 4.0f * r_cl;
            }

            /* 1) Zero-latency asymmetric deadband hysteresis (+3.0 dB up-jump, -12.0 dB down-track) */
            float vh = cs->mask_e_hyst;
            if (v_inst > vh + 3.0f) {
                vh = v_inst;
            } else if (v_inst < vh - hyst_db) {
                vh = v_inst + hyst_db;
            }
            cs->mask_e_hyst = vh;

            /* 2) Update fast (symmetric LPF) & slow (asymmetric) references BEFORE output */
            float ef = a_fast * cs->mask_e_fast + (1.0f - a_fast) * vh;
            float es = (vh > cs->mask_e_slow)
                     ? (a_slow * cs->mask_e_slow + (1.0f - a_slow) * vh)
                     : (a_rel  * cs->mask_e_slow + (1.0f - a_rel)  * vh);
            cs->mask_e_fast = ef;
            cs->mask_e_slow = es;

            /* 3) Adaptive attack alpha lerp driven by (e_fast - e_slow) / MaskAttackRange */
            float delta = ef - es;
            float u_atk = delta > 0.0f ? fminf(delta / rng, 1.0f) : 0.0f;
            float a_eff = a_slow + u_atk * (a_fast - a_slow);
            float eo = (vh > cs->mask_e_smooth)
                     ? (a_eff * cs->mask_e_smooth + (1.0f - a_eff) * vh)
                     : (a_rel * cs->mask_e_smooth + (1.0f - a_rel) * vh);
            cs->mask_e_smooth = eo;
            cs->mask_e_db = fmaxf(eo, -20.0f);
        }
    }

    /* Step B: Mechanical limiting (Displacement -> Velocity -> SamplePeak) */
    const double g_temp_cur_snap = st->cfg.control_temperature ? st->g_temp_cur : 1.0;
    for (int c = 0; c < N_CH; c++) {
        LsmChState *cs = &st->ch[c];
        const double eff_amp   = cs->cfg.amplitude_limit - pilot_lin;
        const double eff_disp  = cs->cfg.displacement_limit;
        const double g_vel_min = pow(10.0, -cs->cfg.max_vel_atten_db / 20.0);

        /* Effective masked velocity limit (cross-channel max across tweeter channels) */
        double v_lim_raw = cs->cfg.velocity_limit[0];
        if (st->cfg.control_velocity && cs->cfg.bandwidth != 2) {
            double e_mask = -200.0;
            for (int m = 0; m < N_CH; m++) {
                if (st->ch[m].cfg.bandwidth == 2 && st->ch[m].mask_e_db > e_mask) {
                    e_mask = st->ch[m].mask_e_db;
                }
            }
            v_lim_raw = eval_masked_vlim(&cs->cfg, e_mask);
        }

        /* Quick peak pre-check over latency-aligned analysis window [0 .. POST_DELAY + n - 1] */
        double max_u_win = 0.0, max_v_full = 0.0, max_x_full = 0.0;
        size_t start_ring = (cs->ring_pos - n) & RING_MASK;
        for (int i = -POST_DELAY; i < (int)n; i++) {
            size_t center_idx = (start_ring + (size_t)i - FB_HALF) & RING_MASK;
            double au = fabs((double)cs->u_ring[center_idx]);
            if (au > max_u_win) max_u_win = au;
            double av = fabs((double)cs->v_ring[center_idx]);
            if (av > max_v_full) max_v_full = av;
            if (st->cfg.control_displacement) {
                double ax = fabs((double)cs->x_ring[center_idx]);
                if (ax > max_x_full) max_x_full = ax;
            }
        }

        /* Per-sample soft-knee velocity limit profile + 192-sample delay + falling linear ramp */
        double v_lim_win[POST_DELAY + CHUNK_MAX];
        double v_lim_next_prev = v_lim_raw;
        for (size_t i = 0; i < POST_DELAY; i++) v_lim_win[i] = cs->v_lim_delay[i];
        if (st->cfg.control_velocity && cs->cfg.bandwidth != 2) {
            double x_pk = max_v_full / fmax(v_lim_raw, 1e-12);
            double v_lim_soft = (x_pk > 0.95)
                              ? v_lim_raw * (1.0 - 0.05 * exp(-20.0 * (x_pk - 0.95)))
                              : max_v_full;
            if (v_lim_soft < cs->v_lim_prev) {
                for (size_t i = 0; i < n; i++) {
                    double frac = (double)(i + 1) / (double)n;
                    v_lim_win[POST_DELAY + i] = cs->v_lim_prev + frac * (v_lim_soft - cs->v_lim_prev);
                }
            } else {
                for (size_t i = 0; i < n; i++) v_lim_win[POST_DELAY + i] = v_lim_soft;
            }
            v_lim_next_prev = v_lim_soft;
        } else {
            for (size_t i = 0; i < n; i++) v_lim_win[POST_DELAY + i] = v_lim_raw;
        }

        /* Per-sample soft-knee displacement limit profile + 192-sample delay + falling linear ramp */
        double x_lim_win[POST_DELAY + CHUNK_MAX];
        double x_lim_next_prev = eff_disp;
        for (size_t i = 0; i < POST_DELAY; i++) x_lim_win[i] = cs->x_lim_delay[i];
        if (st->cfg.control_displacement) {
            double x_pk = max_x_full / fmax(eff_disp, 1e-12);
            double x_lim_soft = (x_pk > 0.99)
                              ? eff_disp * (1.0 - 0.01 * exp(-100.0 * (x_pk - 0.99)))
                              : max_x_full;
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

        int pre_active = st->active_mech[c];
        int warm_gate = pre_active || (cs->fb_idle_cnt < 3);
        double v_gate = !warm_gate ? 0.9790123 : 0.90;
        double x_gate = !pre_active ? 0.9957819 : 0.90;
        int trig_pk  = (st->cfg.control_sample_peak && !st->cfg.use_fast_peak && max_u_win > eff_amp);
        int trig_vel = (st->cfg.control_velocity && cs->cfg.bandwidth != 2 && max_v_full > v_gate * v_lim_raw);
        int trig_dsp = (st->cfg.control_displacement && max_x_full > x_gate * eff_disp);
        int need_analysis = pre_active || trig_pk || trig_vel || trig_dsp;

        if (need_analysis) {
            int use_dft640_fb = (st->dft_fb_fwd && st->dft_fb_inv && n == CHUNK_MAX);

            /* Backfill last POST_DELAY=192 samples into band_delay when waking up from idle */
            if (!pre_active) {
                if (use_dft640_fb) {
                    float prev_b[N_BANDS][CHUNK_MAX];
                    if (cs->fb_idle_cnt == 2) {
                        fb_dft640_block_sh96(st, cs, (start_ring - CHUNK_MAX) & RING_MASK, prev_b);
                    } else {
                        fb_dft640_block(st, cs, (start_ring - CHUNK_MAX) & RING_MASK, prev_b);
                    }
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

            /* Assemble unified 448-sample lookahead window u_win[b][0..POST_DELAY+n-1] */
            const size_t n_uwin = (size_t)POST_DELAY + n;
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

            /* Exact ZIR + ZSR velocity & displacement decomposition */
            const size_t v_start = (n_uwin > 48) ? 48 : 0;
            if (trig_vel) {
                LsmBiquad3Tier zq = cs->hv_out_bq3;
                float zeros[POST_DELAY + CHUNK_MAX];
                float vz_f[POST_DELAY + CHUNK_MAX];
                memset(zeros, 0, n_uwin * sizeof(float));
                bq3_process(&zq, zeros, vz_f, n_uwin);
                for (size_t i = 0; i < n_uwin; i++) {
                    v_zir[i] = (i < FB_HALF) ? (double)vz_f[i] : 0.0;
                }
                for (int b = 0; b < N_BANDS; b++) {
                    LsmBiquad3Tier bq_b = cs->hv_bq3;
                    bq3_reset(&bq_b);
                    bq3_process(&bq_b, u_win[b], v_win[b], n_uwin);
                }
            }
            if (trig_dsp) {
                LsmBiquad3Tier zq = cs->hx_out_bq3;
                float zeros[POST_DELAY + CHUNK_MAX];
                float xz_f[POST_DELAY + CHUNK_MAX];
                memset(zeros, 0, n_uwin * sizeof(float));
                bq3_process(&zq, zeros, xz_f, n_uwin);
                for (size_t i = 0; i < n_uwin; i++) {
                    x_zir[i] = (i < FB_HALF) ? (double)xz_f[i] : 0.0;
                }
                for (int b = 0; b < N_BANDS; b++) {
                    LsmBiquad3Tier bq_b = cs->hx_bq3;
                    bq3_reset(&bq_b);
                    bq3_process(&bq_b, u_win[b], x_win[b], n_uwin);
                }
            }

            /* Unified Pass-1 + single shared Pass-2 across Disp -> Vel -> SamplePeak */
            double v_th = (max_v_full <= 0.975 * v_lim_raw) ? (1.0 / 0.99) : 0.999999;
            double x_th = (max_x_full <= 0.99 * eff_disp)   ? (1.0 / 0.99) : 0.999999;
            double g_p1[N_BANDS] = {1.0, 1.0, 1.0, 1.0, 1.0};
            run_mech_cascade(
                cs, trig_dsp, trig_vel, trig_pk,
                x_zir, x_win, x_lim_win, x_th,
                v_zir, v_win, v_lim_win, v_start, v_th, g_vel_min,
                u_win, n_uwin, eff_amp, g_p1
            );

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
                for (int b = 0; b < N_BANDS; b++) g2_fin[b] = g_rel_cap[b];
                run_mech_cascade(
                    cs, trig_dsp, trig_vel, trig_pk,
                    x_zir, x_win, x_lim_win, x_th,
                    v_zir, v_win, v_lim_win, v_start, v_th, g_vel_min,
                    u_win, n_uwin, eff_amp, g2_fin
                );
                for (int b = 0; b < N_BANDS; b++) {
                    double g2 = g2_fin[b];
                    if (!is_rel[b] && g2 >= 1.0 - 1e-8 && cs->g_cur[b] < g_p1[b]) continue;
                    if (!is_rel[b] || g2 < g_rel_cap[b] - 1e-8) {
                        g_p1[b] = g2;
                    }
                }
            }

            double g_tgt[N_BANDS];
            int any_cut = 0;
            for (int b = 0; b < N_BANDS; b++) {
                g_tgt[b] = g_p1[b];
                if (g_tgt[b] < 1.0) any_cut = 1;
            }

            if (!pre_active && !any_cut) {
                /* Zero false wakeups: stay in 0-ULP byte-exact bypass */
                for (size_t i = 0; i < n; i++) {
                    y_out[c][i] = bypass_out[c][i];
                }
            } else {
                st->active_mech[c] = 1;
                double g_floor_b[N_BANDS];
                int attacking[N_BANDS];
                for (int b = 0; b < N_BANDS; b++) {
                    if (cs->g_cur[b] >= snap_th) {
                        cs->g_cur[b] = 1.0;
                    }
                    g_floor_b[b] = g_tgt[b];
                    if (g_tgt[b] < cs->g_cur[b] - 1e-9) {
                        cs->g_ramp_start[b]  = cs->g_cur[b];
                        cs->g_ramp_target[b] = (double)(0.99f * (float)g_tgt[b]);
                        cs->ramp_pos[b] = 0;
                        attacking[b] = 1;
                    } else {
                        cs->ramp_pos[b] = -1;
                        attacking[b] = 0;
                    }
                }

                int still_active = 0;
                for (size_t i = 0; i < n; i++) {
                    float sum_f = 0.0f;
                    for (int b = 0; b < N_BANDS; b++) {
                        size_t ridx = (cs->band_delay_pos - POST_DELAY) & DELAY_MASK;
                        float delayed_ub = cs->band_delay[b][ridx];
                        cs->band_delay[b][cs->band_delay_pos] = u_band[c][b][i];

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
                        float geff = ((float)g_temp_cur_snap < gbf) ? (float)g_temp_cur_snap : gbf;
                        sum_f = sum_f + (geff * delayed_ub);

                        if ((double)gbf < snap_th || g_tgt[b] < snap_th) {
                            still_active = 1;
                        }
                    }
                    cs->band_delay_pos = (cs->band_delay_pos + 1) & DELAY_MASK;
                    y_out[c][i] = sum_f;
                }

                for (int b = 0; b < N_BANDS; b++) {
                    if (!attacking[b]) {
                        cs->g_cur[b] = (double)(float)cs->g_cur[b];
                    }
                }
                if (!still_active && !any_cut) {
                    st->active_mech[c] = 0;
                    for (int b = 0; b < N_BANDS; b++) {
                        cs->g_cur[b] = 1.0;
                    }
                }
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                y_out[c][i] = bypass_out[c][i];
            }
        }

        /* Update 3-chunk filterbank idle cooldown counter */
        {
            int fb_warm = pre_active
                       || st->active_mech[c]
                       || (st->cfg.control_velocity && cs->cfg.bandwidth != 2 && max_v_full > 0.95 * v_lim_raw)
                       || (st->cfg.control_displacement && max_x_full > 0.99 * eff_disp)
                       || trig_pk;
            if (fb_warm) {
                cs->fb_idle_cnt = 0;
            } else if (cs->fb_idle_cnt < 4) {
                cs->fb_idle_cnt++;
            }
        }

        /* Advance post-limiter actual-output H_v / H_x state and delayed limit profiles */
        cs->v_lim_prev = v_lim_next_prev;
        for (size_t i = 0; i < POST_DELAY; i++) cs->v_lim_delay[i] = v_lim_win[n + i];
        cs->x_lim_prev = x_lim_next_prev;
        for (size_t i = 0; i < POST_DELAY; i++) cs->x_lim_delay[i] = x_lim_win[n + i];

        if (st->cfg.control_velocity && cs->cfg.bandwidth != 2) {
            float dummy[CHUNK_MAX];
            bq3_process(&cs->hv_out_bq3, y_out[c], dummy, n);
        }
        if (st->cfg.control_displacement) {
            float dummy[CHUNK_MAX];
            bq3_process(&cs->hx_out_bq3, y_out[c], dummy, n);
        }

        /* Optional zero-lookahead FastPeak limiter (UseFastPeakSampleControl == 1, 0-ULP float32) */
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

    /* Step C: Thermal protection (ControlTemperature == 1) */
    if (st->cfg.control_temperature) {
        const double slow_rel_s = fmax(st->cfg.slow_release_ms * 1e-3, 0.5);
        const double alpha_slow = 1.0 - exp(-log(100.0) * dt_chunk / slow_rel_s);
        double g_temp_min = 1.0;

        for (int c = 0; c < N_CH; c++) {
            LsmChState *cs = &st->ch[c];
            const double vfs = cs->cfg.volts_full_scale;
            const double g_floor = pow(10.0, -cs->cfg.max_temp_atten_db / 20.0);
            const double *yb = cs->cfg.therm_y_b;
            const double *ya = cs->cfg.therm_y_a;
            double z0 = cs->therm_y_z[0], z1 = cs->therm_y_z[1];
            double z2 = cs->therm_y_z[2], z3 = cs->therm_y_z[3];

            /* 1) 160-sample delayed unit-gain electrical power via Y(z) Re(V*I*) = mean_hann(v*i) */
            double sum_vi = 0.0;
            double sum_w = 0.0;
            const double two_pi_n = 2.0 * M_PI / (double)n;
            size_t th_start = (cs->ring_pos - n - FB_HALF) & RING_MASK;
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

            /* Effective applied gain on this channel (true RMS of thermal ramp + mechanical limiter) */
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
            double d_vc   = exp(-dt_chunk / fmax(cs->cfg.tau_vc, 1e-3));
            double d_mag  = exp(-dt_chunk / fmax(cs->cfg.tau_mag, 1e-3));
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
                cs->g_temp_target = g_cur_ch + alpha_slow * (g_tgt - g_cur_ch);
                if (cs->g_temp_target > 1.0 - 1e-7 && t_vc < t_soft - 5.0) {
                    cs->g_temp_target = 1.0;
                    cs->hard_stage = 0;
                }
            }

            if (cs->g_temp_target < g_temp_min) g_temp_min = cs->g_temp_target;
        }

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

    for (size_t bpos = 0; bpos < n_frames; bpos += block_size) {
        size_t brem = (bpos + block_size <= n_frames) ? block_size : (n_frames - bpos);
        size_t off = 0;
        while (off < brem) {
            size_t n = (brem - off > CHUNK_MAX) ? CHUNK_MAX : (brem - off);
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
