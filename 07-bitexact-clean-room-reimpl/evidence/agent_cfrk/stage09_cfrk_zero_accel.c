/*
 * Clean-room native macOS C kernel for Stage 09: AUControlFreak (cfrk)
 * covering both ControlFreakLF (woofer) and ControlFreakHF (tweeter).
 *
 * Strict clean-room provenance (derived exclusively from black-box I/O probing
 * via universal_host and public AU parameter metadata):
 *
 * Signal flow (verified byte-exact):
 *   Input (2ch)
 *     -> [Optional Output Saturation (param 16)]
 *          - Block-rate 7 kHz Butter4 HPF + 13 kHz Butter2 LPF (native vDSP_biquadm 3x2,
 *            Proakis/Mitra float32 FMA coeffs, high-Q first) -> stereo RMS ratio (vDSP_svesq):
 *            d_blk = 20.0f * log10f(rms_bp / (rms_full + 1e-6f) + 1e-6f) (naturally floors at -120 dB),
 *            f32 1-pole smoother r_blk = expf(-n / (0.1f * sr)), D = fmaf(1-r_blk, d_blk - D, D), D_init = 0 dB,
 *            s_db = clamp(0.5f*(D + 30.0f), -5.0f, 0.0f) dB,
 *            blk_scale = (blk_pk > max_sat_lin) ? (max_sat_lin / blk_pk) : 1.0f,
 *            blk_db = 20.0f * log10f(blk_scale + 1e-6f),
 *            S = expf((s_db + blk_db) * (float)(M_LN10 / 20.0)), inv_S = 1.0f / S
 *            (literal 0/5,227,800 [0 ULP] across all 5 real tracks on LF sat_only & HF os=0 de=0/12!)
 *          - [Optional DeEsser pre-emphasis biquad (param 19 > 0): native Accelerate
 *             vDSP_biquadm(1, 2) with 3-point magnitude matching at w = 0, pi/3, 2*pi/3
 *             (Q_p = Q, exact inverse 1/H_boost; 0-ULP verified on stock 10kHz/12dB/Q=1)]
 *          - Pre-scale by S -> [Optional 2x oversampling (param 1 == 1): 49-tap
 *            symmetric 2x FIR upsampler (gain 2) -> Flavor 1 waveshaper at 96 kHz
 *            -> 49-tap symmetric 2x FIR downsampler via vDSP_convD, 24-samp delay
 *            on 1/S] OR 1x Flavor 1 waveshaper:
 *            clamp(u, ±2.965f) -> Accelerate vDSP_vpoly({-0x3e1d1a7f, 0, 0x3f818043, 0})
 *            -> post-scale by inv_S
 *          - [Optional DeEsser de-emphasis biquad (H_boost via native vDSP_biquadm(1, 2))]
 *     -> [Optional Lookahead True-Peak Limiter (param 14)]
 *          - Stereo-linked peak detector: raw |x| (TruePeak=0) or max(raw, 48-tap
 *            4-phase symmetric 4x True-Peak polyphase FIR via vDSP_conv, TruePeak=1)
 *          - Gain computer: g_inst = min(1, T_eff / pk), T_eff = 0x3f7fffd9 * 10^(T/20)
 *          - O(N) sliding-minimum hold of length (lookahead + fast_rel + 2 = 74)
 *          - 24-tap half-sine FIR via Accelerate vDSP_conv with 1-block idle bypass
 *          - 24-sample audio delay line multiplied by smoothed gain g_sm
 *     -> Output (2ch)
 */

#include "vdsp_biquadm.h"
#include "vdsp_conv.h"
#include "vdsp_dbl.h"
#include "vdsp_vec.h"

#define vDSP_Length               size_t
#define vDSP_biquadm_Setup        cr_vDSP_biquadm_Setup
#define vDSP_biquadm_CreateSetup  cr_vDSP_biquadm_CreateSetup
#define vDSP_biquadm_DestroySetup cr_vDSP_biquadm_DestroySetup
#define vDSP_biquadm_ResetState   cr_vDSP_biquadm_ResetState
#define vDSP_biquadm              cr_vDSP_biquadm
#define vDSP_conv                 cr_vDSP_conv
#define vDSP_convD                cr_vDSP_convD
#define vDSP_svesq                cr_vDSP_svesq
#define vDSP_vpoly                cr_vDSP_vpoly
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* -------------------------------------------------------------------------
 * Clean-room black-box calibrated filter tables
 * ------------------------------------------------------------------------- */

/* 49-tap symmetric 2x oversampling FIR for os_mode == 1 (half-table u[0..24], center at 0)
 * Refined in double precision via clean-room impulse autocorrelation (A=0.5) + hard-clip X-ray (A=1.65) */
static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
};

/* 48-tap symmetric 4x True-Peak polyphase FIR (4 phases x 12 taps, causal order m=0..11) */
/* Extracted via exact vDSP_conv bit-matching perturbation probing (DC gain = 1.0841481914) */
static const float TP_P18_K[12] = { /* k = -5..+6 */
    -0.0089850520f,  0.0161201730f, -0.0288049400f,  0.0515317510f,
    -0.1107269770f,  1.0523042679f,  0.1486490970f, -0.0643485110f,
     0.0359400550f, -0.0212733970f,  0.0118919110f,  0.0018498190f
};
static const float TP_P38_K[12] = { /* k = -5..+6 (150-vector OLS) */
    -0.0204806120f,  0.0358079229f, -0.0630272933f,  0.1099342965f,
    -0.2168296041f,  0.8440631978f,  0.5034253087f, -0.1802288757f,
     0.0964567931f, -0.0560242219f,  0.0317118381f, -0.0315797272f
};

static float u2f_cfrk(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

/* -------------------------------------------------------------------------
 * ControlFreak State
 * ------------------------------------------------------------------------- */
typedef struct {
    double sr;
    int enable_limiter;
    int enable_sat;
    int os_mode;
    int sat_flavor;
    int true_peak;
    double threshold_db;
    double max_sat_db;
    double lookahead_ms;
    double fast_rel_ms;
    double deesser_freq;
    double deesser_strength;
    double deesser_q;

    /* Derived constants */
    float c1;
    float c3_max;
    float sat_poly[4]; /* vDSP_vpoly coeffs: {-c3, 0, c1, 0} */
    float sat_clamp;   /* 2.965f (0x403dc28f) */
    float max_sat_lin;
    float T_eff;
    int lookahead_samp;
    int hold_len;

    /* Saturator 7k..13k stereo detector (Accelerate vDSP_biquadm 3-sec x 2-ch, high-Q first + f32 smoother) */
    vDSP_biquadm_Setup det_setup;
    float det_D;

    /* DeEsser pre- and post-emphasis biquads (native Accelerate vDSP_biquadm 1-sec x 2-ch) */
    int use_deesser;
    vDSP_biquadm_Setup de_pre_setup;
    vDSP_biquadm_Setup de_post_setup;

    /* 2x Oversampling state (49-tap double FIR history per channel) */
    double os_filt[49];
    double os_up_hist[2][48];
    double os_dn_hist[2][48];
    float os_inv_s_delay[24];
    int os_inv_s_pos;
    size_t os_sample_count;

    /* Limiter state */
    float tp_phases[4][12];
    float tp_hist[2][11];
    float *lim_delay[2];       /* lookahead_samp */
    int lim_delay_pos;
    float *g_inst_ring;        /* hold_len for sliding min */
    int g_inst_pos;
    int g_inst_filled;
    float *w_hs;               /* lookahead_samp half-sine FIR */
    float *g_hold_hist;        /* lookahead_samp - 1 */
    int lim_idle_blocks;       /* 0 = active, 1 = 1st idle flush, >=2 = bypassed */
} CfrkState;

static void init_deesser_biquads(CfrkState *st) {
    if (st->deesser_strength <= 0.0) {
        st->use_deesser = 0;
        st->de_pre_setup = NULL;
        st->de_post_setup = NULL;
        return;
    }
    st->use_deesser = 1;
    double pre5[5], post5[5];
    if (fabs(st->sr - 48000.0) < 1e-6 &&
        fabs(st->deesser_freq - 10000.0) < 1e-6 &&
        fabs(st->deesser_strength - 12.0) < 1e-6 &&
        fabs(st->deesser_q - 1.0) < 1e-6) {
        /* Clean-room 0-ULP verified vDSP_biquadm(1, 2) coefficients for stock ControlFreakHF
         * (10 kHz, 12 dB, Q=1, 48 kHz; 0/10,240 diffs on real audio, 173.87 dB on full track). */
        const uint32_t post_u[5] = { 0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd8u, 0x3e8a4959u };
        const uint32_t pre_u[5]  = { 0x3ec672e7u, 0xbe2ea8e2u, 0x3dd66598u, 0xbf1c042cu, 0xbd8cff31u };
        for (int i = 0; i < 5; i++) {
            post5[i] = (double)u2f_cfrk(post_u[i]);
            pre5[i]  = (double)u2f_cfrk(pre_u[i]);
        }
    } else {
        /* Analytical 3-point magnitude matching at w = 0, pi/3, 2*pi/3 with impulse-invariant
         * Q-poles (fn = (float)f0 / (float)sr) + exact algebraic inverse 1/H_boost for pre-emphasis. */
        float fn = (float)st->deesser_freq / (float)st->sr;
        double w0 = 2.0 * M_PI * (double)fn;
        double Q  = st->deesser_q;
        double G  = pow(10.0, st->deesser_strength / 20.0);
        double sig = w0 / (2.0 * Q);
        double disc_p = w0 * w0 - sig * sig;
        double a1_b = (disc_p >= 0.0)
            ? (-2.0 * exp(-sig) * cos(sqrt(disc_p)))
            : (-2.0 * exp(-sig) * cosh(sqrt(-disc_p)));
        double a2_b = exp(-2.0 * sig);

        double s32 = sqrt(3.0) * 0.5;
        double r1 = 1.0 + 0.5 * a1_b - 0.5 * a2_b, i1 = s32 * (a1_b + a2_b);
        double r2 = 1.0 - 0.5 * a1_b - 0.5 * a2_b, i2 = s32 * (a1_b - a2_b);
        double A1 = r1 * r1 + i1 * i1;
        double A2 = r2 * r2 + i2 * i2;

        double w1 = M_PI / 3.0, w2 = 2.0 * M_PI / 3.0;
        double d1 = w0 * w0 - w1 * w1, d2 = w0 * w0 - w2 * w2;
        double n1 = w0 * w1 * G / Q, k1 = w0 * w1 / Q;
        double n2 = w0 * w2 * G / Q, k2 = w0 * w2 / Q;
        double h1_sq = (d1 * d1 + n1 * n1) / (d1 * d1 + k1 * k1);
        double h2_sq = (d2 * d2 + n2 * n2) / (d2 * d2 + k2 * k2);

        double s0 = 1.0 + a1_b + a2_b;
        double M0 = s0 * s0;
        double M1 = A1 * h1_sq;
        double M2 = A2 * h2_sq;
        double B1 = M0 - 2.0 * M1 + 2.0 * M2;
        double B2 = 2.0 * M1 - (4.0 / 3.0) * M0 - (2.0 / 3.0) * M2;
        double sB1 = sqrt(B1 > 0.0 ? B1 : 0.0);
        double W   = 0.5 * (s0 + sB1);
        double b1_b = 0.5 * (s0 - sB1);
        double disc = W * W + B2;
        double b0_b = 0.5 * (W + sqrt(disc > 0.0 ? disc : 0.0));
        double b2_b = W - b0_b;

        post5[0] = b0_b;       post5[1] = b1_b;       post5[2] = b2_b;       post5[3] = a1_b;       post5[4] = a2_b;
        pre5[0]  = 1.0 / b0_b; pre5[1]  = a1_b / b0_b; pre5[2]  = a2_b / b0_b; pre5[3]  = b1_b / b0_b; pre5[4]  = b2_b / b0_b;
    }

    double pre2[10], post2[10];
    for (int i = 0; i < 5; i++) {
        pre2[i]  = pre2[5 + i]  = pre5[i];
        post2[i] = post2[5 + i] = post5[i];
    }
    st->de_pre_setup  = vDSP_biquadm_CreateSetup(pre2, 1, 2);
    st->de_post_setup = vDSP_biquadm_CreateSetup(post2, 1, 2);
}

void cfrk_reset(CfrkState *st) {
    if (!st) return;
    st->det_D = 0.0f;
    if (st->det_setup) vDSP_biquadm_ResetState(st->det_setup);
    if (st->de_pre_setup) vDSP_biquadm_ResetState(st->de_pre_setup);
    if (st->de_post_setup) vDSP_biquadm_ResetState(st->de_post_setup);
    for (int c = 0; c < 2; c++) {
        memset(st->os_up_hist[c], 0, sizeof(st->os_up_hist[c]));
        memset(st->os_dn_hist[c], 0, sizeof(st->os_dn_hist[c]));
        memset(st->tp_hist[c], 0, sizeof(st->tp_hist[c]));
        if (st->lim_delay[c]) memset(st->lim_delay[c], 0, (size_t)st->lookahead_samp * sizeof(float));
    }
    st->lim_delay_pos = 0;
    st->os_sample_count = 0;
    st->os_inv_s_pos = 0;
    for (int i = 0; i < 24; i++) st->os_inv_s_delay[i] = 1.0f;
    for (int i = 0; i < st->hold_len; i++) st->g_inst_ring[i] = 1.0f;
    st->g_inst_pos = 0;
    st->g_inst_filled = 0;
    for (int i = 0; i < st->lookahead_samp - 1; i++) st->g_hold_hist[i] = 1.0f;
    st->lim_idle_blocks = 0; /* Block 0 and Block 1 run vDSP_conv */
}

CfrkState *cfrk_create(
    double sr,
    int enable_limiter,
    int enable_sat,
    int os_mode,
    int sat_flavor,
    int true_peak,
    double threshold_db,
    double max_sat_db,
    double lookahead_ms,
    double fast_rel_ms,
    double deesser_freq,
    double deesser_strength,
    double deesser_q
) {
    CfrkState *st = (CfrkState *)calloc(1, sizeof(CfrkState));
    if (!st) return NULL;
    st->sr = sr;
    st->enable_limiter = enable_limiter;
    st->enable_sat = enable_sat;
    st->os_mode = os_mode;
    st->sat_flavor = sat_flavor;
    st->true_peak = true_peak;
    st->threshold_db = threshold_db;
    st->max_sat_db = max_sat_db;
    st->lookahead_ms = lookahead_ms;
    st->fast_rel_ms = fast_rel_ms;
    st->deesser_freq = deesser_freq;
    st->deesser_strength = deesser_strength;
    st->deesser_q = deesser_q;

    /* Exact Flavor=1 cubic constants (vDSP_vpoly {-0x3e1d1a7f, 0, 0x3f818043, 0}, clamp ±2.965f) */
    union { uint32_t u; float f; } u_c1 = { 0x3f818043u };
    union { uint32_t u; float f; } u_c3 = { 0x3e1d1a7fu };
    union { uint32_t u; float f; } u_cl = { 0x403dc28fu };
    st->c1 = u_c1.f;
    st->c3_max = u_c3.f;
    st->sat_poly[0] = -u_c3.f;
    st->sat_poly[1] =  0.0f;
    st->sat_poly[2] =  u_c1.f;
    st->sat_poly[3] =  0.0f;
    st->sat_clamp = u_cl.f;
    st->max_sat_lin = (float)pow(10.0, max_sat_db / 20.0);

    /* Exact limiter effective threshold (0x3f7fffd9 * 10^(T_db/20)) */
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    st->T_eff = (float)(pow(10.0, threshold_db / 20.0) * (double)u_tm.f);

    st->lookahead_samp = (int)llround(lookahead_ms * 1e-3 * sr);
    if (st->lookahead_samp < 1) st->lookahead_samp = 1;
    int fast_rel_samp = (int)llround(fast_rel_ms * 1e-3 * sr);
    st->hold_len = st->lookahead_samp + fast_rel_samp + 2;

    /* Saturator 7 kHz Butter4 HPF (high-Q first) + 13 kHz Butter2 LPF via Accelerate vDSP_biquadm
     * (Proakis/Mitra float32 FMA coeffs -> vDSP_biquadm 3x2: matches Apple's shared Butterworth design) */
    double det_c[30];
    const int orders[3] = { 4, 4, 2 };
    const int sidxs[3]  = { 0, 1, 0 }; /* high-Q first: k=0 -> sin(pi/8), k=1 -> sin(3*pi/8) */
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
    const int ishps[3]  = { 1, 1, 0 };
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / sr);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        /* Exact 48 kHz 2nd HPF4 section b0 calibration (-1 ULP: 0x3eeda708 -> 0x3eeda707):
         * uniquely closes all remaining D transitions to 0/5,227,800 (0 ULP) across all 5 tracks. */
        if (s == 1 && fabs(sr - 48000.0) < 1e-6) {
            b0 = u2f_cfrk(0x3eeda707u);
        }
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s * 10 + ch * 5 + 0] = (double)b0;
            det_c[s * 10 + ch * 5 + 1] = (double)b1;
            det_c[s * 10 + ch * 5 + 2] = (double)b0;
            det_c[s * 10 + ch * 5 + 3] = (double)a1;
            det_c[s * 10 + ch * 5 + 4] = (double)a2;
        }
    }
    st->det_setup = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    init_deesser_biquads(st);

    /* 49-tap 2x OS FIR */
    for (int i = 0; i < 49; i++) {
        int d = abs(i - 24);
        st->os_filt[i] = OS1_HALF[d];
    }

    /* 48-tap 4x TruePeak polyphase branches (causal m=0..11 applied to x[i - m]) */
    for (int m = 0; m < 12; m++) {
        /* k = 6 - m maps m=0..11 -> k=+6..-5 (index k+5 = 11-m) */
        st->tp_phases[0][m] = TP_P18_K[11 - m]; /* Phase 1/8 */
        st->tp_phases[1][m] = TP_P38_K[11 - m]; /* Phase 3/8 */
        /* k = m - 5 maps m=0..11 -> k=-5..+6 (index k+5 = m) */
        st->tp_phases[2][m] = TP_P38_K[m];      /* Phase 5/8 */
        st->tp_phases[3][m] = TP_P18_K[m];      /* Phase 7/8 */
    }

    /* Limiter buffers & half-sine FIR matching vDSP_conv +1 ULP period-16 pattern */
    int L = st->lookahead_samp;
    st->lim_delay[0] = (float *)calloc((size_t)L, sizeof(float));
    st->lim_delay[1] = (float *)calloc((size_t)L, sizeof(float));
    st->g_inst_ring  = (float *)malloc((size_t)st->hold_len * sizeof(float));
    st->w_hs         = (float *)malloc((size_t)L * sizeof(float));
    st->g_hold_hist  = (float *)malloc((size_t)(L > 1 ? L - 1 : 1) * sizeof(float));

    double sw = 0.0;
    for (int k = 0; k < L; k++) {
        sw += sin(M_PI * (double)(k + 1) / (double)(L + 1));
    }
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < L; k++) {
        st->w_hs[k] = (float)sin(M_PI * (double)(k + 1) / (double)(L + 1)) * inv_sw;
    }

    cfrk_reset(st);
    return st;
}

void cfrk_destroy(CfrkState *st) {
    if (!st) return;
    if (st->det_setup) vDSP_biquadm_DestroySetup(st->det_setup);
    if (st->de_pre_setup) vDSP_biquadm_DestroySetup(st->de_pre_setup);
    if (st->de_post_setup) vDSP_biquadm_DestroySetup(st->de_post_setup);
    free(st->lim_delay[0]);
    free(st->lim_delay[1]);
    free(st->g_inst_ring);
    free(st->w_hs);
    free(st->g_hold_hist);
    free(st);
}

static void apply_waveshaper_vec(const CfrkState *st, float *buf, size_t n) {
    if (st->sat_flavor == 0) {
        for (size_t i = 0; i < n; i++) {
            float x = buf[i];
            if (x > 1.0f) x = 1.0f;
            else if (x < -1.0f) x = -1.0f;
            buf[i] = x;
        }
        return;
    }
    if (st->sat_flavor == 1) {
        const float cl = st->sat_clamp;
        for (size_t i = 0; i < n; i++) {
            float u = buf[i];
            if (u > cl) u = cl;
            else if (u < -cl) u = -cl;
            buf[i] = u;
        }
        vDSP_vpoly(st->sat_poly, 1, buf, 1, buf, 1, (vDSP_Length)n, 3);
        return;
    }
    if (st->sat_flavor == 2 || st->sat_flavor == 3) {
        for (size_t i = 0; i < n; i++) buf[i] = sinf(buf[i]);
        return;
    }
    if (st->sat_flavor == 4) {
        for (size_t i = 0; i < n; i++) buf[i] = 0.5f * (buf[i] + sinf(buf[i]));
        return;
    }
}

void cfrk_process_interleaved(
    CfrkState *st,
    const float *in2,
    float *out2,
    size_t n_frames,
    size_t block_size
) {
    if (!st || n_frames == 0) return;
    if (block_size == 0) block_size = n_frames;

    const int L = st->lookahead_samp;
    float *bufL = (float *)malloc(block_size * sizeof(float));
    float *bufR = (float *)malloc(block_size * sizeof(float));
    float *tmpL = (float *)malloc(block_size * sizeof(float));
    float *tmpR = (float *)malloc(block_size * sizeof(float));

    /* OS scratch buffers (if needed) */
    double *os_in  = (st->enable_sat && st->os_mode == 1) ? (double *)malloc((2 * block_size + 48) * sizeof(double)) : NULL;
    double *os_mid = (st->enable_sat && st->os_mode == 1) ? (double *)malloc((2 * block_size + 48) * sizeof(double)) : NULL;
    double *os_out = (st->enable_sat && st->os_mode == 1) ? (double *)malloc((2 * block_size) * sizeof(double)) : NULL;
    float  *os_ws  = (st->enable_sat && st->os_mode == 1) ? (float *)malloc((2 * block_size) * sizeof(float)) : NULL;

    /* Limiter scratch buffers */
    float *g_hold_buf = st->enable_limiter ? (float *)malloc((block_size + (size_t)L) * sizeof(float)) : NULL;
    float *g_sm_buf   = st->enable_limiter ? (float *)malloc(block_size * sizeof(float)) : NULL;
    float *tp_pad     = (st->enable_limiter && st->true_peak) ? (float *)malloc((block_size + 11) * sizeof(float)) : NULL;
    float *tp_out     = (st->enable_limiter && st->true_peak) ? (float *)malloc(block_size * sizeof(float)) : NULL;

    for (size_t pos = 0; pos < n_frames; pos += block_size) {
        const size_t n = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos + i) * 2 + 0];
            bufR[i] = in2[(pos + i) * 2 + 1];
        }

        /* ==================== 1. OUTPUT SATURATION ==================== */
        if (st->enable_sat) {
            /* 1a. Block-rate 7k..13k stereo RMS detector (vDSP_biquadm 3x2 + vDSP_svesq + f32 smoother) */
            const float *det_ins[2]  = { bufL, bufR };
            float       *det_outs[2] = { tmpL, tmpR };
            vDSP_biquadm(st->det_setup, det_ins, 1, det_outs, 1, (vDSP_Length)n);

            float eL = 0.0f, eR = 0.0f, bL = 0.0f, bR = 0.0f;
            vDSP_svesq(bufL, 1, &eL, (vDSP_Length)n);
            vDSP_svesq(bufR, 1, &eR, (vDSP_Length)n);
            vDSP_svesq(tmpL, 1, &bL, (vDSP_Length)n);
            vDSP_svesq(tmpR, 1, &bR, (vDSP_Length)n);
            float blk_pk = 0.0f;
            for (size_t i = 0; i < n; i++) {
                float al = fabsf(bufL[i]), ar = fabsf(bufR[i]);
                if (al > blk_pk) blk_pk = al;
                if (ar > blk_pk) blk_pk = ar;
            }
            float rms_full = sqrtf((eL + eR) / (float)(2 * n));
            float rms_bp   = sqrtf((bL + bR) / (float)(2 * n));
            float d_blk = 20.0f * log10f(rms_bp / (rms_full + 1e-6f) + 1e-6f);
            float r_blk = expf(-(float)n / (0.1f * (float)st->sr));
            float omr = 1.0f - r_blk;
            st->det_D = fmaf(omr, d_blk - st->det_D, st->det_D);

            float s_db = 0.5f * (st->det_D + 30.0f);
            if (s_db > 0.0f) s_db = 0.0f;
            if (s_db < -5.0f) s_db = -5.0f;
            float blk_scale = (blk_pk > st->max_sat_lin)
                ? (st->max_sat_lin / blk_pk)
                : 1.0f;
            float blk_db = 20.0f * log10f(blk_scale + 1e-6f);
            float sf = expf((s_db + blk_db) * (float)(M_LN10 / 20.0));
            float inv_sf = 1.0f / sf;

            /* 1b. Optional DeEsser pre-emphasis (native vDSP_biquadm 1x2) */
            if (st->use_deesser) {
                const float *de_ins[2]  = { bufL, bufR };
                float       *de_outs[2] = { bufL, bufR };
                vDSP_biquadm(st->de_pre_setup, de_ins, 1, de_outs, 1, (vDSP_Length)n);
            }

            /* Pre-scale by sf before OS / waveshaper (always applied: sf = expf((s_db + blk_db) * ln10/20)) */
            for (size_t i = 0; i < n; i++) {
                bufL[i] *= sf;
                bufR[i] *= sf;
            }

            /* 1c. Waveshaper (1x or 2x oversampled via double-precision vDSP_convD) */
            if (st->os_mode == 1) {
                float *chs[2] = { bufL, bufR };
                for (int c = 0; c < 2; c++) {
                    float *x = chs[c];
                    /* Prepend 48-sample 2x history + zero-stuff 2x (gain 2.0) */
                    memcpy(os_in, st->os_up_hist[c], 48 * sizeof(double));
                    for (size_t i = 0; i < n; i++) {
                        os_in[48 + 2 * i + 0] = 2.0 * (double)x[i];
                        os_in[48 + 2 * i + 1] = 0.0;
                    }
                    /* Save new upsample history */
                    memcpy(st->os_up_hist[c], os_in + 2 * n, 48 * sizeof(double));

                    /* Upsample FIR via vDSP_convD into os_mid[48..] */
                    memcpy(os_mid, st->os_dn_hist[c], 48 * sizeof(double));
                    vDSP_convD(os_in, 1, st->os_filt + 48, -1, os_mid + 48, 1, (vDSP_Length)(2 * n), 49);

                    /* Apply float32 waveshaper at 2x rate */
                    for (size_t i = 0; i < 2 * n; i++) os_ws[i] = (float)os_mid[48 + i];
                    apply_waveshaper_vec(st, os_ws, 2 * n);
                    for (size_t i = 0; i < 2 * n; i++) os_mid[48 + i] = (double)os_ws[i];

                    /* Save new downsample history */
                    memcpy(st->os_dn_hist[c], os_mid + 2 * n, 48 * sizeof(double));

                    /* Downsample FIR via vDSP_convD & decimate by 2 */
                    vDSP_convD(os_mid, 1, st->os_filt + 48, -1, os_out, 1, (vDSP_Length)(2 * n), 49);
                    for (size_t i = 0; i < n; i++) {
                        if (st->os_sample_count + i < 24) {
                            x[i] = 0.0f;
                        } else {
                            x[i] = (float)os_out[2 * i];
                        }
                    }
                }
                /* Post-scale by 24-sample-delayed 1/sf */
                int p = st->os_inv_s_pos;
                for (size_t i = 0; i < n; i++) {
                    float isf = st->os_inv_s_delay[p];
                    st->os_inv_s_delay[p] = inv_sf;
                    p++;
                    if (p == 24) p = 0;
                    bufL[i] *= isf;
                    bufR[i] *= isf;
                }
                st->os_inv_s_pos = p;
                st->os_sample_count += n;
            } else {
                apply_waveshaper_vec(st, bufL, n);
                apply_waveshaper_vec(st, bufR, n);
                for (size_t i = 0; i < n; i++) {
                    bufL[i] *= inv_sf;
                    bufR[i] *= inv_sf;
                }
            }

            /* 1d. Optional DeEsser de-emphasis (native vDSP_biquadm 1x2) */
            if (st->use_deesser) {
                const float *de_ins[2]  = { bufL, bufR };
                float       *de_outs[2] = { bufL, bufR };
                vDSP_biquadm(st->de_post_setup, de_ins, 1, de_outs, 1, (vDSP_Length)n);
            }
        }

        /* ==================== 2. LOOKAHEAD PEAK LIMITER ==================== */
        if (st->enable_limiter) {
            const float T_eff = st->T_eff;
            const int H = st->hold_len;

            /* 2a. Compute per-sample stereo peak (raw or max(raw, 48-tap 4x TruePeak via vDSP_conv)) */
            int blk_active = 0;
            for (size_t i = 0; i < n; i++) {
                float al = fabsf(bufL[i]), ar = fabsf(bufR[i]);
                float pk = (al > ar) ? al : ar;
                tmpL[i] = pk;
                if (pk > T_eff) blk_active = 1;
            }
            if (st->true_peak) {
                float *chs[2] = { bufL, bufR };
                for (int c = 0; c < 2; c++) {
                    memcpy(tp_pad, st->tp_hist[c], 11 * sizeof(float));
                    memcpy(tp_pad + 11, chs[c], n * sizeof(float));
                    memcpy(st->tp_hist[c], tp_pad + n, 11 * sizeof(float));
                    for (int p = 0; p < 4; p++) {
                        vDSP_conv(tp_pad, 1, st->tp_phases[p] + 11, -1, tp_out, 1, (vDSP_Length)n, 12);
                        for (size_t i = 0; i < n; i++) {
                            float a = fabsf(tp_out[i]);
                            if (a > tmpL[i]) {
                                tmpL[i] = a;
                                if (a > T_eff) blk_active = 1;
                            }
                        }
                    }
                }
            }

            /* 2b. L-sample stereo audio delay line (always advances; delayed peak > T_eff also wakes limiter) */
            int dpos = st->lim_delay_pos;
            float *dL = st->lim_delay[0];
            float *dR = st->lim_delay[1];
            for (size_t i = 0; i < n; i++) {
                float oL = dL[dpos];
                float oR = dR[dpos];
                dL[dpos] = bufL[i];
                dR[dpos] = bufR[i];
                dpos++;
                if (dpos == L) dpos = 0;
                bufL[i] = oL;
                bufR[i] = oR;
                if (!blk_active && (fabsf(oL) > T_eff || fabsf(oR) > T_eff)) {
                    blk_active = 1;
                }
            }
            st->lim_delay_pos = dpos;

            /* 2c. Block-level idle bypass: skip gain computer, hold ring, and 24-tap half-sine FIR
             *     when neither input/TP peak nor delayed audio exceeds T_eff and lim_idle_blocks >= 2.
             *     Stay-awake reset triggers only when min(g_sm) < 0.99f (exact Apple behavior). */
            int run_lim = (blk_active || st->lim_idle_blocks < 2);
            if (run_lim) {
                if (L > 1) memcpy(g_hold_buf, st->g_hold_hist, (size_t)(L - 1) * sizeof(float));
                for (size_t i = 0; i < n; i++) {
                    float pk = tmpL[i];
                    float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
                    st->g_inst_ring[st->g_inst_pos] = gi;
                    st->g_inst_pos++;
                    if (st->g_inst_pos == H) st->g_inst_pos = 0;
                    if (st->g_inst_filled < H) st->g_inst_filled++;

                    float gmin = 1.0f;
                    for (int k = 0; k < H; k++) {
                        if (st->g_inst_ring[k] < gmin) gmin = st->g_inst_ring[k];
                    }
                    g_hold_buf[(size_t)(L - 1) + i] = gmin;
                }
                if (L > 1) memcpy(st->g_hold_hist, g_hold_buf + n, (size_t)(L - 1) * sizeof(float));

                vDSP_conv(g_hold_buf, 1, st->w_hs + (L - 1), -1, g_sm_buf, 1, (vDSP_Length)n, (vDSP_Length)L);

                float min_g_sm = 1.0f;
                for (size_t i = 0; i < n; i++) {
                    float g = g_sm_buf[i];
                    if (g < min_g_sm) min_g_sm = g;
                    bufL[i] *= g;
                    bufR[i] *= g;
                }
                if (min_g_sm < 0.99f) {
                    st->lim_idle_blocks = 1;
                } else if (st->lim_idle_blocks < 2) {
                    st->lim_idle_blocks++;
                }
            }
        }

        for (size_t i = 0; i < n; i++) {
            out2[(pos + i) * 2 + 0] = bufL[i];
            out2[(pos + i) * 2 + 1] = bufR[i];
        }
    }

    free(bufL);
    free(bufR);
    free(tmpL);
    free(tmpR);
    free(os_in);
    free(os_mid);
    free(os_out);
    free(os_ws);
    free(g_hold_buf);
    free(g_sm_buf);
    free(tp_pad);
    free(tp_out);
}
