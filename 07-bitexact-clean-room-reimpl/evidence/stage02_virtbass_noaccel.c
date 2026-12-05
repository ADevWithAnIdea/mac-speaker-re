/*
 * Clean-room C kernel for 02_VirtBass (AUVirtualBass / subtype 'vben').
 *
 * Strictly derived via black-box probing (see probes/probe07_virtbass.py):
 *   - Stereo Dry High-Pass + Phase-Matching Allpass @ 48 kHz:
 *       vDSP_biquadm (float32, 2 ch): LR(p3) HP(fc) -> AP(p6)@fc -> AP(p5)@f_hi
 *       (0 ULP byte-exact across all block sizes bs = 1..512).
 *   - Mono Low-End & Harmonic Synthesis Subsystem (6:1 multirate 48 kHz <-> 8 kHz):
 *       mono = 0.5f * (L + R)
 *       -> LR(p3) LP(fc) @ 48 kHz (3-tier vectorized TDF-II LsmBiquad)
 *       -> Decimate by 6 (take samples where global_n % 6 == 0, persistent phase)
 *       -> Dry Low-End @ 8 kHz: AP(p6)@fc -> AP(p5)@f_hi (LsmBiquad) -> * blend_gain
 *       -> Wet Harmonics @ 8 kHz:
 *            [if ALC]: env_in = PeakHold2Stage(|y_8k|);
 *                      u = clamp(y_8k * (1.0f / max(env_in, 0.05f)), -1.2f, 1.2f)
 *            [else]:   u = y_8k
 *            -> NLD (type 3: 3.8f * vvtanhf(0.8f * u); type 1: |u|; type 0: max(u, 0))
 *            -> LR(p6) HP(fc) -> [polarity (-1)^oh6, z^-1 if odd oh6] -> Butt(p5) LP(f_hi)
 *            -> [if ALC]: env_out = PeakHold2Stage(|s_pre|);
 *                         s_g = s_pre * (env_in / max(env_out, 0.05f))
 *            -> Butt(p5) LP(f_hi) -> [z^-1 if odd oh5] -> * harm_gain
 *       -> Sum (dry_low_8k + wet_8k) -> Zero-stuff x6
 *       -> 7th-order Elliptic Anti-Imaging LPF (Rp=1 dB, Rs=100 dB, fp=2000 Hz @ 48 kHz,
 *          Antoniou 1993 [s3, s2, s1, s0] with 6*p0 gain folded into s3, 3-tier LsmBiquad)
 *       -> Add equally to both L and R stereo dry high-pass outputs.
 */


#include "vdsp_biquadm.h"
#include "apple_libm.h"
typedef cr_vDSP_biquadm_Setup vDSP_biquadm_Setup;
typedef size_t vDSP_Length;
#define vDSP_biquadm_CreateSetup(c, s, ch) cr_vDSP_biquadm_CreateSetup((c), (s), (ch))
#define vDSP_biquadm_DestroySetup(st) cr_vDSP_biquadm_DestroySetup((st))
#define vDSP_biquadm_ResetState(st) cr_vDSP_biquadm_ResetState((st))
#define vDSP_biquadm(st, i, is, o, os, n) cr_vDSP_biquadm((st), (i), (is), (o), (os), (n))
static inline void vvtanhf(float *out, const float *in, const int *n) { cr_vvtanhf(out, in, n); }

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#define MAX_SECTIONS 16

/* 3-tier vectorized TDF-II biquad (matching AudioDSP internal biquad kernel). */
typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8];
    float C1[8];
    float C2[8];
    float z1, z2;
} VbBiquad;

static void vb_biquad_init(VbBiquad *bq, float b0, float b1, float b2, float a1, float a2) {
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

static void vb_biquad_reset(VbBiquad *bq) {
    bq->z1 = 0.0f;
    bq->z2 = 0.0f;
}

static void vb_biquad_process(VbBiquad *bq, const float *x, float *y, size_t n) {
    const float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;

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

    while (i < n) {
        float xi = x[i];
        float out = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * out);
        y[i] = out;
        i++;
    }

    bq->z1 = z1;
    bq->z2 = z2;
}

typedef struct {
    int n_sec;
    VbBiquad sec[MAX_SECTIONS];
} VbCascade;

static void vb_cascade_init(VbCascade *c, const float *sos5, int n_sec) {
    c->n_sec = n_sec;
    for (int i = 0; i < n_sec; i++) {
        vb_biquad_init(&c->sec[i],
                       sos5[5 * i + 0], sos5[5 * i + 1], sos5[5 * i + 2],
                       sos5[5 * i + 3], sos5[5 * i + 4]);
    }
}

static void vb_cascade_reset(VbCascade *c) {
    for (int i = 0; i < c->n_sec; i++) {
        vb_biquad_reset(&c->sec[i]);
    }
}

/* Note: src and dst may NOT alias; scratch must hold at least n floats. */
static void vb_cascade_process(VbCascade *c, const float *src, float *dst, float *scratch, size_t n) {
    if (n == 0) return;
    if (c->n_sec == 0) {
        memcpy(dst, src, n * sizeof(float));
        return;
    }
    const float *cur_in = src;
    float *cur_out = (c->n_sec % 2 == 1) ? dst : scratch;
    for (int i = 0; i < c->n_sec; i++) {
        vb_biquad_process(&c->sec[i], cur_in, cur_out, n);
        cur_in = cur_out;
        cur_out = (cur_out == dst) ? scratch : dst;
    }
}

/* 2-stage peak-hold ALC envelope detector running @ 8 kHz (float32, FMA). */
typedef struct {
    float s1;
    float s2;
    int hold;
    int hold_samples;
    float b_att;
    float a_att;
    float b_rel;
    float a_rel;
    float hold_thresh;
} VbAlcEnv;

static void vb_alc_env_init(VbAlcEnv *e, float b_att, float b_rel, int hold_samples, float hold_thresh) {
    e->b_att = b_att;
    e->a_att = 1.0f - b_att;
    e->b_rel = b_rel;
    e->a_rel = 1.0f - b_rel;
    e->hold_samples = hold_samples;
    e->hold_thresh = hold_thresh;
    e->s1 = 0.001f;
    e->s2 = 0.001f;
    e->hold = hold_samples;
}

static void vb_alc_env_reset(VbAlcEnv *e) {
    e->s1 = 0.001f;
    e->s2 = 0.001f;
    e->hold = e->hold_samples;
}

static inline float vb_alc_env_step(VbAlcEnv *e, float x) {
    float ax = fabsf(x);
    float s1_old = e->s1;
    if (ax > e->s1) {
        e->s1 = fmaf(e->b_att, e->s1, e->a_att * ax);
        float b2 = (s1_old > e->s2) ? e->b_att : e->b_rel;
        float a2 = (s1_old > e->s2) ? e->a_att : e->a_rel;
        e->s2 = fmaf(b2, e->s2, a2 * e->s1);
        e->hold = e->hold_samples;
    } else {
        if (e->hold > 0) {
            if (ax > e->hold_thresh * e->s1) {
                e->hold = e->hold_samples;
            } else {
                e->hold--;
            }
        } else {
            e->s1 = fmaf(e->b_rel, e->s1, e->a_rel * ax);
        }
        e->s2 = fmaf(e->b_rel, e->s2, e->a_rel * e->s1);
    }
    return e->s2;
}

typedef struct {
    /* Control params */
    int alc;
    int monitor;
    int bypass;
    int nld_type;
    int odd_p6;
    int odd_p5;
    float lp_pol;
    float wet_pol;
    float harm_gain;
    float blend_gain;
    float in_gain;
    float out_gain;

    /* Stereo dry HP + AP @ 48 kHz via vDSP_biquadm */
    vDSP_biquadm_Setup dry_setup;
    int dry_n_sec;

    /* Mono cascades via 3-tier LsmBiquad */
    VbCascade lp_48k;
    VbCascade ap_8k;
    VbCascade wet_pre_8k;   /* LR(p6) HP + Butt(p5) LP (first half) */
    VbCascade wet_post_8k;  /* Butt(p5) LP (second half) */
    VbCascade ai_48k;       /* 7th-order Elliptic anti-imaging LPF */

    /* Persistent 1-sample delays at 8 kHz for odd orders + decimation phase */
    float z_pre_d1;
    float z_post_d1;
    int decim_phase;

    /* ALC detectors */
    VbAlcEnv env_in;
    VbAlcEnv env_out;

    /* Reusable scratch buffers */
    size_t cap_48k;
    float *buf_inL;
    float *buf_inR;
    float *buf_dryL;
    float *buf_dryR;
    float *buf_mono;
    float *buf_lp;
    float *buf_scr48;
    float *buf_up;
    float *buf_ai;

    size_t cap_8k;
    float *buf_y8;
    float *buf_dry8;
    float *buf_u8;
    float *buf_pre8;
    float *buf_sg8;
    float *buf_wet8;
    float *buf_env_in;
    float *buf_scr8;
} VirtBassState;

static int ensure_scratch(VirtBassState *st, size_t n48) {
    if (n48 > st->cap_48k) {
        size_t cap = n48 < 1024 ? 1024 : n48;
        free(st->buf_inL);   free(st->buf_inR);
        free(st->buf_dryL);  free(st->buf_dryR);
        free(st->buf_mono);  free(st->buf_lp);
        free(st->buf_scr48); free(st->buf_up);
        free(st->buf_ai);

        st->buf_inL   = (float *)malloc(cap * sizeof(float));
        st->buf_inR   = (float *)malloc(cap * sizeof(float));
        st->buf_dryL  = (float *)malloc(cap * sizeof(float));
        st->buf_dryR  = (float *)malloc(cap * sizeof(float));
        st->buf_mono  = (float *)malloc(cap * sizeof(float));
        st->buf_lp    = (float *)malloc(cap * sizeof(float));
        st->buf_scr48 = (float *)malloc(cap * sizeof(float));
        st->buf_up    = (float *)malloc(cap * sizeof(float));
        st->buf_ai    = (float *)malloc(cap * sizeof(float));
        st->cap_48k = cap;
    }
    size_t n8 = (n48 + 5) / 6 + 2;
    if (n8 > st->cap_8k) {
        size_t cap = n8 < 256 ? 256 : n8;
        free(st->buf_y8);     free(st->buf_dry8);
        free(st->buf_u8);     free(st->buf_pre8);
        free(st->buf_sg8);    free(st->buf_wet8);
        free(st->buf_env_in); free(st->buf_scr8);

        st->buf_y8     = (float *)malloc(cap * sizeof(float));
        st->buf_dry8   = (float *)malloc(cap * sizeof(float));
        st->buf_u8     = (float *)malloc(cap * sizeof(float));
        st->buf_pre8   = (float *)malloc(cap * sizeof(float));
        st->buf_sg8    = (float *)malloc(cap * sizeof(float));
        st->buf_wet8   = (float *)malloc(cap * sizeof(float));
        st->buf_env_in = (float *)malloc(cap * sizeof(float));
        st->buf_scr8   = (float *)malloc(cap * sizeof(float));
        st->cap_8k = cap;
    }
    return 0;
}

VirtBassState *virtbass_create(
    int alc, int monitor, int bypass, int nld_type,
    int odd_p6, int odd_p5,
    float lp_pol, float wet_pol,
    float harm_gain, float blend_gain, float in_gain, float out_gain,
    const double *dry_bqm_coeffs, int dry_n_sec,
    const float *lp48_sos, int lp48_n_sec,
    const float *ap8_sos, int ap8_n_sec,
    const float *wet_pre_sos, int wet_pre_n_sec,
    const float *wet_post_sos, int wet_post_n_sec,
    const float *ai48_sos, int ai48_n_sec,
    float b_att, float b_rel, int hold_samples, float hold_thresh
) {
    VirtBassState *st = (VirtBassState *)calloc(1, sizeof(VirtBassState));
    if (!st) return NULL;

    st->alc = alc;
    st->monitor = monitor;
    st->bypass = bypass;
    st->nld_type = nld_type;
    st->odd_p6 = odd_p6;
    st->odd_p5 = odd_p5;
    st->lp_pol = lp_pol;
    st->wet_pol = wet_pol;
    st->harm_gain = harm_gain;
    st->blend_gain = blend_gain;
    st->in_gain = in_gain;
    st->out_gain = out_gain;

    st->dry_n_sec = dry_n_sec;
    if (dry_n_sec > 0) {
        st->dry_setup = vDSP_biquadm_CreateSetup(dry_bqm_coeffs, (vDSP_Length)dry_n_sec, 2);
        if (!st->dry_setup) {
            free(st);
            return NULL;
        }
    }

    vb_cascade_init(&st->lp_48k, lp48_sos, lp48_n_sec);
    vb_cascade_init(&st->ap_8k, ap8_sos, ap8_n_sec);
    vb_cascade_init(&st->wet_pre_8k, wet_pre_sos, wet_pre_n_sec);
    vb_cascade_init(&st->wet_post_8k, wet_post_sos, wet_post_n_sec);
    vb_cascade_init(&st->ai_48k, ai48_sos, ai48_n_sec);

    vb_alc_env_init(&st->env_in, b_att, b_rel, hold_samples, hold_thresh);
    vb_alc_env_init(&st->env_out, b_att, b_rel, hold_samples, hold_thresh);

    st->z_pre_d1 = 0.0f;
    st->z_post_d1 = 0.0f;
    st->decim_phase = 0;

    return st;
}

void virtbass_reset(VirtBassState *st) {
    if (!st) return;
    if (st->dry_setup) {
        vDSP_biquadm_ResetState(st->dry_setup);
    }
    vb_cascade_reset(&st->lp_48k);
    vb_cascade_reset(&st->ap_8k);
    vb_cascade_reset(&st->wet_pre_8k);
    vb_cascade_reset(&st->wet_post_8k);
    vb_cascade_reset(&st->ai_48k);
    vb_alc_env_reset(&st->env_in);
    vb_alc_env_reset(&st->env_out);
    st->z_pre_d1 = 0.0f;
    st->z_post_d1 = 0.0f;
    st->decim_phase = 0;
}

void virtbass_destroy(VirtBassState *st) {
    if (!st) return;
    if (st->dry_setup) vDSP_biquadm_DestroySetup(st->dry_setup);
    free(st->buf_inL);   free(st->buf_inR);
    free(st->buf_dryL);  free(st->buf_dryR);
    free(st->buf_mono);  free(st->buf_lp);
    free(st->buf_scr48); free(st->buf_up);
    free(st->buf_ai);
    free(st->buf_y8);     free(st->buf_dry8);
    free(st->buf_u8);     free(st->buf_pre8);
    free(st->buf_sg8);    free(st->buf_wet8);
    free(st->buf_env_in); free(st->buf_scr8);
    free(st);
}

static void apply_nld_buf(int nld_type, const float *in, float *out, size_t n) {
    if (n == 0) return;
    if (nld_type == 0) {
        for (size_t k = 0; k < n; k++) out[k] = (in[k] > 0.0f) ? in[k] : 0.0f;
    } else if (nld_type == 1) {
        for (size_t k = 0; k < n; k++) out[k] = fabsf(in[k]);
    } else {
        /* NLD Type 3 (and default): 3.8f * vvtanhf(0.8f * u) via Accelerate vecLib */
        for (size_t k = 0; k < n; k++) out[k] = 0.8f * in[k];
        int ni = (int)n;
        vvtanhf(out, out, &ni);
        for (size_t k = 0; k < n; k++) out[k] = 3.8f * out[k];
    }
}

static void process_one_block(VirtBassState *st, const float *in_lr, float *out_lr, size_t n) {
    if (st->bypass || st->monitor == 0) {
        memcpy(out_lr, in_lr, 2 * n * sizeof(float));
        return;
    }

    ensure_scratch(st, n);

    float *inL  = st->buf_inL;
    float *inR  = st->buf_inR;
    float *mono = st->buf_mono;

    const int has_in_gain = (st->in_gain != 1.0f);
    const float ig = st->in_gain;
    for (size_t i = 0; i < n; i++) {
        float l = in_lr[2 * i + 0];
        float r = in_lr[2 * i + 1];
        if (has_in_gain) {
            l *= ig;
            r *= ig;
        }
        inL[i] = l;
        inR[i] = r;
        mono[i] = 0.5f * (l + r);
    }

    /* 1. Stereo Dry High-Pass + Phase-Matching Allpass @ 48 kHz */
    if (st->monitor == 1 && st->dry_setup) {
        const float *ins[2] = { inL, inR };
        float *outs[2] = { st->buf_dryL, st->buf_dryR };
        vDSP_biquadm(st->dry_setup, ins, 1, outs, 1, (vDSP_Length)n);
    }

    /* 2. Mono LR_LP(fc) @ 48 kHz */
    vb_cascade_process(&st->lp_48k, mono, st->buf_lp, st->buf_scr48, n);

    /* 3. Decimate by 6 with persistent phase */
    size_t n8 = 0;
    int ph = st->decim_phase;
    float lp_pol = st->lp_pol;
    for (size_t i = 0; i < n; i++) {
        if (ph == 0) {
            float v = st->buf_lp[i];
            st->buf_y8[n8++] = (lp_pol < 0.0f) ? -v : v;
        }
        ph++;
        if (ph == 6) ph = 0;
    }

    /* 4. 8 kHz Processing */
    if (n8 > 0) {
        if (st->monitor == 2) {
            /* Dry LP monitor tap: bypass AP_8k and Wet */
            memcpy(st->buf_wet8, st->buf_y8, n8 * sizeof(float));
        } else {
            /* 4a. Dry Low-End @ 8 kHz (needed for Monitor == 1) */
            if (st->monitor == 1) {
                vb_cascade_process(&st->ap_8k, st->buf_y8, st->buf_dry8, st->buf_scr8, n8);
            }

            /* 4b. Wet Harmonic Path @ 8 kHz */
            if (st->alc) {
                for (size_t k = 0; k < n8; k++) {
                    float y = st->buf_y8[k];
                    float ei = vb_alc_env_step(&st->env_in, y);
                    st->buf_env_in[k] = ei;
                    float denom = (ei > 0.05f) ? ei : 0.05f;
                    float u = y * (1.0f / denom);
                    if (u > 1.2f) u = 1.2f;
                    else if (u < -1.2f) u = -1.2f;
                    st->buf_u8[k] = u;
                }
                apply_nld_buf(st->nld_type, st->buf_u8, st->buf_u8, n8);
            } else {
                apply_nld_buf(st->nld_type, st->buf_y8, st->buf_u8, n8);
            }

            /* Wet Pre-ALC Filter: LR(p6) HP -> Butt(p5) LP (first half) */
            vb_cascade_process(&st->wet_pre_8k, st->buf_u8, st->buf_pre8, st->buf_scr8, n8);

            /* Polarity (-1)^oh6 and 1-sample delay if odd oh6 */
            float wp = st->wet_pol;
            if (st->odd_p6) {
                float prev = st->z_pre_d1;
                for (size_t k = 0; k < n8; k++) {
                    float cur = (wp < 0.0f) ? -st->buf_pre8[k] : st->buf_pre8[k];
                    st->buf_pre8[k] = prev;
                    prev = cur;
                }
                st->z_pre_d1 = prev;
            } else if (wp < 0.0f) {
                for (size_t k = 0; k < n8; k++) {
                    st->buf_pre8[k] = -st->buf_pre8[k];
                }
            }

            /* ALC Output Level Matching (between Butt(p5) LP #1 and #2) */
            if (st->alc) {
                for (size_t k = 0; k < n8; k++) {
                    float sp = st->buf_pre8[k];
                    float eo = vb_alc_env_step(&st->env_out, sp);
                    float denom = (eo > 0.05f) ? eo : 0.05f;
                    float gout = st->buf_env_in[k] / denom;
                    st->buf_sg8[k] = sp * gout;
                }
            } else {
                memcpy(st->buf_sg8, st->buf_pre8, n8 * sizeof(float));
            }

            /* Wet Post-ALC Filter: Butt(p5) LP (second half) */
            vb_cascade_process(&st->wet_post_8k, st->buf_sg8, st->buf_wet8, st->buf_scr8, n8);

            /* 1-sample delay if odd oh5 */
            if (st->odd_p5) {
                float prev = st->z_post_d1;
                for (size_t k = 0; k < n8; k++) {
                    float cur = st->buf_wet8[k];
                    st->buf_wet8[k] = prev;
                    prev = cur;
                }
                st->z_post_d1 = prev;
            }

            /* Apply Harmonic Gain & Blend Gain */
            const float hg = st->harm_gain;
            const float bg = st->blend_gain;
            if (st->monitor == 3) {
                if (hg != 1.0f) {
                    for (size_t k = 0; k < n8; k++) st->buf_wet8[k] *= hg;
                }
            } else {
                for (size_t k = 0; k < n8; k++) {
                    float d = (bg != 1.0f) ? (st->buf_dry8[k] * bg) : st->buf_dry8[k];
                    float w = (hg != 1.0f) ? (st->buf_wet8[k] * hg) : st->buf_wet8[k];
                    st->buf_wet8[k] = d + w;
                }
            }
        }
    }

    /* 5. Zero-stuff x6 at exact matching decimation phase (6.0x upsampling gain folded into H_AI s3) */
    size_t idx8 = 0;
    ph = st->decim_phase;
    for (size_t i = 0; i < n; i++) {
        if (ph == 0) {
            st->buf_up[i] = st->buf_wet8[idx8++];
        } else {
            st->buf_up[i] = 0.0f;
        }
        ph++;
        if (ph == 6) ph = 0;
    }
    st->decim_phase = ph;

    /* 6. 7th-order Elliptic Anti-Imaging LPF @ 48 kHz */
    vb_cascade_process(&st->ai_48k, st->buf_up, st->buf_ai, st->buf_scr48, n);

    /* 7. Recombine Stereo Output */
    const int has_out_gain = (st->out_gain != 1.0f);
    const float og = st->out_gain;
    if (st->monitor == 1) {
        for (size_t i = 0; i < n; i++) {
            float l = st->buf_dryL[i] + st->buf_ai[i];
            float r = st->buf_dryR[i] + st->buf_ai[i];
            if (has_out_gain) { l *= og; r *= og; }
            out_lr[2 * i + 0] = l;
            out_lr[2 * i + 1] = r;
        }
    } else {
        /* Monitor 2 or 3: mono on both L and R */
        for (size_t i = 0; i < n; i++) {
            float m = st->buf_ai[i];
            if (has_out_gain) m *= og;
            out_lr[2 * i + 0] = m;
            out_lr[2 * i + 1] = m;
        }
    }
}

void virtbass_process_interleaved(
    VirtBassState *st,
    const float *in_lr,
    float *out_lr,
    size_t n_frames,
    size_t block_size
) {
    if (!st || n_frames == 0) return;
    if (block_size == 0) block_size = n_frames;
    size_t pos = 0;
    while (pos < n_frames) {
        size_t chunk = n_frames - pos;
        if (chunk > block_size) chunk = block_size;
        process_one_block(st, in_lr + 2 * pos, out_lr + 2 * pos, chunk);
        pos += chunk;
    }
}
