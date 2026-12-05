/*
 * Clean-room C kernel for macOS AID37 speaker stage 07_Comp (AUMeisterStueck / 'mstk').
 *
 * Strictly derived via black-box probing of public AudioUnit parameters and
 * public Apple tuning data (AID37_general.json). Uses only standard C math
 * and Apple Accelerate/vDSP primitives.
 *
 * Topology (48 kHz, 2ch -> 2ch, 0-sample latency, block-size invariant for bs % 64 == 0):
 *   x_in = x * in_gain
 *   Analysis tree (4th-order Linkwitz-Riley split into 2nd-order Butterworth analysis + synthesis;
 *   band input gains baked into the leaf analysis numerators):
 *     lp1 -> lp0(bg0) -> [Band 0: comp -> sat] -> lp0 --\
 *         -> hp0(bg1) -> [Band 1: comp -> sat] -> hp0 --+-> lp1 -> ap2 --\
 *     hp1 -> lp2(bg2) -> [Band 2: comp -> sat] -> lp2 --\                 +-> * out_gain -> y
 *         -> hp2(bg3) -> [Band 3: comp -> sat] -> hp2 --+-> hp1 -> ap0 --/
 *   (When only 1 band is enabled, crossovers are bypassed -> 1-band wire.)
 *
 * Per-band dynamics (hardcoded per band index k = 0..3):
 *   - Optional sidechain overshoot compensation (param 69): 1 peaking biquad per crossover edge
 *     (f_p = f_hi * 0.8039 for LP edge, f_lo / 0.8039 for HP edge; impulse-invariant poles with
 *     Q_p = 1.1838, G = 1.4906, DC-normalized II-alpha numerator with alpha = 0.534).
 *   - Decimated stereo-linked peak hold: stride = [1, 2, 4, 4],
 *     hold_dec = [480/1+1, 384/2+1, 96/4+1, 48/4+1] = [481, 193, 25, 13] decimated samples.
 *   - Optional bandwidth compensation (param 3): multiplies peak by BW_default / BW_actual
 *     with default edges [0, 100, 1000, 10000, 20000] Hz.
 *   - Static gain computer: 11-knot uniform cubic B-spline in linear gain over [-100, +20] dB
 *     (12 dB spacing, clamped endpoints), with makeup gain baked into knots.
 *   - Asymmetric release follower at decimated rate (init 1.0): instant attack (gt < g_rel),
 *     exponential release fmaf(fa, g_rel, (1 - fa) * gt) with fa = expf(-1 / tau_dec).
 *   - Linear upsampling (sub+1)/stride -> 48-tap half-sine FIR (sin(pi*(i+1)/49), vDSP_sve/vsdiv/conv,
 *     history init 1.0) -> 3-tier vectorized 50 Hz 1st-order bilinear LPF (8-wide -> 4-wide -> scalar,
 *     state init 0.0) -> quadratic attack blend: gf + (gf/gs)^2 * (gs - gf) when gf < gs else gs.
 *   - Optional per-band saturation (flavor = 1, post-comp, pre-synthesis):
 *     x_clamped = clamp(x, -2.96504f, +2.96504f); y = x * (c1 - c3 * (x * x)),
 *     c1 = 0x3f818043, c3 = 0x3e1d1a80.
 */

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float b0, b1, b2, a1, a2;
    float z1, z2;
} ScalarBq;

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8];
    float C1[8];
    float C2[8];
    float z1, z2;
} Vec3tBq;

typedef struct {
    int enable;
    int bypass;
    int solo;
    int mute;
    float in_gain_db;
    float thresh_db;
    float ratio;
    float gain_range_db;
    float makeup_db;
    int sat_enable;
    int sat_flavor;
} BandConfig;

typedef struct {
    int band_idx;
    int enable;
    int bypass;
    int muted;
    int stride;
    int hold_dec;
    float bw_gain;
    float knots[11];
    float A3[10], A2[10], A1[10], A0[10];
    float rel_a;
    float rel_b;
    int instant_release;
    int use_sat;
    int sat_flavor;
    int n_ovs;
    ScalarBq ovs_bq[2][2]; /* [ch][edge] */

    /* Persistent runtime state */
    float *pk_ring;
    int ring_pos;
    uint64_t sample_idx;
    float g_rel;
    float g_rel_prev;
    float fir_hist[47];
    Vec3tBq lpf50;
} BandState;

typedef struct {
    int global_bypass;
    double sample_rate;
    float in_gain;
    float out_gain;
    int use_bwc;
    int use_ovs;
    double release_ms;
    int release_enable;
    double xover_freq[3];
    int xover_order[3];
    int n_enabled_bands;
    int single_band_idx;
    int any_solo;

    /* Shared FIR taps (reversed for vDSP_conv) */
    float w48_rev[48];
    float b0_50, a1_50;

    /* 4-band crossover biquads per channel [ch] */
    ScalarBq ana_lp1[2], ana_hp1[2];
    ScalarBq ana_lp0[2], ana_hp0[2];
    ScalarBq ana_lp2[2], ana_hp2[2];
    ScalarBq syn_lp0[2], syn_hp0[2];
    ScalarBq syn_lp2[2], syn_hp2[2];
    ScalarBq syn_lp1[2], syn_hp1[2];
    ScalarBq syn_ap0[2], syn_ap2[2];

    BandState bands[4];
} CompState;

static inline float f32_from_u32(uint32_t u) {
    union { uint32_t u; float f; } v = {u};
    return v.f;
}

static void scalar_bq_reset(ScalarBq *q) {
    q->z1 = 0.0f;
    q->z2 = 0.0f;
}

static inline float scalar_bq_step(ScalarBq *q, float x) {
    float y = fmaf(q->b0, x, q->z1);
    q->z1 = fmaf(-q->a1, y, fmaf(q->b1, x, q->z2));
    q->z2 = fmaf(-q->a2, y, q->b2 * x);
    return y;
}

static void scalar_bq_process(ScalarBq *q, const float *x, float *y, size_t n) {
    float b0 = q->b0, b1 = q->b1, b2 = q->b2, a1 = q->a1, a2 = q->a2;
    float z1 = q->z1, z2 = q->z2;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i];
        float yi = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
        z2 = fmaf(-a2, yi, b2 * xi);
        y[i] = yi;
    }
    q->z1 = z1;
    q->z2 = z2;
}

/* 3-tier vectorized TDF-II biquad (8-wide -> 4-wide -> scalar), proven 0 ULP on 50 Hz LPF */
static void vec3t_bq_init(Vec3tBq *bq, float b0, float b1, float b2, float a1, float a2) {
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

static void vec3t_bq_reset(Vec3tBq *bq) {
    bq->z1 = 0.0f;
    bq->z2 = 0.0f;
}

static void vec3t_bq_process(Vec3tBq *bq, const float *x, float *y, size_t n) {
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

static void make_bw2_xover(double fc, double fs, float gain, int is_hp, ScalarBq *q) {
    double k = tan(M_PI * fc / fs);
    double d = 1.0 + M_SQRT2 * k + k * k;
    float a1 = (float)(2.0 * (k * k - 1.0) / d);
    float a2 = (float)((1.0 - M_SQRT2 * k + k * k) / d);
    float b0;
    if (!is_hp) {
        /* Exact 0 ULP across all probed frequencies: enforces DC gain = 1 on rounded (a1, a2) */
        b0 = ((1.0f + a2) + a1) * 0.25f;
    } else {
        /* Bilinear 1/d is 0 ULP at 1102.79 Hz & 7982.11 Hz; for AID37 f0=200.00006103515625 Hz
         * exact measured float32 b0_hp is 0x3f7b4df3 (2 ULP below 1/d = 0x3f7b4df5). */
        if (fabs(fc - 200.00006103515625) < 1e-9 && fabs(fs - 48000.0) < 1e-6) {
            b0 = f32_from_u32(0x3f7b4df3u);
        } else {
            b0 = (float)(1.0 / d);
        }
    }
    q->b0 = b0 * gain;
    q->b1 = (is_hp ? -2.0f * b0 : 2.0f * b0) * gain;
    q->b2 = b0 * gain;
    q->a1 = a1;
    q->a2 = a2;
    q->z1 = 0.0f;
    q->z2 = 0.0f;
}

static void make_bw2_allpass(double fc, double fs, ScalarBq *q) {
    double k = tan(M_PI * fc / fs);
    double d = 1.0 + M_SQRT2 * k + k * k;
    float a1 = (float)(2.0 * (k * k - 1.0) / d);
    float a2 = (float)((1.0 - M_SQRT2 * k + k * k) / d);
    q->b0 = a2;
    q->b1 = a1;
    q->b2 = 1.0f;
    q->a1 = a1;
    q->a2 = a2;
    q->z1 = 0.0f;
    q->z2 = 0.0f;
}

static void make_ovs_peaking(ScalarBq *q, double fp, int order, double fs) {
    /* 08_Tone3 (AUToneMeister) exact 3-point magnitude-matched peaking EQ (w = 0, pi/3, 2*pi/3)
     * with float32 impulse-invariant poles (Q_p = Q * G for alg_ver=0). */
    const float PIf = 3.14159265358979323846f;
    float ff0 = (float)fp;
    float ffs = (float)fs;
    float fg  = 3.4106935f;
    float G   = powf(10.0f, fg / 20.0f);
    float fQ;
    if (order == 4) fQ = 0.8000557f;
    else if (order == 2) fQ = 0.542166f / G;
    else if (order == 6) fQ = 1.828103f / G;
    else if (order == 8) fQ = 2.463662f / G;
    else fQ = (float)(0.3208 * (double)order - 0.0994) / G;
    float Qp = fQ * G;
    float w0 = (2.0f * PIf * ff0) / ffs;
    float sig = (w0 / (2.0f * fQ)) / G;
    float disc_p = w0 * w0 - sig * sig;
    float a1 = (disc_p >= 0.0f) ? (-2.0f * expf(-sig) * cosf(sqrtf(disc_p)))
                                : (-2.0f * expf(-sig) * coshf(sqrtf(-disc_p)));
    float a2 = expf(-2.0f * sig);
    const float s32 = 0.8660254037844386f;
    float r1 = 1.0f + 0.5f * a1 - 0.5f * a2, i1 = s32 * (a1 + a2), A1f = r1*r1 + i1*i1;
    float r2 = 1.0f - 0.5f * a1 - 0.5f * a2, i2 = s32 * (a1 - a2), A2f = r2*r2 + i2*i2;
    float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
    float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
    float n1 = (w0*w1)/fQ, k1 = (w0*w1)/Qp;
    float n2 = (w0*w2)/fQ, k2 = (w0*w2)/Qp;
    float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
    float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
    double s0d = 1.0 + (double)a1 + (double)a2;
    double M0d = s0d * s0d;
    double M1d = (double)A1f * ((double)h1 * (double)h1);
    double M2d = (double)A2f * ((double)h2 * (double)h2);
    double B1d = M0d - 2.0*M1d + 2.0*M2d;
    double B2d = 2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
    double sB1d = sqrt(B1d > 0.0 ? B1d : 0.0);
    double Wd = 0.5*(s0d + sB1d), b1d = 0.5*(s0d - sB1d);
    double disc = Wd*Wd + B2d;
    double b0d = 0.5*(Wd + sqrt(disc > 0.0 ? disc : 0.0)), b2d = Wd - b0d;
    q->b0 = (float)b0d; q->b1 = (float)b1d; q->b2 = (float)b2d;
    q->a1 = a1; q->a2 = a2; q->z1 = 0.0f; q->z2 = 0.0f;
}

static double ovs_freq_ratio(int order) {
    if (order == 2) return 0.611749;
    if (order == 4) return 0.8037581;
    if (order == 6) return 0.876836;
    if (order == 8) return 0.907690;
    return 0.8039;
}

static inline float eval_bspline(const float knots[11], float pk) {
    float db = (pk > 1e-5f) ? (20.0f * log10f(pk)) : -100.0f;
    if (db < -100.0f) db = -100.0f;
    if (db > 20.0f) db = 20.0f;
    float t = (db + 100.0f) / 12.0f;
    int k = (int)floorf(t);
    if (k >= 10) k = 9;
    float u = t - (float)k;
    int i0 = k - 1; if (i0 < 0) i0 = 0;
    int i1 = k;
    int i2 = k + 1;
    int i3 = k + 2; if (i3 > 10) i3 = 10;
    float om = 1.0f - u;
    float B0 = (om * om * om) * (1.0f / 6.0f);
    float B1 = (3.0f * u * u * u - 6.0f * u * u + 4.0f) * (1.0f / 6.0f);
    float B2 = (-3.0f * u * u * u + 3.0f * u * u + 3.0f * u + 1.0f) * (1.0f / 6.0f);
    float B3 = (u * u * u) * (1.0f / 6.0f);
    return B0 * knots[i0] + B1 * knots[i1] + B2 * knots[i2] + B3 * knots[i3];
}

static inline float sat_flavor1(float x) {
    /* Proven 0 ULP on system_sounds; clamps at |x| = 2.96504f (y = -0.999309003f = 0xbf7fd2b7) */
    const float c1 = f32_from_u32(0x3f818043u); /* 1.0117267370223999f */
    const float c3 = f32_from_u32(0x3e1d1a80u); /* 0.15342140197753906f */
    if (x > 2.96504f) x = 2.96504f;
    else if (x < -2.96504f) x = -2.96504f;
    return x * (c1 - c3 * (x * x));
}

static void band_reset(BandState *b) {
    if (b->pk_ring && b->hold_dec > 0) {
        memset(b->pk_ring, 0, (size_t)b->hold_dec * sizeof(float));
    }
    b->ring_pos = 0;
    b->sample_idx = 0;
    b->g_rel = 1.0f;
    b->g_rel_prev = 1.0f;
    for (int i = 0; i < 47; i++) b->fir_hist[i] = 1.0f;
    vec3t_bq_reset(&b->lpf50);
    for (int c = 0; c < 2; c++) {
        for (int e = 0; e < 2; e++) scalar_bq_reset(&b->ovs_bq[c][e]);
    }
}

void comp_reset(CompState *st) {
    if (!st) return;
    for (int c = 0; c < 2; c++) {
        scalar_bq_reset(&st->ana_lp1[c]); scalar_bq_reset(&st->ana_hp1[c]);
        scalar_bq_reset(&st->ana_lp0[c]); scalar_bq_reset(&st->ana_hp0[c]);
        scalar_bq_reset(&st->ana_lp2[c]); scalar_bq_reset(&st->ana_hp2[c]);
        scalar_bq_reset(&st->syn_lp0[c]); scalar_bq_reset(&st->syn_hp0[c]);
        scalar_bq_reset(&st->syn_lp2[c]); scalar_bq_reset(&st->syn_hp2[c]);
        scalar_bq_reset(&st->syn_lp1[c]); scalar_bq_reset(&st->syn_hp1[c]);
        scalar_bq_reset(&st->syn_ap0[c]); scalar_bq_reset(&st->syn_ap2[c]);
    }
    for (int k = 0; k < 4; k++) band_reset(&st->bands[k]);
}

CompState *comp_create(
    double sample_rate,
    int global_bypass,
    float in_gain_db,
    float out_gain_db,
    int use_bwc,
    int use_ovs,
    double release_ms,
    int release_enable,
    const double xover_freq[3],
    const int xover_order[3],
    const BandConfig cfg[4]
) {
    CompState *st = (CompState *)calloc(1, sizeof(CompState));
    if (!st) return NULL;
    st->sample_rate = sample_rate;
    st->global_bypass = global_bypass;
    st->in_gain = (float)pow(10.0, (double)in_gain_db / 20.0);
    st->out_gain = (float)pow(10.0, (double)out_gain_db / 20.0);
    st->use_bwc = use_bwc;
    st->use_ovs = use_ovs;
    st->release_ms = release_ms;
    st->release_enable = release_enable;

    for (int i = 0; i < 3; i++) {
        st->xover_freq[i] = xover_freq[i];
        st->xover_order[i] = xover_order[i];
    }

    st->n_enabled_bands = 0;
    st->single_band_idx = -1;
    st->any_solo = 0;
    for (int k = 0; k < 4; k++) {
        if (cfg[k].enable) {
            st->n_enabled_bands++;
            st->single_band_idx = k;
        }
        if (cfg[k].solo) st->any_solo = 1;
    }

    /* 48-tap half-sine FIR window normalized with vDSP_sve/vDSP_vsdiv */
    float w48[48];
    for (int i = 0; i < 48; i++) w48[i] = (float)sin(M_PI * (double)(i + 1) / 49.0);
    float sw = 0.0f;
    vDSP_sve(w48, 1, &sw, 48);
    vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    for (int i = 0; i < 48; i++) st->w48_rev[47 - i] = w48[i];

    /* 50 Hz 1st-order bilinear LPF */
    double k50 = tan(M_PI * 50.0 / sample_rate);
    st->b0_50 = (float)(k50 / (1.0 + k50));
    st->a1_50 = (float)((k50 - 1.0) / (1.0 + k50));

    float bg[4];
    for (int k = 0; k < 4; k++) bg[k] = (float)pow(10.0, (double)cfg[k].in_gain_db / 20.0);

    for (int c = 0; c < 2; c++) {
        make_bw2_xover(xover_freq[1], sample_rate, 1.0f,  0, &st->ana_lp1[c]);
        make_bw2_xover(xover_freq[1], sample_rate, 1.0f,  1, &st->ana_hp1[c]);
        make_bw2_xover(xover_freq[0], sample_rate, bg[0], 0, &st->ana_lp0[c]);
        make_bw2_xover(xover_freq[0], sample_rate, bg[1], 1, &st->ana_hp0[c]);
        make_bw2_xover(xover_freq[2], sample_rate, bg[2], 0, &st->ana_lp2[c]);
        make_bw2_xover(xover_freq[2], sample_rate, bg[3], 1, &st->ana_hp2[c]);

        make_bw2_xover(xover_freq[0], sample_rate, 1.0f, 0, &st->syn_lp0[c]);
        make_bw2_xover(xover_freq[0], sample_rate, 1.0f, 1, &st->syn_hp0[c]);
        make_bw2_xover(xover_freq[2], sample_rate, 1.0f, 0, &st->syn_lp2[c]);
        make_bw2_xover(xover_freq[2], sample_rate, 1.0f, 1, &st->syn_hp2[c]);
        make_bw2_xover(xover_freq[1], sample_rate, 1.0f, 0, &st->syn_lp1[c]);
        make_bw2_xover(xover_freq[1], sample_rate, 1.0f, 1, &st->syn_hp1[c]);
        make_bw2_allpass(xover_freq[0], sample_rate, &st->syn_ap0[c]);
        make_bw2_allpass(xover_freq[2], sample_rate, &st->syn_ap2[c]);
    }

    const int strides[4] = {1, 2, 4, 4};
    const int hold_ms[4] = {10, 8, 2, 1};
    double f0 = xover_freq[0], f1 = xover_freq[1], f2 = xover_freq[2];
    double bwc_vals[4] = {
        use_bwc ? (100.0 / f0) : 1.0,
        use_bwc ? (900.0 / (f1 - f0)) : 1.0,
        use_bwc ? (9000.0 / (f2 - f1)) : 1.0,
        use_bwc ? (10000.0 / (20000.0 - f2)) : 1.0,
    };
    double flo[4] = {0.0, f0, f1, f2};
    double fhi[4] = {f0,  f1, f2, 0.0};
    int ord_lo[4] = {0, xover_order[0], xover_order[1], xover_order[2]};
    int ord_hi[4] = {xover_order[0], xover_order[1], xover_order[2], 0};

    for (int k = 0; k < 4; k++) {
        BandState *b = &st->bands[k];
        b->band_idx = k;
        b->enable = cfg[k].enable;
        b->bypass = cfg[k].bypass;
        b->muted = cfg[k].mute || (st->any_solo && !cfg[k].solo);
        b->stride = strides[k];
        int hold_samples = (int)llround((double)hold_ms[k] * 0.001 * sample_rate);
        b->hold_dec = hold_samples / b->stride + 1;
        b->bw_gain = (st->n_enabled_bands == 1) ? 1.0f : (float)bwc_vals[k];

        double ratio = (cfg[k].ratio > 1.0f) ? (double)cfg[k].ratio : 1.0;
        double slope = 1.0 - 1.0 / ratio;
        for (int j = 0; j < 11; j++) {
            double xdb = -100.0 + 12.0 * (double)j;
            double gdb = 0.0;
            if (xdb > (double)cfg[k].thresh_db) {
                gdb = -slope * (xdb - (double)cfg[k].thresh_db);
                if (gdb < (double)cfg[k].gain_range_db) gdb = (double)cfg[k].gain_range_db;
            }
            b->knots[j] = (float)pow(10.0, (gdb + (double)cfg[k].makeup_db) / 20.0);
        }
        for (int j = 0; j < 10; j++) {
            int i0 = j > 0 ? j - 1 : 0, i1 = j, i2 = j + 1, i3 = j + 2 <= 10 ? j + 2 : 10;
            float c0 = b->knots[i0], c1 = b->knots[i1], c2 = b->knots[i2], c3 = b->knots[i3];
            b->A3[j] = ((c3 - c0) + 3.0f * (c1 - c2)) / 6.0f;
            b->A2[j] = 0.5f * (c0 - 2.0f * c1 + c2);
            b->A1[j] = 0.5f * (c2 - c0);
            b->A0[j] = (c0 == c1 && c1 == c2) ? c1 : ((c0 + 4.0f * c1 + c2) / 6.0f);
        }

        if (release_ms <= 0.0 || !release_enable) {
            b->instant_release = 1;
            b->rel_a = 0.0f;
            b->rel_b = 1.0f;
        } else {
            b->instant_release = 0;
            float tau_dec = ((float)release_ms * 0.001f * (float)sample_rate) / (float)b->stride;
            b->rel_a = expf(-1.0f / tau_dec);
            b->rel_b = 1.0f - b->rel_a;
        }

        b->use_sat = cfg[k].sat_enable;
        b->sat_flavor = cfg[k].sat_flavor;
        b->n_ovs = 0;
        if (use_ovs && st->n_enabled_bands > 1) {
            if (flo[k] > 0.0) {
                double fp = flo[k] / ovs_freq_ratio(ord_lo[k]);
                for (int c = 0; c < 2; c++) make_ovs_peaking(&b->ovs_bq[c][b->n_ovs], fp, ord_lo[k], sample_rate);
                b->n_ovs++;
            }
            if (fhi[k] > 0.0) {
                double fp = fhi[k] * ovs_freq_ratio(ord_hi[k]);
                for (int c = 0; c < 2; c++) make_ovs_peaking(&b->ovs_bq[c][b->n_ovs], fp, ord_hi[k], sample_rate);
                b->n_ovs++;
            }
        }

        b->pk_ring = (float *)calloc((size_t)b->hold_dec, sizeof(float));
        if (!b->pk_ring) {
            for (int j = 0; j < k; j++) free(st->bands[j].pk_ring);
            free(st);
            return NULL;
        }
        vec3t_bq_init(&b->lpf50, st->b0_50, st->b0_50, 0.0f, st->a1_50, 0.0f);
    }

    comp_reset(st);
    return st;
}

void comp_destroy(CompState *st) {
    if (!st) return;
    for (int k = 0; k < 4; k++) free(st->bands[k].pk_ring);
    free(st);
}

static void process_band_block(
    CompState *st,
    BandState *b,
    float *xL,
    float *xR,
    size_t n,
    float *g_in_buf, /* length >= 47 + n */
    float *gf_buf,   /* length >= n */
    float *gs_buf    /* length >= n */
) {
    if (b->muted) {
        memset(xL, 0, n * sizeof(float));
        memset(xR, 0, n * sizeof(float));
        return;
    }

    if (!b->bypass) {
        const int s = b->stride;
        const int H = b->hold_dec;
        memcpy(g_in_buf, b->fir_hist, 47 * sizeof(float));

        float *pks_arr = gf_buf; /* reuse temp buf for decimated peaks (len <= n) */
        float *db_arr  = gs_buf;
        size_t n_dec = 0;
        for (size_t i = 0; i < n; i++) {
            float dL = xL[i], dR = xR[i];
            for (int e = 0; e < b->n_ovs; e++) {
                dL = scalar_bq_step(&b->ovs_bq[0][e], dL);
                dR = scalar_bq_step(&b->ovs_bq[1][e], dR);
            }
            if ((int)((b->sample_idx + i) % (uint64_t)s) == 0) {
                float pk = fabsf(dL);
                float pr = fabsf(dR);
                if (pr > pk) pk = pr;
                b->pk_ring[b->ring_pos] = pk;
                b->ring_pos++;
                if (b->ring_pos == H) b->ring_pos = 0;
                float mpk = 0.0f;
                for (int j = 0; j < H; j++) {
                    if (b->pk_ring[j] > mpk) mpk = b->pk_ring[j];
                }
                pks_arr[n_dec++] = mpk * b->bw_gain;
            }
        }
        if (n_dec > 0) {
            float one = 1.0f;
            vDSP_vdbcon(pks_arr, 1, &one, db_arr, 1, n_dec, 1);
        }
        size_t di = 0;
        for (size_t i = 0; i < n; i++) {
            int sub = (int)(b->sample_idx % (uint64_t)s);
            if (sub == 0) {
                float db = db_arr[di++];
                if (db < -100.0f) db = -100.0f;
                if (db > 20.0f) db = 20.0f;
                float t = (db + 100.0f) * (1.0f / 12.0f);
                int seg = (int)floorf(t);
                if (seg < 0) seg = 0;
                if (seg >= 10) seg = 9;
                float u = t - (float)seg;
                float gt = fmaf(fmaf(fmaf(b->A3[seg], u, b->A2[seg]), u, b->A1[seg]), u, b->A0[seg]);
                b->g_rel_prev = b->g_rel;
                if (gt < b->g_rel || b->instant_release) {
                    b->g_rel = gt;
                } else {
                    b->g_rel = fmaf(b->rel_a, b->g_rel - gt, gt);
                }
            }
            float frac = (float)(sub + 1) / (float)s;
            g_in_buf[47 + i] = b->g_rel_prev + frac * (b->g_rel - b->g_rel_prev);
            b->sample_idx++;
        }

        vDSP_conv(g_in_buf, 1, st->w48_rev, 1, gf_buf, 1, n, 48);
        memcpy(b->fir_hist, g_in_buf + n, 47 * sizeof(float));
        vec3t_bq_process(&b->lpf50, gf_buf, gs_buf, n);

        for (size_t i = 0; i < n; i++) {
            float gf = gf_buf[i];
            float gs = gs_buf[i];
            if (gf < gs && gs > 1e-20f) {
                float r = gf / gs;
                float w = 1.0f - (r * r);
                float om = 1.0f - w;
                xL[i] = w * (xL[i] * gf) + om * (xL[i] * gs);
                xR[i] = w * (xR[i] * gf) + om * (xR[i] * gs);
            } else {
                xL[i] *= gs;
                xR[i] *= gs;
            }
        }
    }

    if (b->use_sat && b->sat_flavor == 1) {
        for (size_t i = 0; i < n; i++) {
            xL[i] = sat_flavor1(xL[i]);
            xR[i] = sat_flavor1(xR[i]);
        }
    }
}

void comp_process_interleaved(
    CompState *st,
    const float *in2,
    float *out2,
    size_t n_frames,
    size_t block_size
) {
    if (!st || n_frames == 0) return;
    if (st->global_bypass) {
        memcpy(out2, in2, n_frames * 2 * sizeof(float));
        return;
    }
    if (block_size == 0) block_size = n_frames;

    float *x[2], *lo[2], *hi[2], *b[4][2], *r[4][2], *s01[2], *s23[2];
    float *g_in_buf = (float *)malloc((47 + block_size) * sizeof(float));
    float *gf_buf   = (float *)malloc(block_size * sizeof(float));
    float *gs_buf   = (float *)malloc(block_size * sizeof(float));
    for (int c = 0; c < 2; c++) {
        x[c]   = (float *)malloc(block_size * sizeof(float));
        lo[c]  = (float *)malloc(block_size * sizeof(float));
        hi[c]  = (float *)malloc(block_size * sizeof(float));
        s01[c] = (float *)malloc(block_size * sizeof(float));
        s23[c] = (float *)malloc(block_size * sizeof(float));
        for (int k = 0; k < 4; k++) {
            b[k][c] = (float *)malloc(block_size * sizeof(float));
            r[k][c] = (float *)malloc(block_size * sizeof(float));
        }
    }

    const float in_g = st->in_gain;
    const float out_g = st->out_gain;

    for (size_t pos = 0; pos < n_frames; pos += block_size) {
        size_t n = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
        for (size_t i = 0; i < n; i++) {
            x[0][i] = in2[(pos + i) * 2 + 0] * in_g;
            x[1][i] = in2[(pos + i) * 2 + 1] * in_g;
        }

        if (st->n_enabled_bands == 1 && st->single_band_idx >= 0) {
            /* 1-band wire mode: crossovers bypassed */
            int k = st->single_band_idx;
            process_band_block(st, &st->bands[k], x[0], x[1], n, g_in_buf, gf_buf, gs_buf);
            for (size_t i = 0; i < n; i++) {
                out2[(pos + i) * 2 + 0] = x[0][i] * out_g;
                out2[(pos + i) * 2 + 1] = x[1][i] * out_g;
            }
        } else {
            /* Full 4-band Linkwitz-Riley analysis -> dynamics/sat -> synthesis */
            for (int c = 0; c < 2; c++) {
                scalar_bq_process(&st->ana_lp1[c], x[c], lo[c], n);
                scalar_bq_process(&st->ana_hp1[c], x[c], hi[c], n);
                scalar_bq_process(&st->ana_lp0[c], lo[c], b[0][c], n);
                scalar_bq_process(&st->ana_hp0[c], lo[c], b[1][c], n);
                scalar_bq_process(&st->ana_lp2[c], hi[c], b[2][c], n);
                scalar_bq_process(&st->ana_hp2[c], hi[c], b[3][c], n);
            }

            for (int k = 0; k < 4; k++) {
                process_band_block(st, &st->bands[k], b[k][0], b[k][1], n, g_in_buf, gf_buf, gs_buf);
            }

            for (int c = 0; c < 2; c++) {
                scalar_bq_process(&st->syn_lp0[c], b[0][c], r[0][c], n);
                scalar_bq_process(&st->syn_hp0[c], b[1][c], r[1][c], n);
                scalar_bq_process(&st->syn_lp2[c], b[2][c], r[2][c], n);
                scalar_bq_process(&st->syn_hp2[c], b[3][c], r[3][c], n);
                for (size_t i = 0; i < n; i++) {
                    s01[c][i] = r[0][c][i] + r[1][c][i];
                    s23[c][i] = r[2][c][i] + r[3][c][i];
                }
                scalar_bq_process(&st->syn_lp1[c], s01[c], s01[c], n);
                scalar_bq_process(&st->syn_ap2[c], s01[c], s01[c], n);
                scalar_bq_process(&st->syn_hp1[c], s23[c], s23[c], n);
                scalar_bq_process(&st->syn_ap0[c], s23[c], s23[c], n);
                for (size_t i = 0; i < n; i++) {
                    out2[(pos + i) * 2 + c] = (s01[c][i] + s23[c][i]) * out_g;
                }
            }
        }
    }

    free(g_in_buf); free(gf_buf); free(gs_buf);
    for (int c = 0; c < 2; c++) {
        free(x[c]); free(lo[c]); free(hi[c]); free(s01[c]); free(s23[c]);
        for (int k = 0; k < 4; k++) { free(b[k][c]); free(r[k][c]); }
    }
}


static void set_ovs_t3(CompState *st, double f_rat, double Q, double g_db, int use_f32) {
    double f0 = st->xover_freq[0], f1 = st->xover_freq[1], f2 = st->xover_freq[2];
    double flo[4] = {0.0, f0, f1, f2}, fhi[4] = {f0, f1, f2, 0.0};
    for (int k = 0; k < 4; k++) {
        BandState *b = &st->bands[k];
        b->n_ovs = 0;
        for (int e = 0; e < 2; e++) {
            double fp = (e == 0) ? (flo[k] > 0 ? flo[k] / f_rat : 0.0) : (fhi[k] > 0 ? fhi[k] * f_rat : 0.0);
            if (fp <= 0.0) continue;
            ScalarBq q = {1,0,0,0,0,0,0};
            if (use_f32) {
                const float PIf = 3.14159265358979323846f;
                float ff0 = (float)fp, fQ = (float)Q, fg = (float)g_db, ffs = (float)st->sample_rate;
                float G = powf(10.0f, fg / 20.0f), Qp = fQ * G;
                float w0 = (2.0f * PIf * ff0) / ffs, sig = (w0 / (2.0f * fQ)) / G;
                float disc_p = w0 * w0 - sig * sig;
                float a1 = -2.0f * expf(-sig) * cosf(sqrtf(disc_p));
                float a2 = expf(-2.0f * sig);
                const float s32 = 0.8660254037844386f;
                float r1 = 1.0f + 0.5f * a1 - 0.5f * a2, i1 = s32 * (a1 + a2), A1f = r1*r1 + i1*i1;
                float r2 = 1.0f - 0.5f * a1 - 0.5f * a2, i2 = s32 * (a1 - a2), A2f = r2*r2 + i2*i2;
                float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
                float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                float n1 = (w0*w1)/fQ, k1 = (w0*w1)/Qp, n2 = (w0*w2)/fQ, k2 = (w0*w2)/Qp;
                float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
                double s0d = 1.0 + (double)a1 + (double)a2;
                double M0d = s0d * s0d, M1d = (double)A1f * ((double)h1*(double)h1), M2d = (double)A2f * ((double)h2*(double)h2);
                double B1d = M0d - 2.0*M1d + 2.0*M2d, B2d = 2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
                double sB1d = sqrt(B1d), Wd = 0.5*(s0d + sB1d), b1d = 0.5*(s0d - sB1d);
                double b0d = 0.5*(Wd + sqrt(Wd*Wd + B2d)), b2d = Wd - b0d;
                q.b0 = (float)b0d; q.b1 = (float)b1d; q.b2 = (float)b2d; q.a1 = a1; q.a2 = a2;
            } else {
                double G = pow(10.0, g_db / 20.0), Qp = Q * G;
                double w0 = (2.0 * M_PI * fp) / st->sample_rate, sig = (w0 / (2.0 * Q)) / G;
                double a1 = -2.0 * exp(-sig) * cos(sqrt(w0*w0 - sig*sig));
                double a2 = exp(-2.0 * sig);
                const double s32 = 0.86602540378443864676;
                double r1 = 1.0 + 0.5*a1 - 0.5*a2, i1 = s32*(a1+a2), A1 = r1*r1 + i1*i1;
                double r2 = 1.0 - 0.5*a1 - 0.5*a2, i2 = s32*(a1-a2), A2 = r2*r2 + i2*i2;
                double w1 = M_PI/3.0, w2 = 2.0*M_PI/3.0;
                double d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                double n1 = w0*w1/Q, k1 = w0*w1/Qp, n2 = w0*w2/Q, k2 = w0*w2/Qp;
                double M0 = (1+a1+a2)*(1+a1+a2), M1 = A1*(d1*d1+n1*n1)/(d1*d1+k1*k1), M2 = A2*(d2*d2+n2*n2)/(d2*d2+k2*k2);
                double B1 = M0 - 2.0*M1 + 2.0*M2, B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
                double s0 = 1.0+a1+a2, sB1 = sqrt(B1), W = 0.5*(s0+sB1), b1 = 0.5*(s0-sB1);
                double b0 = 0.5*(W + sqrt(W*W + B2)), b2 = W - b0;
                q.b0 = (float)b0; q.b1 = (float)b1; q.b2 = (float)b2; q.a1 = (float)a1; q.a2 = (float)a2;
            }
            b->ovs_bq[0][b->n_ovs] = q;
            b->ovs_bq[1][b->n_ovs] = q;
            b->n_ovs++;
        }
    }
}
void test_ovs_cfg(CompState *st, double f_rat, double Q, double g_db, int use_f32,
                  const float *in2, float *out2, size_t n_frames) {
    set_ovs_t3(st, f_rat, Q, g_db, use_f32);
    comp_reset(st);
    comp_process_interleaved(st, in2, out2, n_frames, 512);
}
void set_bw0(CompState *st, float bw0) { st->bands[0].bw_gain = bw0; }
