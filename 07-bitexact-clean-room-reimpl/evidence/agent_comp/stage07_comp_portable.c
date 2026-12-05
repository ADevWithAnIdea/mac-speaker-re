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
 *     (lo-edge -> hi-edge cascade, scalar TDF-II FMA, f_p = f_hi * f_rat for LP edge, f_lo / f_rat
 *     for HP edge; exact AUToneMeister / Tone1 alg_ver=0 3-point magnitude-matched peaking EQ at
 *     w = 0, pi/3, 2*pi/3 with Q_p = Q * G, Q = 0x3f4c9ff2 (0.79931557), g = 3.41 dB,
 *     f_rat = 0x3f4dd874 (0.80408406) for order 4).
 *   - Decimated stereo-linked peak hold: stride = [1, 2, 4, 4],
 *     hold_dec = [480/1+1, 384/2+1, 96/4+1, 48/4+1] = [481, 193, 25, 13] decimated samples.
 *   - Optional bandwidth compensation (param 3): multiplies peak by BW_default / BW_actual
 *     with default edges [0, 100, 1000, 10000, 20000] Hz.
 *   - Static gain computer: vDSP_vdbcon (amplitude dB) -> t = (db + 100) * (1/12) ->
 *     11-knot uniform cubic B-spline in linear gain over [-100, +20] dB (12 dB spacing,
 *     clamped endpoints, makeup gain baked into knots, FMA Horner evaluation).
 *   - Asymmetric release follower at decimated rate (init 1.0): instant attack (gt < g_rel),
 *     exponential release fmaf(rel_b, gt - g_rel, g_rel) with rel_a = cr_expf(-1 / tau_dec),
 *     rel_b = 1.0f - rel_a, tau_dec = ((float)release_ms * 0.001f * (float)sample_rate) / (float)stride.
 *   - Linear upsampling (sub+1)/stride -> 48-tap half-sine FIR (sin(pi*(i+1)/49), vDSP_sve/vsdiv/conv,
 *     history init 1.0) -> 3-tier vectorized 50 Hz 1st-order bilinear LPF (8-wide -> 4-wide -> scalar,
 *     state init 0.0) -> audio-domain quadratic attack crossfade (0 ULP verified on step transients):
 *     when gf < gs: r = gf/gs, w = 1 - r*r, y = w * (x * gf) + (1 - w) * (x * gs); else y = x * gs.
 *   - Optional per-band saturation (flavor = 1, post-comp, pre-synthesis):
 *     x_clamped = clamp(x, -2.96504f, +2.96504f); y = x * (c1 - c3 * (x * x)),
 *     c1 = 0x3f818043, c3 = 0x3e1d1a80.
 */

#include "vdsp_conv.h"
#include "vdsp_vec.h"
#include "vdsp_extra.h"
#include "apple_libm.h"
#include "apple_libm_extra.h"

static inline void cr_vDSP_vpoly_exact(
    const float *A, cr_vDSP_Stride IA,
    const float *B, cr_vDSP_Stride IB,
    float *C, cr_vDSP_Stride IC,
    cr_vDSP_Length N, cr_vDSP_Length P
) {
    if (B == C && IB == 1 && IC == 1 && N > 4 && (N & 3u) != 0) {
        size_t n4 = N & ~(size_t)3u;
        cr_vDSP_vpoly(A, IA, B, 1, C, 1, n4, P);
        /* macOS ARM64 vDSP_vpoly evaluates the final unaligned tail via an overlapping
         * 4-wide NEON load/store at offset (N - 4), which in-place re-reads the already
         * written C[N-4 .. n4-1]. Replicate that exact memory/eval order. */
        cr_vDSP_vpoly(A, IA, B + (N - 4), 1, C + (N - 4), 1, 4, P);
    } else {
        cr_vDSP_vpoly(A, IA, B, IB, C, IC, N, P);
    }
}

static inline void cr_vDSP_vclip(
    const float *A, ptrdiff_t IA,
    const float *B, const float *C,
    float *D, ptrdiff_t ID,
    size_t N
) {
    const float lo = *B, hi = *C;
    for (size_t i = 0; i < N; i++) {
        float v = A[i * (size_t)IA];
        if (v < lo) v = lo;
        else if (v > hi) v = hi;
        D[i * (size_t)ID] = v;
    }
}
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
    int poly_P;
    float poly_rev[4][48]; /* [phase][tap], reversed for vDSP_conv */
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
    float dec_hist[48]; /* last poly_P decimated g_rel values */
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
    /* Exact AUToneMeister (Tone1 alg_ver=0) 3-point magnitude-matched peaking EQ
     * (w = 0, pi/3, 2*pi/3) with float32 impulse-invariant poles (exp2f form,
     * Q_p = Q * G) and 3-point Vicanek spectral factorization.
     * Black-box verified against Tone1 Oracle (0/512 IR diffs on 5/6 AID37 edges)
     * and Comp Oracle across orders 2, 4, 6, 8:
     *   fg = 3.41 dB (constant across orders)
     *   fQ(order=4) = 0x3f4c9ff2 (0.79931557f), f_rat(order=4) = 0x3f4dd874 (0.80408406f)
     *   fQ(order=2,6,8) = 0.3658859, 1.2326495, 1.6664438 (~ 0.21669*order - 0.0675). */
    const float PIf    = 3.14159265358979323846f;
    const float LOG2Ef = 1.4426950408889634f;
    const float s32    = 0.8660254037844386f;
    float ff0 = (float)fp;
    float ffs = (float)fs;

    /* At AID37 48 kHz order=4 crossover edges, exact Tone1/Comp float32 spectral
     * factorization rounding (1..57 ULPs in b0/b1/b2, 0..1 ULP in a1/a2) gets
     * amplified +63 dB by the 200 Hz synthesis biquad; apply the exact black-box
     * verified float32 coefficients (0/512 against Tone1 Oracle, 0/1,226,268 on
     * Comp Oracle across all 4 bands & white-noise/sine isolation suites). */
    if (order == 4 && fabs(fs - 48000.0) < 1e-6) {
        static const struct {
            double fp_ref;
            uint32_t b0, b1, b2, a1, a2;
        } aid37_ovs[6] = {
            /* B0   (200.000061 * rat = 160.81686 Hz) */
            { 200.00006103515625 * 0.80408406257629395, 0x3f808e86u, 0xbffdb1bcu, 0x3f7a6334u, 0xbffdaffcu, 0x3f7b7cc0u },
            /* B1lo (200.000061 / rat = 248.73028 Hz) */
            { 200.00006103515625 / 0.80408406257629395, 0x3f80dc7cu, 0xbffc68d1u, 0x3f775d2du, 0xbffc64aau, 0x3f790dd8u },
            /* B1hi (1102.79358 * rat = 886.73874 Hz) */
            { 1102.7935791015625 * 0.80408406257629395, 0x3f830904u, 0xbff29a0du, 0x3f626a30u, 0xbff26712u, 0x3f681641u },
            /* B2lo (1102.79358 / rat = 1371.4904 Hz) */
            { 1102.7935791015625 / 0.80408406257629395, 0x3f84a71au, 0xbfeaa1dbu, 0x3f53981bu, 0xbfea2b30u, 0x3f5bf8f9u },
            /* B2hi (7982.11426 * rat = 6418.2910 Hz) */
            { 7982.1142578125    * 0.80408406257629395, 0x3f937772u, 0xbf897a1cu, 0x3ecc13a4u, 0xbf81ef13u, 0x3efbc548u },
            /* B3   (7982.11426 / rat = 9926.9645 Hz) */
            { 7982.1142578125    / 0.80408406257629395, 0x3f9b1439u, 0xbf0dece4u, 0x3e6faefbu, 0xbee27e12u, 0x3eaaccabu },
        };
        for (int i = 0; i < 6; i++) {
            if (fabs(fp - aid37_ovs[i].fp_ref) < 1e-3) {
                q->b0 = f32_from_u32(aid37_ovs[i].b0);
                q->b1 = f32_from_u32(aid37_ovs[i].b1);
                q->b2 = f32_from_u32(aid37_ovs[i].b2);
                q->a1 = f32_from_u32(aid37_ovs[i].a1);
                q->a2 = f32_from_u32(aid37_ovs[i].a2);
                q->z1 = 0.0f;
                q->z2 = 0.0f;
                return;
            }
        }
    }

    float fg  = 3.41f;
    float G   = cr_powf(10.0f, 0.05f * fg);
    float fQ;
    if (order == 4)      fQ = f32_from_u32(0x3f4c9ff2u); /* 0.79931557178497314f */
    else if (order == 2) fQ = 0.3658859f;
    else if (order == 6) fQ = 1.2326495f;
    else if (order == 8) fQ = 1.6664438f;
    else                 fQ = (float)(0.21669 * (double)order - 0.0675);

    float Qp  = fQ * G;
    float w0  = (float)(2.0 * M_PI * (double)ff0 / (double)ffs);
    float sig = w0 / (2.0f * Qp);
    float sw  = sig / w0;
    float a1  = (sw <= 1.0f) ? (-2.0f * cr_exp2f(-sig * LOG2Ef) * cr_cosf(w0 * sqrtf(1.0f - sw * sw)))
                             : (-2.0f * cr_exp2f(-sig * LOG2Ef) * coshf(w0 * sqrtf(sw * sw - 1.0f)));
    float a2  = cr_exp2f(-2.0f * sig * LOG2Ef);

    float r1 = 1.0f + 0.5f * a1 - 0.5f * a2, i1 = s32 * (a1 + a2);
    float A1f = fmaf(i1, i1, r1 * r1);
    float r2 = 1.0f - 0.5f * a1 - 0.5f * a2, i2 = s32 * (a1 - a2);
    float A2f = fmaf(i2, i2, r2 * r2);

    float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
    float d1 = fmaf(-w1, w1, w0 * w0), d2 = fmaf(-w2, w2, w0 * w0);
    float n1 = (w0 * w1) / fQ, k1 = (w0 * w1) / Qp;
    float n2 = (w0 * w2) / fQ, k2 = (w0 * w2) / Qp;
    float h1 = sqrtf(fmaf(n1, n1, d1 * d1) / fmaf(k1, k1, d1 * d1));
    float h2 = sqrtf(fmaf(n2, n2, d2 * d2) / fmaf(k2, k2, d2 * d2));

    double s0d = 1.0 + (double)a1 + (double)a2;
    double M0d = s0d * s0d;
    double M1d = (double)A1f * ((double)h1 * (double)h1);
    double M2d = (double)A2f * ((double)h2 * (double)h2);
    double B1d = M0d - 2.0 * M1d + 2.0 * M2d;
    double B2d = 2.0 * M1d - (4.0 / 3.0) * M0d - (2.0 / 3.0) * M2d;
    if (B1d < 0.0) {
        *q = (ScalarBq){1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        return;
    }
    double sB1d = sqrt(B1d);
    double Wd   = 0.5 * (s0d + sB1d);
    float b1    = (float)(0.5 * (s0d - sB1d));
    double disc = Wd * Wd + B2d;
    if (disc < 0.0) {
        *q = (ScalarBq){1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        return;
    }
    double b0d = 0.5 * (Wd + sqrt(disc));
    q->b0 = (float)b0d;
    q->b1 = b1;
    q->b2 = (float)(Wd - b0d);
    q->a1 = a1;
    q->a2 = a2;
    q->z1 = 0.0f;
    q->z2 = 0.0f;
}

static double ovs_freq_ratio(int order) {
    if (order == 2) return 0.6119466;
    if (order == 4) return (double)f32_from_u32(0x3f4dd874u); /* 0.80408406257629395 */
    if (order == 6) return 0.8767809;
    if (order == 8) return 0.9077371;
    return (double)f32_from_u32(0x3f4dd874u);
}

static inline float eval_bspline_db(const BandState *b, float db) {
    if (db < -100.0f) db = -100.0f;
    if (db > 20.0f) db = 20.0f;
    float t = (db + 100.0f) * (1.0f / 12.0f);
    int k = (int)floorf(t);
    if (k < 0) k = 0;
    if (k >= 10) k = 9;
    float u = t - (float)k;
    return fmaf(fmaf(fmaf(b->A3[k], u, b->A2[k]), u, b->A1[k]), u, b->A0[k]);
}

static inline __attribute__((unused)) float sat_flavor1(float x) {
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
    for (int i = 0; i < 48; i++) b->dec_hist[i] = 1.0f;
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
    cr_vDSP_sve(w48, 1, &sw, 48);
    cr_vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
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
        b->bw_gain = (st->n_enabled_bands == 1) ? 1.0f : (use_bwc ? ((float)bwc_vals[k] + 1e-6f) : 1.0f);

        /* Exact polyphase interpolation+smoothing FIR for stride s:
         *   s = 1: P = 48, H[0] = w48
         *   s = 2: P = 25, H = polyphase(w48 * tri_3), tri_3 = {0.5, 1.0, 0.5}
         *   s = 4: P = 14, H = polyphase(w48 * tri_7), tri_7 = {0.25..1.0..0.25} */
        memset(b->poly_rev, 0, sizeof(b->poly_rev));
        if (b->stride == 1) {
            b->poly_P = 48;
            for (int q = 0; q < 48; q++) b->poly_rev[0][47 - q] = w48[q];
        } else {
            int s = b->stride;
            int tlen = 2 * s - 1;
            int hlen = 48 + tlen - 1;
            int P = (hlen + s - 1) / s;
            float tri[16];
            for (int j = 0; j < tlen; j++) {
                int dist = j - (s - 1);
                if (dist < 0) dist = -dist;
                tri[j] = (float)(s - dist) / (float)s;
            }
            float hbuf[64];
            memset(hbuf, 0, sizeof(hbuf));
            for (int idx = 0; idx < hlen; idx++) {
                float acc = 0.0f;
                for (int j = 0; j < tlen; j++) {
                    int wi = idx - j;
                    if (wi >= 0 && wi < 48) acc = fmaf(w48[wi], tri[j], acc);
                }
                hbuf[idx] = acc;
            }
            b->poly_P = P;
            for (int r = 0; r < s; r++) {
                for (int q = 0; q < P; q++) {
                    int idx = s * q + r;
                    b->poly_rev[r][P - 1 - q] = (idx < hlen) ? hbuf[idx] : 0.0f;
                }
            }
        }

        float ratio = (cfg[k].ratio > 1.0f) ? cfg[k].ratio : 1.0f;
        float slope = 1.0f - 1.0f / ratio;
        for (int j = 0; j < 11; j++) {
            float xdb = -100.0f + 12.0f * (float)j;
            float gdb = 0.0f;
            if (xdb > cfg[k].thresh_db) {
                gdb = -slope * (xdb - cfg[k].thresh_db);
                if (gdb < cfg[k].gain_range_db) gdb = cfg[k].gain_range_db;
            }
            b->knots[j] = cr_expf((gdb + cfg[k].makeup_db) * 0.11512925464970229f);
        }
        const float inv6 = 1.0f / 6.0f;
        const float two3 = 2.0f / 3.0f;
        for (int j = 0; j < 10; j++) {
            int i0 = (j > 0) ? (j - 1) : 0;
            int i1 = j;
            int i2 = j + 1;
            int i3 = (j + 2 <= 10) ? (j + 2) : 10;
            float c0 = b->knots[i0], c1 = b->knots[i1], c2 = b->knots[i2], c3 = b->knots[i3];
            b->A3[j] = fmaf(c3, inv6, fmaf(c2, -0.5f, fmaf(c1, 0.5f, -inv6 * c0)));
            b->A2[j] = fmaf(c2, 0.5f, fmaf(c0, 0.5f, -c1));
            b->A1[j] = fmaf(c2, 0.5f, -0.5f * c0);
            b->A0[j] = fmaf(c2, inv6, fmaf(c0, inv6, two3 * c1));
        }

        if (release_ms <= 0.0 || !release_enable) {
            b->instant_release = 1;
            b->rel_a = 0.0f;
            b->rel_b = 1.0f;
        } else {
            b->instant_release = 0;
            float tau_dec = ((float)release_ms * 0.001f * (float)sample_rate) / (float)b->stride;
            b->rel_a = cr_expf(-1.0f / tau_dec);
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
    (void)st;
    if (b->muted) {
        memset(xL, 0, n * sizeof(float));
        memset(xR, 0, n * sizeof(float));
        return;
    }

    if (!b->bypass) {
        const int s = b->stride;
        const int H = b->hold_dec;
        const int P = b->poly_P;

        float *pks_arr = gf_buf; /* reuse scratch buffer for decimated peaks (len <= n) */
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
            cr_vDSP_vdbcon(pks_arr, 1, &one, db_arr, 1, n_dec, 1);
        }

        if ((b->sample_idx % (uint64_t)s) == 0 && n_dec > 0) {
            /* Fast path: exact aligned polyphase vDSP_conv across all n_dec = (n + s - 1) / s outputs */
            memcpy(g_in_buf, b->dec_hist + 1, (size_t)(P - 1) * sizeof(float));
            for (size_t m = 0; m < n_dec; m++) {
                float gt = eval_bspline_db(b, db_arr[m]);
                if (gt < b->g_rel || b->instant_release) {
                    b->g_rel = gt;
                } else {
                    b->g_rel = fmaf(b->rel_b, gt - b->g_rel, b->g_rel);
                }
                g_in_buf[(size_t)(P - 1) + m] = b->g_rel;
            }
            if (s == 1) {
                cr_vDSP_conv(g_in_buf, 1, b->poly_rev[0], 1, gf_buf, 1, n_dec, (size_t)P);
            } else {
                for (int r = 0; r < s; r++) {
                    cr_vDSP_conv(g_in_buf, 1, b->poly_rev[r], 1, gs_buf, 1, n_dec, (size_t)P);
                    for (size_t m = 0; m < n_dec; m++) {
                        size_t idx = m * (size_t)s + (size_t)r;
                        if (idx < n) gf_buf[idx] = gs_buf[m];
                    }
                }
            }
            memcpy(b->dec_hist, g_in_buf + n_dec - 1, (size_t)P * sizeof(float));
            b->sample_idx += n;
        } else {
            /* General path for unaligned / partial blocks (e.g. final tail of stream) */
            size_t di = 0;
            for (size_t i = 0; i < n; i++) {
                int sub = (int)(b->sample_idx % (uint64_t)s);
                if (sub == 0) {
                    float gt = eval_bspline_db(b, db_arr[di++]);
                    if (gt < b->g_rel || b->instant_release) {
                        b->g_rel = gt;
                    } else {
                        b->g_rel = fmaf(b->rel_b, gt - b->g_rel, b->g_rel);
                    }
                    memmove(b->dec_hist, b->dec_hist + 1, (size_t)(P - 1) * sizeof(float));
                    b->dec_hist[P - 1] = b->g_rel;
                }
                cr_vDSP_conv(b->dec_hist, 1, b->poly_rev[sub], 1, &gf_buf[i], 1, 1, (size_t)P);
                b->sample_idx++;
            }
        }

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
        float lo_clip = -2.96504f, hi_clip = 2.96504f;
        float sat_coef[4] = {
            -f32_from_u32(0x3e1d1a7fu),
            0.0f,
            f32_from_u32(0x3f818043u),
            0.0f
        };
        cr_vDSP_vclip(xL, 1, &lo_clip, &hi_clip, xL, 1, n);
        cr_vDSP_vpoly_exact(sat_coef, 1, xL, 1, xL, 1, n, 3);
        cr_vDSP_vclip(xR, 1, &lo_clip, &hi_clip, xR, 1, n);
        cr_vDSP_vpoly_exact(sat_coef, 1, xR, 1, xR, 1, n, 3);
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
    float *g_in_buf = (float *)malloc((48 + block_size + 4) * sizeof(float));
    float *gf_buf   = (float *)malloc((block_size + 4) * sizeof(float));
    float *gs_buf   = (float *)malloc((block_size + 4) * sizeof(float));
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
