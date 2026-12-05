/*
 * apple_libm.c — Clean-room bit-exact portable ISO C99 reimplementation of
 * Apple Silicon (arm64 / macOS) libSystem.B.dylib & Accelerate vecLib
 * single-precision math primitives.
 *
 * Derived exclusively through black-box numerical spectroscopy on public
 * <math.h> and <Accelerate/Accelerate.h> input/output pairs:
 *
 *   1. cr_expf(x):
 *      - Table-driven range reduction with N = 128 entries T[j] = 2^(j/128)
 *        stored in IEEE-754 double precision.
 *      - k = rint(x * (128 / ln 2)), r = x - k*(ln2/128)_hi - k*(ln2/128)_lo
 *        in [-ln(2)/256, +ln(2)/256].
 *      - Degree-2 minimax polynomial P(r) = 1 + r*(c1 + 0.5*r) in double,
 *        reconstructed as (float)(2^m * T[j] * P(r)).
 *
 *   2. cr_tanhf(x):
 *      - Odd-symmetric 4-region piecewise approximation:
 *        * |x| < 2^-12           : return x (exact, preserves -0.0f)
 *        * 2^-12 <= |x| < 0.125f : degree-5 odd f32 Horner polynomial
 *        * 0.125f <= |x| < 0.5f  : degree-11 odd f32 Horner polynomial
 *        * 0.5f <= |x| < 0.75f   : degree-11 odd f32 Horner polynomial
 *        * 0.75f <= |x| < sat    : (1 - e) / (1 + e) in double using the
 *                                  exact expf double kernel for e = exp(-2|x|)
 *        * |x| >= 9.01091385f    : copysign(1.0f, x)
 *
 *   3. cr_vvtanhf(out, in, n) / cr_vvtanhf_scalar(x):
 *      - Bit-exact match to Apple Accelerate vecLib vvtanhf.
 *      - Computes m = vvexpm1f_approx(2*|x|), result = copysign(m / (m + 2), x),
 *        where vvexpm1f_approx uses N = 1 Cody-Waite reduction with 12-bit
 *        LN2_HI (0x3f317000) + LN2_LO (0x3805fdf4), degree-7 f32 Horner
 *        polynomial r + r^2*(0.5 + r*(c3 + ...)), and 2^k*(1 + p) - 1 for k!=0.
 *
 *   4. cr_log10f(x):
 *      - Clean-room 65-entry double table for log10(1 + j/64) + degree-7
 *        Taylor series for log10(1 + r) on |r| <= 1/128 (~52-bit accuracy).
 */

#pragma STDC FP_CONTRACT OFF

#include "apple_libm.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float cr_u2f(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t cr_f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline double cr_u2d(uint64_t u) {
    double d;
    memcpy(&d, &u, sizeof(d));
    return d;
}

static inline uint64_t cr_d2u(double d) {
    uint64_t u;
    memcpy(&u, &d, sizeof(u));
    return u;
}

/* =========================================================================
 * 1. expf — N = 128 double table + degree-2 minimax polynomial
 * ========================================================================= */

static const double CR_EXP2_TAB[128] = {
    0x1.0000000000000p+0, 0x1.0163da9fb3335p+0,
    0x1.02c9a3e778061p+0, 0x1.04315e86e7f85p+0,
    0x1.059b0d3158574p+0, 0x1.0706b29ddf6dep+0,
    0x1.0874518759bc8p+0, 0x1.09e3ecac6f383p+0,
    0x1.0b5586cf9890fp+0, 0x1.0cc922b7247f7p+0,
    0x1.0e3ec32d3d1a2p+0, 0x1.0fb66affed31bp+0,
    0x1.11301d0125b51p+0, 0x1.12abdc06c31ccp+0,
    0x1.1429aaea92de0p+0, 0x1.15a98c8a58e51p+0,
    0x1.172b83c7d517bp+0, 0x1.18af9388c8deap+0,
    0x1.1a35beb6fcb75p+0, 0x1.1bbe084045cd4p+0,
    0x1.1d4873168b9aap+0, 0x1.1ed5022fcd91dp+0,
    0x1.2063b88628cd6p+0, 0x1.21f49917ddc96p+0,
    0x1.2387a6e756238p+0, 0x1.251ce4fb2a63fp+0,
    0x1.26b4565e27cddp+0, 0x1.284dfe1f56381p+0,
    0x1.29e9df51fdee1p+0, 0x1.2b87fd0dad990p+0,
    0x1.2d285a6e4030bp+0, 0x1.2ecafa93e2f56p+0,
    0x1.306fe0a31b715p+0, 0x1.32170fc4cd831p+0,
    0x1.33c08b26416ffp+0, 0x1.356c55f929ff1p+0,
    0x1.371a7373aa9cbp+0, 0x1.38cae6d05d866p+0,
    0x1.3a7db34e59ff7p+0, 0x1.3c32dc313a8e5p+0,
    0x1.3dea64c123422p+0, 0x1.3fa4504ac801cp+0,
    0x1.4160a21f72e2ap+0, 0x1.431f5d950a897p+0,
    0x1.44e086061892dp+0, 0x1.46a41ed1d0057p+0,
    0x1.486a2b5c13cd0p+0, 0x1.4a32af0d7d3dep+0,
    0x1.4bfdad5362a27p+0, 0x1.4dcb299fddd0dp+0,
    0x1.4f9b2769d2ca7p+0, 0x1.516daa2cf6642p+0,
    0x1.5342b569d4f82p+0, 0x1.551a4ca5d920fp+0,
    0x1.56f4736b527dap+0, 0x1.58d12d497c7fdp+0,
    0x1.5ab07dd485429p+0, 0x1.5c9268a5946b7p+0,
    0x1.5e76f15ad2148p+0, 0x1.605e1b976dc09p+0,
    0x1.6247eb03a5585p+0, 0x1.6434634ccc320p+0,
    0x1.6623882552225p+0, 0x1.68155d44ca973p+0,
    0x1.6a09e667f3bcdp+0, 0x1.6c012750bdabfp+0,
    0x1.6dfb23c651a2fp+0, 0x1.6ff7df9519484p+0,
    0x1.71f75e8ec5f74p+0, 0x1.73f9a48a58174p+0,
    0x1.75feb564267c9p+0, 0x1.780694fde5d3fp+0,
    0x1.7a11473eb0187p+0, 0x1.7c1ed0130c132p+0,
    0x1.7e2f336cf4e62p+0, 0x1.80427543e1a12p+0,
    0x1.82589994cce13p+0, 0x1.8471a4623c7adp+0,
    0x1.868d99b4492edp+0, 0x1.88ac7d98a6699p+0,
    0x1.8ace5422aa0dbp+0, 0x1.8cf3216b5448cp+0,
    0x1.8f1ae99157736p+0, 0x1.9145b0b91ffc6p+0,
    0x1.93737b0cdc5e5p+0, 0x1.95a44cbc8520fp+0,
    0x1.97d829fde4e50p+0, 0x1.9a0f170ca07bap+0,
    0x1.9c49182a3f090p+0, 0x1.9e86319e32323p+0,
    0x1.a0c667b5de565p+0, 0x1.a309bec4a2d33p+0,
    0x1.a5503b23e255dp+0, 0x1.a799e1330b358p+0,
    0x1.a9e6b5579fdbfp+0, 0x1.ac36bbfd3f37ap+0,
    0x1.ae89f995ad3adp+0, 0x1.b0e07298db666p+0,
    0x1.b33a2b84f15fbp+0, 0x1.b59728de5593ap+0,
    0x1.b7f76f2fb5e47p+0, 0x1.ba5b030a1064ap+0,
    0x1.bcc1e904bc1d2p+0, 0x1.bf2c25bd71e09p+0,
    0x1.c199bdd85529cp+0, 0x1.c40ab5fffd07ap+0,
    0x1.c67f12e57d14bp+0, 0x1.c8f6d9406e7b5p+0,
    0x1.cb720dcef9069p+0, 0x1.cdf0b555dc3fap+0,
    0x1.d072d4a07897cp+0, 0x1.d2f87080d89f2p+0,
    0x1.d5818dcfba487p+0, 0x1.d80e316c98398p+0,
    0x1.da9e603db3285p+0, 0x1.dd321f301b460p+0,
    0x1.dfc97337b9b5fp+0, 0x1.e264614f5a129p+0,
    0x1.e502ee78b3ff6p+0, 0x1.e7a51fbc74c83p+0,
    0x1.ea4afa2a490dap+0, 0x1.ecf482d8e67f1p+0,
    0x1.efa1bee615a27p+0, 0x1.f252b376bba97p+0,
    0x1.f50765b6e4540p+0, 0x1.f7bfdad9cbe14p+0,
    0x1.fa7c1819e90d8p+0, 0x1.fd3c22b8f71f1p+0
};

static inline double cr_expf_kernel_d(double xd) {
    const double INV_LN2_128 = 0x1.71547652b82fep+7;
    const double LN2_128_HI  = 0x1.62e42fefa39efp-8;
    const double LN2_128_LO  = 0x1.abc9e3b39803fp-63;
    const double C1          = 0x1.00000f5e88d12p+0;

    double kd = rint(xd * INV_LN2_128);
    int64_t k = (int64_t)kd;
    double r = fma(-kd, LN2_128_LO, fma(-kd, LN2_128_HI, xd));

    /* Portable floor division k = 128*m + j with j in [0, 127]. */
    int64_t m = (k >= 0) ? (k / 128) : -((-k + 127) / 128);
    int j = (int)(k - m * 128);

    uint64_t tu = cr_d2u(CR_EXP2_TAB[j]) + ((uint64_t)m << 52);
    double s = cr_u2d(tu);
    double poly = fma(r, fma(r, 0.5, C1), 1.0);
    return s * poly;
}

float cr_expf(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;

    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x; /* quiet NaN preserving payload */
        return (ux & 0x80000000u) ? 0.0f : INFINITY;
    }
    if (x > 88.72283172607421875f) return INFINITY;   /* > 0x42b17217 */
    if (x < -103.972076416015625f) return 0.0f;       /* < 0xc2cff1b4 */
    return (float)cr_expf_kernel_d((double)x);
}

/* =========================================================================
 * 2. tanhf — 4-region piecewise f32 Horner + double exp(-2|x|) kernel
 * ========================================================================= */

static inline float cr_tanhf_horner11(float x, const uint32_t c[5]) {
    float x2 = x * x;
    float p = fmaf(x2,
              fmaf(x2,
              fmaf(x2,
              fmaf(x2, cr_u2f(c[4]), cr_u2f(c[3])),
                       cr_u2f(c[2])),
                       cr_u2f(c[1])),
                       cr_u2f(c[0]));
    return fmaf(x, x2 * p, x);
}

float cr_tanhf(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    uint32_t sgn = ux & 0x80000000u;

    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x;
        return cr_u2f(sgn | 0x3f800000u);
    }
    if (ax < 0x39800000u) { /* |x| < 2^-12: exact x, preserves -0.0f */
        return x;
    }
    if (ax < 0x3e000000u) { /* |x| < 0.125f: degree-5 odd Horner */
        float x2 = x * x;
        return fmaf(x, x2 * fmaf(cr_u2f(0x3e075604u), x2, cr_u2f(0xbeaaa9edu)), x);
    }
    if (ax < 0x3f000000u) { /* 0.125f <= |x| < 0.5f: degree-11 odd Horner */
        static const uint32_t c1[5] = {
            0xbeaaaaa6u, 0x3e088701u, 0xbd5cb058u, 0x3cadd2b4u, 0xbbd621d2u
        };
        return cr_tanhf_horner11(x, c1);
    }
    if (ax < 0x3f400000u) { /* 0.5f <= |x| < 0.75f: degree-11 odd Horner */
        static const uint32_t c2[5] = {
            0xbeaaa8aeu, 0x3e0851d2u, 0xbd585d60u, 0x3c991673u, 0xbb883eccu
        };
        return cr_tanhf_horner11(x, c2);
    }
    if (ax >= 0x41102cb4u) { /* |x| >= 9.01091385f -> +-1.0f */
        return cr_u2f(sgn | 0x3f800000u);
    }

    float fx = cr_u2f(ax);
    double e = cr_expf_kernel_d(-2.0 * (double)fx);
    float r = (float)((1.0 - e) / (1.0 + e));
    return cr_u2f(cr_f2u(r) | sgn);
}

/* =========================================================================
 * 3. vvtanhf — Accelerate vecLib vvexpm1f(2x) / (vvexpm1f(2x) + 2)
 * ========================================================================= */

static inline float cr_vvexpm1f_pos(float u) {
    const float INV_LN2 = cr_u2f(0x3fb8aa3bu); /* 1 / ln(2) */
    const float LN2_HI  = cr_u2f(0x3f317000u); /* 12-bit hi of ln(2) */
    const float LN2_LO  = cr_u2f(0x3805fdf4u); /* lo of ln(2) */

    float kf = rintf(u * INV_LN2);
    int ki = (int)kf;
    float r = fmaf(-kf, LN2_LO, fmaf(-kf, LN2_HI, u));
    float r2 = r * r;

    float p = fmaf(r,
              fmaf(r,
              fmaf(r,
              fmaf(r,
              fmaf(r, cr_u2f(0x39506967u), cr_u2f(0x3ab743ceu)),
                      cr_u2f(0x3c088908u)),
                      cr_u2f(0x3d2aa9c1u)),
                      cr_u2f(0x3e2aaaaau)),
                      0.5f);
    p = fmaf(r2, p, r);
    if (ki == 0) return p;

    float scale = cr_u2f((uint32_t)((ki + 127) << 23));
    return fmaf(scale, 1.0f + p, -1.0f);
}

float cr_vvtanhf_scalar(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    uint32_t sgn = ux & 0x80000000u;

    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x;
        return cr_u2f(sgn | 0x3f800000u);
    }
    if (ax >= 0x41102cb4u) { /* |x| >= 9.01091385f -> +-1.0f */
        return cr_u2f(sgn | 0x3f800000u);
    }
    if (ax < 0x333504f4u) { /* |x| < sqrt(2) * 2^-25 -> x */
        return x;
    }

    float fx = cr_u2f(ax);
    float m = cr_vvexpm1f_pos(2.0f * fx);
    float r = m / (m + 2.0f);
    return cr_u2f(cr_f2u(r) | sgn);
}

void cr_vvtanhf(float *out, const float *in, const int *n) {
    int count = *n;
    for (int i = 0; i < count; i++) {
        out[i] = cr_vvtanhf_scalar(in[i]);
    }
}

/* =========================================================================
 * 4. log10f — 65-entry double table + degree-7 Taylor series
 * ========================================================================= */

static const double CR_LOG10_TAB[65] = {
    0x0.0p+0,              0x1.b9476a4fcd10fp-8,
    0x1.b5e908eb13790p-7,  0x1.45f4f5acb8be0p-6,
    0x1.af5f92b00e610p-6,  0x1.0ba01a8170000p-5,
    0x1.3ed1199a5e425p-5,  0x1.71483427d2a99p-5,
    0x1.a30a9d609efeap-5,  0x1.d41d5164facb4p-5,
    0x1.02428c1f08016p-4,  0x1.1a23445501816p-4,
    0x1.31b3055c47118p-4,  0x1.48f3ed1df48fbp-4,
    0x1.5fe80488af4fdp-4,  0x1.769140a2526fdp-4,
    0x1.8cf183886480dp-4,  0x1.a30a9d609efeap-4,
    0x1.b8de4d3ab3d98p-4,  0x1.ce6e41e463da5p-4,
    0x1.e3bc1ab0e19fep-4,  0x1.f8c9683468191p-4,
    0x1.06cbd67a6c3b6p-3,  0x1.11142f0811357p-3,
    0x1.1b3e71ec94f7bp-3,  0x1.254b4d35e7d3cp-3,
    0x1.2f3b691c5a001p-3,  0x1.390f6844a0b83p-3,
    0x1.42c7e7fe3fc02p-3,  0x1.4c65807e93338p-3,
    0x1.55e8c518b10f8p-3,  0x1.5f52447255c92p-3,
    0x1.68a288b60b7fcp-3,  0x1.71da17c2b7e80p-3,
    0x1.7af97358b9e04p-3,  0x1.84011944bcb75p-3,
    0x1.8cf183886480dp-3,  0x1.95cb2880f45bap-3,
    0x1.9e8e7b0c0d4bep-3,  0x1.a73beaaaa22f4p-3,
    0x1.afd3e3a23b680p-3,  0x1.b856cf1ca3105p-3,
    0x1.c0c5134610e26p-3,  0x1.c91f1369eb7cap-3,
    0x1.d165300e333f7p-3,  0x1.d997c70da9b47p-3,
    0x1.e1b733b0c7381p-3,  0x1.e9c3cec58f807p-3,
    0x1.f1bdeeb654901p-3,  0x1.f9a5e79f76ac5p-3,
    0x1.00be05b217844p-2,  0x1.04a054e139004p-2,
    0x1.087a0832fa7acp-2,  0x1.0c4b457d3193dp-2,
    0x1.1014319e661bdp-2,  0x1.13d4f0862b2e1p-2,
    0x1.178da53d1ee01p-2,  0x1.1b3e71ec94f7bp-2,
    0x1.1ee777e5f0dc3p-2,  0x1.2288d7a9b2b64p-2,
    0x1.2622b0ee3b79dp-2,  0x1.29b522a64b609p-2,
    0x1.2d404b073e27ep-2,  0x1.30c4478f0835fp-2,
    0x1.34413509f79ffp-2
};

float cr_log10f(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;

    if (ax == 0u) return -INFINITY;          /* +-0.0f -> -Inf */
    if (ax > 0x7f800000u) return x;          /* NaN -> preserve exact bit pattern */
    if (ux >= 0x80000000u) return cr_u2f(0x7fc00000u); /* negative -> qNaN */
    if (ux == 0x7f800000u) return INFINITY;  /* +Inf -> +Inf */
    if (ux == 0x3f800000u) return 0.0f;      /* 1.0f -> +0.0f */

    int exp_bias = 0;
    if (ux < 0x00800000u) {
        /* Subnormal: normalize by multiplying by 2^24. */
        x *= 0x1.0p+24f;
        ux = cr_f2u(x);
        exp_bias = -24;
    }

    int e = (int)(ux >> 23) - 127 + exp_bias;
    uint32_t mant = ux & 0x007fffffu;
    double m = (double)cr_u2f(0x3f800000u | mant);

    /* Nearest grid point c_j = 1 + j/64; fold j == 64 into e += 1, c = 2.0
     * so CR_LOG10_TAB[0] == 0.0 with zero cancellation near x = 1.0. */
    int j = (int)((mant + 0x00010000u) >> 17);
    double c;
    if (j == 64) {
        j = 0;
        e += 1;
        c = 2.0;
    } else {
        c = 1.0 + (double)j * 0x1.0p-6;
    }
    double r = (m - c) / c;

    /* Taylor series for ln(1 + r) = r + r^2 * (-1/2 + r*(1/3 - ... + r/7)). */
    double poly = fma(r, 1.0 / 7.0, -1.0 / 6.0);
    poly = fma(r, poly,  1.0 / 5.0);
    poly = fma(r, poly, -1.0 / 4.0);
    poly = fma(r, poly,  1.0 / 3.0);
    poly = fma(r, poly, -0.5);
    double ln1pr = fma(r * r, poly, r);

    const double LOG10_2_HI =  0x1.34413509f79ffp-2;
    const double LOG10_2_LO = -0x1.9dc1da994fd21p-59;
    const double LOG10_E    =  0x1.bcb7b1526e50ep-2;

    double lo = fma((double)e, LOG10_2_LO, fma(LOG10_E, ln1pr, CR_LOG10_TAB[j]));
    double y = fma((double)e, LOG10_2_HI, lo);
    return (float)y;
}
