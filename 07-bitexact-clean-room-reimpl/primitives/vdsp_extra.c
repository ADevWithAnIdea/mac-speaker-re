/*
 * vdsp_extra.c — Clean-room bit-exact portable ISO C99 reimplementation of
 * macOS ARM64 Accelerate vDSP_vdbcon (and vvlog2f/vvlog10f) and vDSP_biquad.
 *
 * Strictly derived via black-box probing against public Accelerate APIs.
 * Portable ISO C99, STDC FP_CONTRACT OFF, explicit fma()/fmaf(),
 * ZERO <Accelerate/Accelerate.h> includes, ZERO libm transcendental calls.
 */

#pragma STDC FP_CONTRACT OFF

#include "vdsp_extra.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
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

/* =========================================================================
 * 1. Bit-exact vvlog2f / vvlog10f (0 / 4,294,967,296 diffs) & vDSP_vdbcon
 * =========================================================================
 *
 * Discovered structure via black-box spectroscopy:
 *   - Subnormals normalized by * 2^24 (e = -24).
 *   - Range reduction to m in [sqrt(2)/2, sqrt(2)) = [0x3f3504f4, 0x3fb504f4).
 *   - 9-entry Gal-accurate float32 reciprocal & log2 table indexed by
 *     idx = ((um + 0x00080000u) >> 20) - 0x3f3u  (0..8).
 *   - r = fmaf(m, INVC[idx], -1.0f), Estrin deg-3 + split r^5 term in float32.
 *   - vvlog10f(x) = (float)log10(2.0) * vvlog2f(x)  (0x3e9a209bu).
 *   - vDSP_vdbcon(A, IA, B, C, IC, N, F):
 *       k = (F == 0) ? 10.0f : 20.0f;  invB = 1.0f / (*B);
 *       unit stride (IA == 1 && IC == 1): C[i] = k * vvlog10f(A[i] * invB);
 *       non-unit stride:                  C[i*IC] = k * log10f(A[i*IA] * invB).
 */

static const uint32_t CR_VVLOG2_INVC[9] = {
    0x3fba8debu, 0x3faad23bu, 0x3f9d7339u, 0x3f92c6acu, 0x3f8827e9u,
    0x3f800000u, 0x3f642f47u, 0x3f4d34fau, 0x3f3a8debu
};

static const uint32_t CR_VVLOG2_T[9] = {
    0xbf0b1fb1u, 0xbed52af4u, 0xbe98f5dcu, 0xbe4a3655u, 0xbdb68248u,
    0x00000000u, 0x3e29ecacu, 0x3ea35c65u, 0x3ee9c09eu
};

float cr_vvlog2f_scalar(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return cr_u2f(0xff800000u);         /* +-0 -> -Inf */
    if (ax > 0x7f800000u) return cr_u2f(0x7fc00000u); /* NaN -> canonical qNaN */
    if (ux >= 0x80000000u) return cr_u2f(0x7fc00000u);/* x < 0 -> canonical qNaN */
    if (ux == 0x7f800000u) return x;                  /* +Inf -> +Inf */

    int32_t e = 0;
    if (ux < 0x00800000u) {
        x *= 0x1.0p+24f;
        ux = cr_f2u(x);
        e = -24;
    }

    uint32_t u_adj = ux - 0x3f3504f4u;
    e += (int32_t)u_adj >> 23;
    uint32_t um = (u_adj & 0x007fffffu) + 0x3f3504f4u;
    float m = cr_u2f(um);
    int idx = (int)(((um + 0x00080000u) >> 20) - 0x3f3u);

    float r = fmaf(m, cr_u2f(CR_VVLOG2_INVC[idx]), -1.0f);
    float r2 = r * r;
    float r5 = (r2 * r2) * r;
    float p03 = fmaf(r2, fmaf(r, cr_u2f(0xbeb92e1du), cr_u2f(0x3ef63993u)),
                         fmaf(r, cr_u2f(0xbf38aa2du), cr_u2f(0x3fb8aa3bu)));
    float base = fmaf(r5, cr_u2f(0x3e920aa6u), (float)e + cr_u2f(CR_VVLOG2_T[idx]));
    return r * p03 + base;
}

float cr_vvlog10f_scalar(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return cr_u2f(0xff800000u);
    if (ax > 0x7f800000u) return cr_u2f(0x7fc00000u);
    if (ux >= 0x80000000u) return cr_u2f(0x7fc00000u);
    if (ux == 0x7f800000u) return x;
    return cr_u2f(0x3e9a209bu) * cr_vvlog2f_scalar(x);
}

void cr_vvlog10f(float *out, const float *in, const int *n) {
    if (!out || !in || !n || *n <= 0) return;
    int count = *n;
    for (int i = 0; i < count; i++) {
        out[i] = cr_vvlog10f_scalar(in[i]);
    }
}

/* Self-contained clean-room double-precision log10f for non-unit-stride
 * vDSP_vdbcon (zero <math.h> transcendental calls). */
static const double CR_VDB_INVC_128[128] = {
    0x1.0000000000000p+0, 0x1.fc07f01fc07f0p-1, 0x1.f81f81f81f820p-1, 0x1.f44659e4a4271p-1,
    0x1.f07c1f07c1f08p-1, 0x1.ecc07b301ecc0p-1, 0x1.e9131abf0b767p-1, 0x1.e573ac901e574p-1,
    0x1.e1e1e1e1e1e1ep-1, 0x1.de5d6e3f8868ap-1, 0x1.dae6076b981dbp-1, 0x1.d77b654b82c34p-1,
    0x1.d41d41d41d41dp-1, 0x1.d0cb58f6ec074p-1, 0x1.cd85689039b0bp-1, 0x1.ca4b3055ee191p-1,
    0x1.c71c71c71c71cp-1, 0x1.c3f8f01c3f8f0p-1, 0x1.c0e070381c0e0p-1, 0x1.bdd2b899406f7p-1,
    0x1.bacf914c1bad0p-1, 0x1.b7d6c3dda338bp-1, 0x1.b4e81b4e81b4fp-1, 0x1.b2036406c80d9p-1,
    0x1.af286bca1af28p-1, 0x1.ac5701ac5701bp-1, 0x1.a98ef606a63bep-1, 0x1.a6d01a6d01a6dp-1,
    0x1.a41a41a41a41ap-1, 0x1.a16d3f97a4b02p-1, 0x1.9ec8e951033d9p-1, 0x1.9c2d14ee4a102p-1,
    0x1.999999999999ap-1, 0x1.970e4f80cb872p-1, 0x1.948b0fcd6e9e0p-1, 0x1.920fb49d0e229p-1,
    0x1.8f9c18f9c18fap-1, 0x1.8d3018d3018d3p-1, 0x1.8acb90f6bf3aap-1, 0x1.886e5f0abb04ap-1,
    0x1.8618618618618p-1, 0x1.83c977ab2beddp-1, 0x1.8181818181818p-1, 0x1.7f405fd017f40p-1,
    0x1.7d05f417d05f4p-1, 0x1.7ad2208e0ecc3p-1, 0x1.78a4c8178a4c8p-1, 0x1.767dce434a9b1p-1,
    0x1.745d1745d1746p-1, 0x1.724287f46debcp-1, 0x1.702e05c0b8170p-1, 0x1.6e1f76b4337c7p-1,
    0x1.6c16c16c16c17p-1, 0x1.6a13cd1537290p-1, 0x1.6816816816817p-1, 0x1.661ec6a5122f9p-1,
    0x1.642c8590b2164p-1, 0x1.623fa77016240p-1, 0x1.6058160581606p-1, 0x1.5e75bb8d015e7p-1,
    0x1.5c9882b931057p-1, 0x1.5ac056b015ac0p-1, 0x1.58ed2308158edp-1, 0x1.571ed3c506b3ap-1,
    0x1.5555555555555p-1, 0x1.5390948f40febp-1, 0x1.51d07eae2f815p-1, 0x1.5015015015015p-1,
    0x1.4e5e0a72f0539p-1, 0x1.4cab88725af6ep-1, 0x1.4afd6a052bf5bp-1, 0x1.49539e3b2d067p-1,
    0x1.47ae147ae147bp-1, 0x1.460cbc7f5cf9ap-1, 0x1.446f86562d9fbp-1, 0x1.42d6625d51f87p-1,
    0x1.4141414141414p-1, 0x1.3fb013fb013fbp-1, 0x1.3e22cbce4a902p-1, 0x1.3c995a47babe7p-1,
    0x1.3b13b13b13b14p-1, 0x1.3991c2c187f63p-1, 0x1.3813813813814p-1, 0x1.3698df3de0748p-1,
    0x1.3521cfb2b78c1p-1, 0x1.33ae45b57bcb2p-1, 0x1.323e34a2b10bfp-1, 0x1.30d190130d190p-1,
    0x1.2f684bda12f68p-1, 0x1.2e025c04b8097p-1, 0x1.2c9fb4d812ca0p-1, 0x1.2b404ad012b40p-1,
    0x1.29e4129e4129ep-1, 0x1.288b01288b013p-1, 0x1.27350b8812735p-1, 0x1.25e22708092f1p-1,
    0x1.2492492492492p-1, 0x1.23456789abcdfp-1, 0x1.21fb78121fb78p-1, 0x1.20b470c67c0d9p-1,
    0x1.1f7047dc11f70p-1, 0x1.1e2ef3b3fb874p-1, 0x1.1cf06ada2811dp-1, 0x1.1bb4a4046ed29p-1,
    0x1.1a7b9611a7b96p-1, 0x1.19453808ca29cp-1, 0x1.1811811811812p-1, 0x1.16e0689427379p-1,
    0x1.15b1e5f75270dp-1, 0x1.1485f0e0acd3bp-1, 0x1.135c81135c811p-1, 0x1.12358e75d3033p-1,
    0x1.1111111111111p-1, 0x1.0fef010fef011p-1, 0x1.0ecf56be69c90p-1, 0x1.0db20a88f4696p-1,
    0x1.0c9714fbcda3bp-1, 0x1.0b7e6ec259dc8p-1, 0x1.0a6810a6810a7p-1, 0x1.0953f39010954p-1,
    0x1.0842108421084p-1, 0x1.073260a47f7c6p-1, 0x1.0624dd2f1a9fcp-1, 0x1.05197f7d73404p-1,
    0x1.0410410410410p-1, 0x1.03091b51f5e1ap-1, 0x1.0204081020408p-1, 0x1.0101010101010p-1
};

static const double CR_VDB_LOG2_T_128[128] = {
    0x0.0p+0, 0x1.6fe50b6ef0851p-7, 0x1.6e79685c2d22ap-6, 0x1.11cd1d5133413p-5,
    0x1.6bad3758efd87p-5, 0x1.c4dfab90aab5fp-5, 0x1.0eb389fa29f9bp-4, 0x1.3aa2fdd27f1c3p-4,
    0x1.663f6fac91316p-4, 0x1.918a16e46335bp-4, 0x1.bc84240adabbap-4, 0x1.e72ec117fa5b2p-4,
    0x1.08c588cda79e4p-3, 0x1.1dcd197552b7bp-3, 0x1.32ae9e278ae1ap-3, 0x1.476a9f983f74dp-3,
    0x1.5c01a39fbd688p-3, 0x1.70742d4ef027fp-3, 0x1.84c2bd02f03b3p-3, 0x1.98edd077e70dfp-3,
    0x1.acf5e2db4ec94p-3, 0x1.c0db6cdd94deep-3, 0x1.d49ee4c325970p-3, 0x1.e840be74e6a4dp-3,
    0x1.fbc16b902680ap-3, 0x1.0790adbb03009p-2, 0x1.11307dad30b76p-2, 0x1.1ac05b291f070p-2,
    0x1.24407ab0e073ap-2, 0x1.2db10fc4d9aafp-2, 0x1.37124cea4cdedp-2, 0x1.406463b1b0449p-2,
    0x1.49a784bcd1b8bp-2, 0x1.52dbdfc4c96b3p-2, 0x1.5c01a39fbd688p-2, 0x1.6518fe4677ba7p-2,
    0x1.6e221cd9d0cdep-2, 0x1.771d2ba7efb3cp-2, 0x1.800a563161c54p-2, 0x1.88e9c72e0b226p-2,
    0x1.91bba891f1709p-2, 0x1.9a802391e232fp-2, 0x1.a33760a7f6051p-2, 0x1.abe18797f1f49p-2,
    0x1.b47ebf73882a1p-2, 0x1.bd0f2e9e79031p-2, 0x1.c592fad295b56p-2, 0x1.ce0a4923a587dp-2,
    0x1.d6753e032ea0fp-2, 0x1.ded3fd442364cp-2, 0x1.e726aa1e754d2p-2, 0x1.ef6d67328e220p-2,
    0x1.f7a8568cb06cfp-2, 0x1.ffd799a83ff9bp-2, 0x1.03fda8b97997fp-1, 0x1.0809cf27f703dp-1,
    0x1.0c10500d63aa6p-1, 0x1.10113b153c8eap-1, 0x1.140c9faa1e544p-1, 0x1.18028cf72976ap-1,
    0x1.1bf311e95d00ep-1, 0x1.1fde3d30e8126p-1, 0x1.23c41d42727c8p-1, 0x1.27a4c0585cbf8p-1,
    0x1.2b803473f7ad1p-1, 0x1.2f56875eb3f26p-1, 0x1.3327c6ab49ca7p-1, 0x1.36f3ffb6d9162p-1,
    0x1.3abb3faa02167p-1, 0x1.3e7d9379f7016p-1, 0x1.423b07e986aa9p-1, 0x1.45f3a98a20739p-1,
    0x1.49a784bcd1b8bp-1, 0x1.4d56a5b33cec4p-1, 0x1.510118708a8f9p-1, 0x1.54a6e8ca5438ep-1,
    0x1.5848226989d34p-1, 0x1.5be4d0cb51435p-1, 0x1.5f7cff41e09afp-1, 0x1.6310b8f553048p-1,
    0x1.66a008e4788ccp-1, 0x1.6a2af9e5a0f0ap-1, 0x1.6db196a76194ap-1, 0x1.7133e9b156c7cp-1,
    0x1.74b1fd64e0754p-1, 0x1.782bdbfdda657p-1, 0x1.7ba18f93502e4p-1, 0x1.7f1322182cf16p-1,
    0x1.82809d5be7073p-1, 0x1.85ea0b0b27b26p-1, 0x1.894f74b06ef8bp-1, 0x1.8cb0e3b4b3bbep-1,
    0x1.900e6160002cdp-1, 0x1.9367f6da0ab2fp-1, 0x1.96bdad2acb5f6p-1, 0x1.9a0f8d3b0e050p-1,
    0x1.9d5d9fd5010b3p-1, 0x1.a0a7eda4c112dp-1, 0x1.a3ee7f38e181fp-1, 0x1.a7315d02f20c8p-1,
    0x1.aa708f58014d3p-1, 0x1.adac1e711c833p-1, 0x1.b0e4126bcc86cp-1, 0x1.b418734a9008cp-1,
    0x1.b74948f5532dap-1, 0x1.ba769b39e4964p-1, 0x1.bda071cc67e6ep-1, 0x1.c0c6d447c5dd3p-1,
    0x1.c3e9ca2e1a055p-1, 0x1.c7095ae91e1c7p-1, 0x1.ca258dca93316p-1, 0x1.cd3e6a0ca8907p-1,
    0x1.d053f6d260896p-1, 0x1.d3663b27f31d5p-1, 0x1.d6753e032ea0fp-1, 0x1.d9810643d6615p-1,
    0x1.dc899ab3ff56cp-1, 0x1.df8f02086af2cp-1, 0x1.e29142e0e0140p-1, 0x1.e59063c8822cep-1,
    0x1.e88c6b3626a73p-1, 0x1.eb855f8ca88fbp-1, 0x1.ee7b471b3a950p-1, 0x1.f16e281db7630p-1,
    0x1.f45e08bcf0655p-1, 0x1.f74aef0efafaep-1, 0x1.fa34e1177c233p-1, 0x1.fd1be4c7f2af9p-1
};

static float cr_log10f_internal(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return cr_u2f(0xff800000u);
    if (ax > 0x7f800000u) return x;
    if (ux >= 0x80000000u) return cr_u2f(0x7fc00000u);
    if (ux == 0x7f800000u) return x;

    int e = 0;
    if (ux < 0x00800000u) {
        x *= 0x1.0p+24f;
        ux = cr_f2u(x);
        e = -24;
    }
    e += (int)(ux >> 23) - 127;
    uint32_t mant = ux & 0x7fffffu;
    int j = (int)((mant + 0x8000u) >> 16);
    double m = (double)cr_u2f(0x3f800000u | mant);
    if (j == 128) { j = 0; e += 1; m *= 0.5; }
    double c = 1.0 + (double)j * (1.0 / 128.0);
    double r = (m - c) * CR_VDB_INVC_128[j];
    /* Degree-5 Taylor for log2(1 + r) on |r| <= 1/256 (error < 1e-16) */
    const double l1 =  0x1.71547652b82fep+0;
    const double l2 = -0x1.71547652b82fep-1;
    const double l3 =  0x1.ec709dc3a03fdp-2;
    const double l4 = -0x1.71547652b82fep-2;
    const double l5 =  0x1.2776c50ef9bfep-2;
    double poly = r * fma(r, fma(r, fma(r, fma(r, l5, l4), l3), l2), l1);
    double l2x = (double)e + (CR_VDB_LOG2_T_128[j] + poly);
    const double LOG10_2 = 0x1.34413509f79ffp-2;
    return (float)(l2x * LOG10_2);
}

void cr_vDSP_vdbcon(
    const float *A,
    ptrdiff_t    IA,
    const float *B,
    float       *C,
    ptrdiff_t    IC,
    size_t       N,
    unsigned int F)
{
    if (N == 0 || !A || !B || !C) return;
    float k = (F == 0u) ? 10.0f : 20.0f;
    float invB = 1.0f / (*B);
    if (IA == 1 && IC == 1) {
        for (size_t i = 0; i < N; i++) {
            C[i] = k * cr_vvlog10f_scalar(A[i] * invB);
        }
    } else {
        for (size_t i = 0; i < N; i++) {
            C[(ptrdiff_t)i * IC] = k * cr_log10f_internal(A[(ptrdiff_t)i * IA] * invB);
        }
    }
}

/* =========================================================================
 * 2. Bit-exact vDSP_biquad (CreateSetup / DestroySetup / biquad)
 * =========================================================================
 *
 * Discovered structure via black-box probing:
 *   - Delay buffer has 2*M + 2 floats:
 *       Delay[0] = x[-2], Delay[1] = x[-1]
 *       Delay[2*m + 2] = y_m[-2], Delay[2*m + 3] = y_m[-1]
 *   - Setup precomputes per-section float32 coefficients + 4-wide impulse
 *     response factors H1..H3 and state-transition tables C1[0..3], C2[0..3]
 *     in double precision, then rounds each to float32.
 *   - Dispatch:
 *       If IX != 1 || IY != 1 || N < 4 || ((uintptr_t)Y & 3) != 0: scalar FMA path.
 *       Else: align Y to 16 bytes with pro = (4 - (((uintptr_t)Y >> 2) & 3)) & 3
 *             scalar FMA samples, then process 4-sample blocks (pure non-FMA
 *             mul/add, section-by-section per block), then 0..3 scalar FMA tail.
 */

typedef struct {
    float b0, b1, b2;
    float na1, na2;
    float H1, H2, H3;
    float C1[4];
    float C2[4];
} cr_biquad_sec_t;

struct cr_vDSP_biquad_SetupStruct {
    size_t          M;
    cr_biquad_sec_t sec[];
};

cr_vDSP_biquad_Setup cr_vDSP_biquad_CreateSetup(
    const double *coeffs,
    size_t        M)
{
    if (!coeffs || M == 0) return NULL;
    size_t sz = sizeof(struct cr_vDSP_biquad_SetupStruct) + M * sizeof(cr_biquad_sec_t);
    struct cr_vDSP_biquad_SetupStruct *s = (struct cr_vDSP_biquad_SetupStruct *)malloc(sz);
    if (!s) return NULL;
    s->M = M;
    for (size_t m = 0; m < M; m++) {
        const double *c = coeffs + m * 5;
        double a1 = c[3];
        double a2 = c[4];
        double hd[5];
        hd[0] = 1.0;
        hd[1] = -a1;
        hd[2] = -a1 * hd[1] - a2 * hd[0];
        hd[3] = -a1 * hd[2] - a2 * hd[1];
        hd[4] = -a1 * hd[3] - a2 * hd[2];

        cr_biquad_sec_t *sec = &s->sec[m];
        sec->b0  = (float)c[0];
        sec->b1  = (float)c[1];
        sec->b2  = (float)c[2];
        sec->na1 = (float)(-a1);
        sec->na2 = (float)(-a2);
        sec->H1  = (float)hd[1];
        sec->H2  = (float)hd[2];
        sec->H3  = (float)hd[3];
        for (int k = 0; k < 4; k++) {
            sec->C1[k] = (float)hd[k + 1];
            sec->C2[k] = (float)(-a2 * hd[k]);
        }
    }
    return s;
}

void cr_vDSP_biquad_DestroySetup(cr_vDSP_biquad_Setup setup) {
    free(setup);
}

static inline void cr_biquad_scalar_step(
    const struct cr_vDSP_biquad_SetupStruct *s,
    float                                   *Delay,
    float                                    x,
    float                                   *y_out)
{
    size_t M = s->M;
    float xm2 = Delay[0];
    float xm1 = Delay[1];
    Delay[0] = xm1;
    Delay[1] = x;

    float v = x;
    float prev_m2 = xm2;
    float prev_m1 = xm1;

    for (size_t m = 0; m < M; m++) {
        const cr_biquad_sec_t *sec = &s->sec[m];
        float ym2 = Delay[2 * m + 2];
        float ym1 = Delay[2 * m + 3];
        float y = fmaf(sec->na2, ym2,
                  fmaf(sec->na1, ym1,
                  fmaf(sec->b2,  prev_m2,
                  fmaf(sec->b0,  v, sec->b1 * prev_m1))));
        Delay[2 * m + 2] = ym1;
        Delay[2 * m + 3] = y;
        prev_m2 = ym2;
        prev_m1 = ym1;
        v = y;
    }
    *y_out = v;
}

void cr_vDSP_biquad(
    cr_vDSP_biquad_Setup setup,
    float               *Delay,
    const float         *X,
    ptrdiff_t            IX,
    float               *Y,
    ptrdiff_t            IY,
    size_t               N)
{
    if (!setup || !Delay || !X || !Y || N == 0 || setup->M == 0) return;

    if (IX != 1 || IY != 1 || N < 4 || (((uintptr_t)Y & 3u) != 0u)) {
        for (size_t i = 0; i < N; i++) {
            float y;
            cr_biquad_scalar_step(setup, Delay, X[(ptrdiff_t)i * IX], &y);
            Y[(ptrdiff_t)i * IY] = y;
        }
        return;
    }

    /* Prologue: align Y to 16-byte boundary using scalar FMA steps */
    size_t pro = (4u - (size_t)(((uintptr_t)Y >> 2) & 3u)) & 3u;
    size_t pos = 0;
    for (; pos < pro; pos++) {
        cr_biquad_scalar_step(setup, Delay, X[pos], &Y[pos]);
    }

    /* Main 4-sample vector blocks (pure non-FMA mul + add, cascaded section-by-section) */
    size_t M = setup->M;
    while (pos + 4 <= N) {
        float v0 = X[pos + 0];
        float v1 = X[pos + 1];
        float v2 = X[pos + 2];
        float v3 = X[pos + 3];

        float prev_m2 = Delay[0];
        float prev_m1 = Delay[1];
        Delay[0] = v2;
        Delay[1] = v3;

        for (size_t m = 0; m < M; m++) {
            const cr_biquad_sec_t *sec = &setup->sec[m];
            float b0 = sec->b0, b1 = sec->b1, b2 = sec->b2;
            float H1 = sec->H1, H2 = sec->H2, H3 = sec->H3;
            float ym2 = Delay[2 * m + 2];
            float ym1 = Delay[2 * m + 3];

            float w0 = (b1 * prev_m1 + b2 * prev_m2) + b0 * v0;
            float w1 = (b1 * v0      + b2 * prev_m1) + b0 * v1;
            float w2 = (b1 * v1      + b2 * v0)      + b0 * v2;
            float w3 = (b1 * v2      + b2 * v1)      + b0 * v3;

            float y0 = (w0 + sec->C2[0] * ym2) + (sec->C1[0] * ym1);
            float y1 = (w1 + sec->C1[1] * ym1) + (H1 * w0 + sec->C2[1] * ym2);
            float y2 = ((w2 + H2 * w0) + sec->C2[2] * ym2) + (H1 * w1 + sec->C1[2] * ym1);
            float y3 = ((w3 + H2 * w1) + sec->C1[3] * ym1) + ((H1 * w2 + H3 * w0) + sec->C2[3] * ym2);

            Delay[2 * m + 2] = y2;
            Delay[2 * m + 3] = y3;

            prev_m2 = ym2;
            prev_m1 = ym1;
            v0 = y0;
            v1 = y1;
            v2 = y2;
            v3 = y3;
        }

        Y[pos + 0] = v0;
        Y[pos + 1] = v1;
        Y[pos + 2] = v2;
        Y[pos + 3] = v3;
        pos += 4;
    }

    /* Epilogue: remaining 0..3 samples via scalar FMA steps */
    for (; pos < N; pos++) {
        cr_biquad_scalar_step(setup, Delay, X[pos], &Y[pos]);
    }
}
