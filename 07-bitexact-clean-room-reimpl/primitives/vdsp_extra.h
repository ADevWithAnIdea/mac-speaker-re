/*
 * vdsp_extra.h — Clean-room bit-exact portable ISO C99 reimplementation of
 * the remaining macOS ARM64 Accelerate vDSP primitives used in the speaker stack:
 *   - vDSP_vdbcon  (plus scalar/vector vvlog2f & vvlog10f: 0 / 2^32 diffs)
 *   - vDSP_biquad  (CreateSetup / DestroySetup / biquad: 0 ULP, memcmp == 0
 *                   on both output buffer and delay state)
 *
 * Zero Apple framework or libm transcendental dependencies; pure ISO C99
 * with STDC FP_CONTRACT OFF and explicit fma()/fmaf().
 *
 * Strictly derived via black-box probing against public Accelerate APIs.
 */

#ifndef CR_VDSP_EXTRA_H
#define CR_VDSP_EXTRA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bit-exact (0 / 2^32) scalar element function for Apple Accelerate vvlog2f. */
float cr_vvlog2f_scalar(float x);

/* Bit-exact (0 / 2^32) scalar element function for Apple Accelerate vvlog10f. */
float cr_vvlog10f_scalar(float x);

/* Bit-exact (0 / 2^32) vector drop-in for Apple Accelerate vvlog10f(out, in, n).
 * Safe when out == in (in-place). */
void cr_vvlog10f(float *out, const float *in, const int *n);

/* Clean-room drop-in for Apple Accelerate vDSP_vdbcon:
 *   C[i * IC] = ((F == 0) ? 10.0f : 20.0f) * log10(A[i * IA] / (*B))
 * Bit-exact (0 ULP / memcmp == 0) on unit-stride (IA == 1 && IC == 1) via
 * cr_vvlog10f_scalar, and matches libSystem log10f on non-unit strides.
 * Safe when C == A (in-place) with IA == IC.
 */
void cr_vDSP_vdbcon(
    const float *A,
    ptrdiff_t    IA,
    const float *B,
    float       *C,
    ptrdiff_t    IC,
    size_t       N,
    unsigned int F);

/* Opaque cascaded single-channel biquad setup handle (vDSP_biquad_Setup). */
struct cr_vDSP_biquad_SetupStruct;
typedef struct cr_vDSP_biquad_SetupStruct *cr_vDSP_biquad_Setup;

/* Create a cascaded single-channel biquad filter setup for M sections.
 * coeffs layout: M * 5 doubles:
 *   coeffs[m * 5 + {0:b0, 1:b1, 2:b2, 3:a1, 4:a2}]
 * representing transfer function per section:
 *   H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)
 * Returns NULL if coeffs is NULL, M == 0, or on allocation failure.
 */
cr_vDSP_biquad_Setup cr_vDSP_biquad_CreateSetup(
    const double *coeffs,
    size_t        M);

/* Free a setup created by cr_vDSP_biquad_CreateSetup (NULL is a safe no-op). */
void cr_vDSP_biquad_DestroySetup(cr_vDSP_biquad_Setup setup);

/* Bit-exact (0 ULP / memcmp == 0 on both Y and Delay) drop-in for macOS ARM64
 * Accelerate vDSP_biquad.
 *
 * Delay buffer length: 2 * M + 2 floats:
 *   Delay[0] = x[-2], Delay[1] = x[-1]
 *   Delay[2*m + 2] = y_m[-2], Delay[2*m + 3] = y_m[-1]  (for section m = 0..M-1)
 *
 * Safe when Y == X (in-place) with IX == IY.
 */
void cr_vDSP_biquad(
    cr_vDSP_biquad_Setup setup,
    float               *Delay,
    const float         *X,
    ptrdiff_t            IX,
    float               *Y,
    ptrdiff_t            IY,
    size_t               N);

#ifdef __cplusplus
}
#endif

#endif /* CR_VDSP_EXTRA_H */
