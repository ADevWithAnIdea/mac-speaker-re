/*
 * vdsp_dbl.h — Clean-room, portable, zero-Accelerate-dependency ISO C99
 * reimplementation of Apple Accelerate / vDSP primitives:
 *   - cr_vDSP_svesq               (single-precision sum of squares)
 *   - cr_vDSP_biquad_CreateSetupD / DestroySetupD / cr_vDSP_biquadD
 *                                 (double-precision cascaded biquad IIR)
 *   - cr_vDSP_dotprD              (double-precision dot product)
 *   - cr_vDSP_convD               (double-precision 1-D correlation/convolution)
 *
 * Strictly derived via black-box probing against public Accelerate APIs.
 * Bit-exact (0 ULP, memcmp == 0) against native macOS arm64 Accelerate across
 * lengths, filter sizes, section counts, strides, alignments, in-place /
 * out-of-place buffers, and signed-zero edge cases.
 */

#ifndef CR_VDSP_DBL_H
#define CR_VDSP_DBL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* 1. Single-precision sum of squares (vDSP_svesq)                           */
/* ========================================================================= */

/*
 * Computes *C = sum_{i = 0}^{N - 1} A[i * IA]^2.
 */
void cr_vDSP_svesq(const float *A, ptrdiff_t IA,
                   float *C, size_t N);

/* ========================================================================= */
/* 2. Double-precision cascaded biquad IIR (vDSP_biquadD)                    */
/* ========================================================================= */

struct cr_vDSP_biquad_SetupStructD;
typedef struct cr_vDSP_biquad_SetupStructD *cr_vDSP_biquad_SetupD;

/*
 * Create a double-precision cascaded biquad setup with M sections.
 *
 * Coefficients layout: 5 * M doubles ordered by section:
 *   Coefficients[5 * m + {0:b0, 1:b1, 2:b2, 3:a1, 4:a2}]
 * representing transfer function:
 *   H_m(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)
 */
cr_vDSP_biquad_SetupD cr_vDSP_biquad_CreateSetupD(
    const double *Coefficients,
    size_t        M);

/* Free a setup created by cr_vDSP_biquad_CreateSetupD (NULL is a safe no-op). */
void cr_vDSP_biquad_DestroySetupD(cr_vDSP_biquad_SetupD Setup);

/*
 * Filter N double-precision samples through M cascaded biquad sections.
 *
 * Delay layout: 2 * M + 2 doubles storing DF-I cascade history:
 *   Delay[2*m], Delay[2*m+1]   = x[n-2], x[n-1] entering section m
 *   Delay[2*M], Delay[2*M+1]   = y[n-2], y[n-1] exiting section M-1
 * Delay is updated in place on exit. In-place operation (X == Y) is supported.
 */
void cr_vDSP_biquadD(
    cr_vDSP_biquad_SetupD Setup,
    double               *Delay,
    const double         *X,
    ptrdiff_t             IX,
    double               *Y,
    ptrdiff_t             IY,
    size_t                N);

/* ========================================================================= */
/* 3. Double-precision dot product & convolution (vDSP_dotprD, vDSP_convD)   */
/* ========================================================================= */

/*
 * Double-precision vector dot product:
 *   *C = sum_{i = 0}^{N - 1} A[i * IA] * B[i * IB]
 */
void cr_vDSP_dotprD(const double *A, ptrdiff_t IA,
                    const double *B, ptrdiff_t IB,
                    double *C, size_t N);

/*
 * Double-precision 1-D correlation / convolution:
 *   C[n * IC] = sum_{p = 0}^{P - 1} A[(n + p) * IA] * F[p * IF]
 * for n = 0 .. N - 1.
 *
 * Use IF = +1 for correlation and IF = -1 (with F pointing to the last
 * filter tap) for convolution.
 */
void cr_vDSP_convD(const double *A, ptrdiff_t IA,
                   const double *F, ptrdiff_t IF,
                   double *C, ptrdiff_t IC,
                   size_t N, size_t P);

#ifdef __cplusplus
}
#endif

#endif /* CR_VDSP_DBL_H */
