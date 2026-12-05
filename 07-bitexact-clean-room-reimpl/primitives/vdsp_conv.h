/*
 * vdsp_conv.h — Clean-room bit-exact portable C reimplementation of
 * Apple Accelerate's vDSP_dotpr and vDSP_conv (arm64 / macOS).
 *
 * Zero Accelerate.framework dependencies; pure ISO C99 + explicit fmaf()
 * with STDC FP_CONTRACT OFF. Matches Apple Accelerate bit-for-bit
 * (0 ULP, memcmp == 0) across all lengths, filter sizes, strides,
 * buffer alignments, and signed-zero edge cases.
 */

#ifndef CR_VDSP_CONV_H
#define CR_VDSP_CONV_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Single-precision vector dot product:
 *   *C = sum_{i = 0}^{N - 1} A[i * IA] * B[i * IB]
 */
void cr_vDSP_dotpr(const float *A, ptrdiff_t IA,
                   const float *B, ptrdiff_t IB,
                   float *C, size_t N);

/*
 * Single-precision 1-D correlation / convolution:
 *   C[n * IC] = sum_{p = 0}^{P - 1} A[(n + p) * IA] * F[p * IF]
 * for n = 0 .. N - 1.
 *
 * Use IF = +1 for correlation and IF = -1 (with F pointing to the last
 * filter tap) for convolution.
 */
void cr_vDSP_conv(const float *A, ptrdiff_t IA,
                  const float *F, ptrdiff_t IF,
                  float *C, ptrdiff_t IC,
                  size_t N, size_t P);

#ifdef __cplusplus
}
#endif

#endif /* CR_VDSP_CONV_H */
