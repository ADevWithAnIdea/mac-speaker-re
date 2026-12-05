/* Portable, zero-Accelerate-dependency clean-room C implementation of
 * single-precision multi-channel cascaded biquad IIR filtering (`vDSP_biquadm`).
 *
 * Bit-exact (0 ULP / memcmp == 0) with macOS ARM64 Accelerate `vDSP_biquadm`
 * across all channel counts, section counts, block sizes (including bs = 1),
 * strides (planar, interleaved, arbitrary non-unit), in-place / out-of-place,
 * dynamic coefficient updates, target interpolation, and active filter masks.
 *
 * Strictly derived via black-box probing against public Accelerate APIs.
 */

#ifndef CR_VDSP_BIQUADM_H
#define CR_VDSP_BIQUADM_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct cr_vDSP_biquadm_SetupStruct;
typedef struct cr_vDSP_biquadm_SetupStruct *cr_vDSP_biquadm_Setup;

/* Create a multi-channel cascaded biquad filter setup.
 *
 * coeffs layout: num_sections * num_channels * 5 doubles, ordered by section
 * then channel:
 *   coeffs[(sec * num_channels + ch) * 5 + {0:b0, 1:b1, 2:b2, 3:a1, 4:a2}]
 * representing transfer function:
 *   H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)
 *
 * All delay states are initialized to zero and all sections are active.
 * Returns NULL if coeffs is NULL, num_sections == 0, num_channels == 0, or OOM.
 */
cr_vDSP_biquadm_Setup cr_vDSP_biquadm_CreateSetup(
    const double *coeffs,
    size_t        num_sections,
    size_t        num_channels);

/* Free a setup created by cr_vDSP_biquadm_CreateSetup (NULL is a safe no-op). */
void cr_vDSP_biquadm_DestroySetup(cr_vDSP_biquadm_Setup setup);

/* Reset all delay states in setup to +0.0f. */
void cr_vDSP_biquadm_ResetState(cr_vDSP_biquadm_Setup setup);

/* Copy delay states from src to dest (must have matching sections & channels). */
void cr_vDSP_biquadm_CopyState(
    cr_vDSP_biquadm_Setup                     dest,
    const struct cr_vDSP_biquadm_SetupStruct *src);

/* Update a sub-grid [start_sec .. start_sec+nsec-1] x [start_chn .. start_chn+nchn-1]
 * of coefficients in double precision.
 * coeffs layout: nsec * nchn * 5 doubles: coeffs[(s * nchn + c) * 5 + k].
 */
void cr_vDSP_biquadm_SetCoefficientsDouble(
    cr_vDSP_biquadm_Setup setup,
    const double         *coeffs,
    size_t                start_sec,
    size_t                start_chn,
    size_t                nsec,
    size_t                nchn);

/* Same as SetCoefficientsDouble, accepting float32 coefficients. */
void cr_vDSP_biquadm_SetCoefficientsSingle(
    cr_vDSP_biquadm_Setup setup,
    const float          *coeffs,
    size_t                start_sec,
    size_t                start_chn,
    size_t                nsec,
    size_t                nchn);

/* Set target coefficients for exponential per-sample interpolation:
 *   c[n+1] = c[n] + (1 - interp_rate) * (target - c[n])
 * snapping to target once |target - c| < interp_threshold for all 5 coeffs.
 */
void cr_vDSP_biquadm_SetTargetsDouble(
    cr_vDSP_biquadm_Setup setup,
    const double         *targets,
    float                 interp_rate,
    float                 interp_threshold,
    size_t                start_sec,
    size_t                start_chn,
    size_t                nsec,
    size_t                nchn);

/* Same as SetTargetsDouble, accepting float32 target coefficients. */
void cr_vDSP_biquadm_SetTargetsSingle(
    cr_vDSP_biquadm_Setup setup,
    const float          *targets,
    float                 interp_rate,
    float                 interp_threshold,
    size_t                start_sec,
    size_t                start_chn,
    size_t                nsec,
    size_t                nchn);

/* Enable or disable each section (length = num_sections).
 * Inactive sections are bypassed while preserving their delay states.
 */
void cr_vDSP_biquadm_SetActiveFilters(
    cr_vDSP_biquadm_Setup setup,
    const bool           *filter_states);

/* Filter N samples across all num_channels channels.
 * X[c] points to channel c input with element stride IX.
 * Y[c] points to channel c output with element stride IY.
 * In-place operation (Y[c] == X[c]) and cross-channel aliasing are supported.
 */
void cr_vDSP_biquadm(
    cr_vDSP_biquadm_Setup setup,
    const float *const   *X,
    ptrdiff_t             IX,
    float *const         *Y,
    ptrdiff_t             IY,
    size_t                N);

#ifdef __cplusplus
}
#endif

#endif /* CR_VDSP_BIQUADM_H */
