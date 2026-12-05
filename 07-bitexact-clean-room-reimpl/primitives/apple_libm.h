/*
 * apple_libm.h — Clean-room bit-exact portable ISO C99 reimplementation of
 * Apple Silicon (arm64 / macOS) libSystem.B.dylib & Accelerate vecLib
 * single-precision math primitives.
 *
 * Zero Apple framework or libm transcendental dependencies; pure ISO C99
 * with STDC FP_CONTRACT OFF and explicit fma()/fmaf()/rint()/rintf().
 *
 * Exhaustive IEEE-754 float32 verification (all 2^32 = 4,294,967,296 inputs):
 *   - cr_expf          : 0 / 2^32 diffs (0 ULP, memcmp == 0) vs libSystem expf
 *   - cr_tanhf         : 0 / 2^32 diffs (0 ULP, memcmp == 0) vs libSystem tanhf
 *   - cr_vvtanhf       : 0 / 2^32 diffs (0 ULP, memcmp == 0) vs Accelerate vvtanhf
 *   - cr_log10f        : 0 / 2^32 diffs vs correctly-rounded (float)log10((double)x);
 *                        510 / 2^32 (0.000012%, max 0.5012 ULP) vs libSystem log10f
 */

#ifndef CR_APPLE_LIBM_H
#define CR_APPLE_LIBM_H

#ifdef __cplusplus
extern "C" {
#endif

/* Bit-exact (0 / 2^32) reimplementation of macOS arm64 expf(x). */
float cr_expf(float x);

/* Bit-exact (0 / 2^32) reimplementation of macOS arm64 tanhf(x). */
float cr_tanhf(float x);

/* Bit-exact (0 / 2^32) scalar element function for Apple Accelerate vvtanhf. */
float cr_vvtanhf_scalar(float x);

/* Bit-exact (0 / 2^32) vector drop-in for Apple Accelerate vvtanhf(out, in, n).
 * Safe when out == in (in-place). */
void cr_vvtanhf(float *out, const float *in, const int *n);

/* Clean-room double-precision table+polynomial log10f(x).
 * Correctly rounded (0 diffs vs (float)log10((double)x)) over all 2^32 inputs;
 * matches macOS arm64 log10f on 99.999988% of all 2^32 inputs (max 0.5012 ULP). */
float cr_log10f(float x);

#ifdef __cplusplus
}
#endif

#endif /* CR_APPLE_LIBM_H */
