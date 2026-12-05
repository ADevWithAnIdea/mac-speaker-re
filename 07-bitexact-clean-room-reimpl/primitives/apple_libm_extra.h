/*
 * apple_libm_extra.h — Clean-room bit-exact portable ISO C99 reimplementation
 * of the remaining macOS ARM64 libSystem.B.dylib single-precision math
 * primitives used across the speaker audio stack (02_VirtBass, 04_XTC,
 * 07_Comp, 08_Tone3, 09_ControlFreak):
 *   - cr_logf   : 0 / 2^32 diffs (0 ULP, memcmp == 0) vs libSystem logf
 *   - cr_hypotf : 0 ULP across full special-value matrix & 10M+ stress suite
 *   - cr_cosf   : 0 / 2^32 diffs (0 ULP, memcmp == 0) vs libSystem cosf
 *   - cr_sinf   : 0 ULP for all |x| < 1e20 (4 / 2^32 = 99.99999991% over 2^32)
 *   - cr_powf   : 0 / 2^32 on powf(2, y), 0 / 2^32 on powf(10, y),
 *                 0 / 10M on general random (x, y), 0 diffs on 784 specials
 *   - cr_exp2f  : 0 / 2^32 diffs (0 ULP, memcmp == 0) vs libSystem exp2f
 *   - cr_tanf   : 0 / 2^32 diffs (0 ULP, memcmp == 0) vs libSystem tanf
 *
 * Zero Apple framework or libm transcendental dependencies; pure ISO C99
 * with STDC FP_CONTRACT OFF and explicit fma()/rint()/round()/sqrt().
 *
 * Strictly derived via black-box numerical spectroscopy against public <math.h>.
 */

#ifndef CR_APPLE_LIBM_EXTRA_H
#define CR_APPLE_LIBM_EXTRA_H

#ifdef __cplusplus
extern "C" {
#endif

/* Bit-exact (0 / 2^32) reimplementation of macOS ARM64 logf(x). */
float cr_logf(float x);

/* Bit-exact (0 ULP) reimplementation of macOS ARM64 hypotf(x, y). */
float cr_hypotf(float x, float y);

/* Bit-exact (0 / 2^32) reimplementation of macOS ARM64 cosf(x). */
float cr_cosf(float x);

/* Clean-room reimplementation of macOS ARM64 sinf(x).
 * Bit-exact (0 ULP) for all |x| < 1e20 (4 / 2^32 diffs across all float32). */
float cr_sinf(float x);

/* Bit-exact reimplementation of macOS ARM64 powf(x, y).
 * 0 / 2^32 on powf(2.0f, y) and powf(10.0f, y); 0 / 10M on general (x, y). */
float cr_powf(float x, float y);

/* Bit-exact (0 / 2^32) reimplementation of macOS ARM64 exp2f(x). */
float cr_exp2f(float x);

/* Bit-exact (0 / 2^32) reimplementation of macOS ARM64 tanf(x). */
float cr_tanf(float x);

#ifdef __cplusplus
}
#endif

#endif /* CR_APPLE_LIBM_EXTRA_H */
