/*
 * vdsp_fft.h — Clean-room bit-exact portable C99 reimplementation of
 * Apple Accelerate's real & complex FFT / DFT routines (arm64 / macOS):
 *   - vDSP_fft_zip   (M = 4, 8, 16, 32, 64, 128; also 256, 512 unaligned)
 *   - vDSP_fft_zrip  (N = 8, 16, 32, 64, 128, 256; FWD & INV, any alignment)
 *   - vDSP_DFT_zop   (M = 320, 512; 64-byte-aligned AMX path, FWD & INV)
 *   - vDSP_DFT_zrop  (N = 640, 1024; 64-byte-aligned AMX path, FWD & INV;
 *                     also N = 8, 32, 64, 128, 256)
 *
 * Zero Accelerate.framework dependencies; pure ISO C99 + explicit fmaf()
 * with STDC FP_CONTRACT OFF. Matches Apple Accelerate bit-for-bit
 * (0 ULP, memcmp == 0).
 */

#ifndef CR_VDSP_FFT_H
#define CR_VDSP_FFT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    CR_FFT_FORWARD = +1,
    CR_FFT_INVERSE = -1
};

typedef struct {
    float *realp;
    float *imagp;
} cr_DSPSplitComplex;

/*
 * In-place 1-D complex FFT (split-complex):
 *   Matches Apple Accelerate's vDSP_fft_zip for log2N in [2..7] (M = 4..128)
 *   at all alignments, and log2N in [8..9] (M = 256, 512) on the non-64B-aligned
 *   NEON/FMA path.
 *   direction: CR_FFT_FORWARD (+1) or CR_FFT_INVERSE (-1).
 */
void cr_vDSP_fft_zip(const cr_DSPSplitComplex *C, ptrdiff_t IC,
                     unsigned int log2N, int direction);

/*
 * In-place 1-D real FFT (packed split-complex):
 *   Input length N = 1 << log2N, stored as N/2 even samples in C->realp
 *   and N/2 odd samples in C->imagp with stride IC.
 *   Forward output is scaled by 2, with DC in C->realp[0] and Nyquist in C->imagp[0].
 *   Matches Apple Accelerate's vDSP_fft_zrip bit-for-bit (0 ULP) for
 *   log2N in [3..8] (N = 8, 16, 32, 64, 128, 256), FWD & INV, any alignment.
 */
void cr_vDSP_fft_zrip(const cr_DSPSplitComplex *C, ptrdiff_t IC,
                      unsigned int log2N, int direction);

/*
 * Out-of-place (or in-place) 1-D complex DFT (split-complex):
 *   Matches Apple Accelerate's 64-byte-aligned vDSP_DFT_zop bit-for-bit (0 ULP)
 *   for N = 320 (16 x 20) and N = 512 (16 x 32), FWD & INV.
 */
void cr_vDSP_DFT_zop(const float *Ir, const float *Ii,
                     float *Or, float *Oi,
                     size_t N, int direction);

/*
 * Out-of-place (or in-place) 1-D real DFT (packed split-complex):
 *   Input/output arrays have N/2 floats each (even/odd in time domain;
 *   packed DC/Nyquist + bins 1..N/2-1 in frequency domain, forward scaled by 2).
 *   Matches Apple Accelerate's 64-byte-aligned vDSP_DFT_zrop bit-for-bit (0 ULP)
 *   for N = 640 (5 * 2^7) and N = 1024 (2^10), FWD & INV, as well as
 *   N = 8, 32, 64, 128, 256.
 */
void cr_vDSP_DFT_zrop(const float *Ir, const float *Ii,
                      float *Or, float *Oi,
                      size_t N, int direction);

#ifdef __cplusplus
}
#endif

#endif /* CR_VDSP_FFT_H */
