/* Scratch C test for exact vDSP_fft_zrip overlap-save / overlap-add convolver matching XTC. */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Test overlap-save with 1024-pt real FFT (vDSP_fft_zrip), ring/shift buffer of length buf_len (e.g. 640),
 * filter h_same, h_cross of length h_len (e.g. 96 or 512).
 *
 * Variants to test:
 *   mode 0: vDSP_fft_zrip (forward) + vDSP_zvmul (+ vDSP_zvadd) + vDSP_fft_zrip (inverse) + vDSP_vsmul(1/(2*N))
 *   mode 1: filter H pre-scaled by 1/(2*N) (so no post-IFFT vsmul!)
 *   mode 2: filter H pre-scaled by 0.5/N vs 0.25/N, DC/Nyquist handling (zvmul vs separate DC/Nyquist!)
 *   mode 3: vDSP_fft_zrop (out-of-place)
 *   mode 4: separate L*H_same + R*H_cross in time domain vs frequency domain (adding spectra before IFFT!)
 */

static void cpx_mul_packed(const DSPSplitComplex *A, const DSPSplitComplex *B, DSPSplitComplex *C, size_t n2) {
    /* Packed real-FFT format: bin 0 has DC in realp[0] and Nyquist in imagp[0]! */
    C->realp[0] = A->realp[0] * B->realp[0];
    C->imagp[0] = A->imagp[0] * B->imagp[0];
    for (size_t k = 1; k < n2; k++) {
        float ar = A->realp[k], ai = A->imagp[k];
        float br = B->realp[k], bi = B->imagp[k];
        C->realp[k] = ar * br - ai * bi;
        C->imagp[k] = ar * bi + ai * br;
    }
}

static void cpx_mul_vdsp_zvmul(const DSPSplitComplex *A, const DSPSplitComplex *B, DSPSplitComplex *C, size_t n2) {
    /* Note: vDSP_zvmul multiplies bin 0 as complex too unless fixed! Check both! */
    vDSP_zvmul(A, 1, B, 1, C, 1, n2, 1);
    C->realp[0] = A->realp[0] * B->realp[0];
    C->imagp[0] = A->imagp[0] * B->imagp[0];
}

void test_xtc_ols_1024(
    const float *inL, const float *inR,
    float *outL, float *outR,
    size_t n_frames, size_t block_size,
    size_t buf_len,     /* e.g., 640 */
    size_t pad_front,   /* 0: [hist | curr | zeros], 1: [zeros | hist | curr] */
    const float *h_same, const float *h_cross, size_t h_len,
    int mode            /* bit0: add_in_freq, bit1: scale_H_not_out, bit2: use_vdsp_zvmul, bit3: use_zrop, bit4: scale_1_over_2N_twice */
) {
    const size_t N = 1024;
    const size_t N2 = N / 2;
    const vDSP_Length log2n = 10;
    FFTSetup setup = vDSP_create_fftsetup(log2n, FFT_RADIX2);

    float *hs_r = (float *)calloc(N2, sizeof(float));
    float *hs_i = (float *)calloc(N2, sizeof(float));
    float *hc_r = (float *)calloc(N2, sizeof(float));
    float *hc_i = (float *)calloc(N2, sizeof(float));
    float *tmp = (float *)calloc(N, sizeof(float));

    DSPSplitComplex Hs = { hs_r, hs_i };
    DSPSplitComplex Hc = { hc_r, hc_i };

    /* Transform h_same */
    memset(tmp, 0, N * sizeof(float));
    memcpy(tmp, h_same, h_len * sizeof(float));
    vDSP_ctoz((const DSPComplex *)tmp, 2, &Hs, 1, N2);
    vDSP_fft_zrip(setup, &Hs, 1, log2n, FFT_FORWARD);

    /* Transform h_cross */
    memset(tmp, 0, N * sizeof(float));
    memcpy(tmp, h_cross, h_len * sizeof(float));
    vDSP_ctoz((const DSPComplex *)tmp, 2, &Hc, 1, N2);
    vDSP_fft_zrip(setup, &Hc, 1, log2n, FFT_FORWARD);

    float inv2N = 1.0f / (float)(2 * N);
    float inv4N = 1.0f / (float)(4 * N);
    /* Wait: vDSP_fft_zrip forward has scale 2, inverse has scale 1 -> roundtrip scale is 2*N!
     * Product of two forward zrip's has scale 4, so IFFT has scale 4*N?
     * Let's verify: forward(x) = 2 * DFT(x), forward(h) = 2 * DFT(h),
     * product = 4 * DFT(x)*DFT(h), inverse(product) = 4 * N * (x * h)!
     * Wait: vDSP_fft_zrip inverse is sum_k X[k] e^{+j2pikn/N} (scale 1, NO 1/N)!
     * Wait: Apple docs say: forward zrip scales by 2, inverse zrip scales by 1 -> forward(x)*forward(h) has factor 4, inverse gives 4*N*(x*h)?
     * Actually let's check: forward of delta[0]=1 gives realp[k]=2, imagp[k]=0 (Wait: realp[0]=2, imagp[0]=2).
     * Wait: ctoz packs even->real, odd->imag. Forward zrip on [1,0,0,...] gives real=2, imag=0 (and imag[0]=2).
     * Product of two [1,0,...] gives real=4, imag[0]=4.
     * Inverse zrip of real=4, imag[0]=4 gives [4*N, 0, ...]? Wait: inverse zrip divides by 2? No, roundtrip of forward+inverse = 2*N!
     * So forward = 2, inverse = N -> product of two forwards = 4, inverse = 4*N!
     * Wait: if roundtrip of forward+inverse is 2*N, then (forward_scale * inverse_scale) = 2*N.
     * Actually forward_scale = 2, inverse_scale = N (since unnormalized IDFT has factor N)!
     * Let's scale by 0.5 during forward of H (or scale H by 1/(4*N))! Let's check both!
     */
    int add_in_freq = (mode & 1) != 0;
    int scale_H = (mode & 2) != 0;
    int use_zvmul = (mode & 4) != 0;
    int use_zrop = (mode & 8) != 0;
    int half_H = (mode & 16) != 0; /* scale H by 0.5, then output by 1/(2*N) */

    if (scale_H) {
        vDSP_vsmul(hs_r, 1, &inv4N, hs_r, 1, N2);
        vDSP_vsmul(hs_i, 1, &inv4N, hs_i, 1, N2);
        vDSP_vsmul(hc_r, 1, &inv4N, hc_r, 1, N2);
        vDSP_vsmul(hc_i, 1, &inv4N, hc_i, 1, N2);
    } else if (half_H) {
        float half = 0.5f;
        vDSP_vsmul(hs_r, 1, &half, hs_r, 1, N2);
        vDSP_vsmul(hs_i, 1, &half, hs_i, 1, N2);
        vDSP_vsmul(hc_r, 1, &half, hc_r, 1, N2);
        vDSP_vsmul(hc_i, 1, &half, hc_i, 1, N2);
    }

    float *ringL = (float *)calloc(buf_len, sizeof(float));
    float *ringR = (float *)calloc(buf_len, sizeof(float));

    float *xl_r = (float *)calloc(N2, sizeof(float));
    float *xl_i = (float *)calloc(N2, sizeof(float));
    float *xr_r = (float *)calloc(N2, sizeof(float));
    float *xr_i = (float *)calloc(N2, sizeof(float));
    float *t1_r = (float *)calloc(N2, sizeof(float));
    float *t1_i = (float *)calloc(N2, sizeof(float));
    float *t2_r = (float *)calloc(N2, sizeof(float));
    float *t2_i = (float *)calloc(N2, sizeof(float));
    float *yl_r = (float *)calloc(N2, sizeof(float));
    float *yl_i = (float *)calloc(N2, sizeof(float));
    float *yr_r = (float *)calloc(N2, sizeof(float));
    float *yr_i = (float *)calloc(N2, sizeof(float));
    float *out_tmp1 = (float *)calloc(N, sizeof(float));
    float *out_tmp2 = (float *)calloc(N, sizeof(float));

    DSPSplitComplex XL = { xl_r, xl_i }, XR = { xr_r, xr_i };
    DSPSplitComplex T1 = { t1_r, t1_i }, T2 = { t2_r, t2_i };
    DSPSplitComplex YL = { yl_r, yl_i }, YR = { yr_r, yr_i };

    size_t pos = 0;
    while (pos < n_frames) {
        size_t n_req = (n_frames - pos) < block_size ? (n_frames - pos) : block_size;
        /* Internal chunking to <= 512 */
        size_t off = 0;
        while (off < n_req) {
            size_t n = (n_req - off) > 512 ? 512 : (n_req - off);
            /* Shift ring left by n and append new samples */
            memmove(ringL, ringL + n, (buf_len - n) * sizeof(float));
            memmove(ringR, ringR + n, (buf_len - n) * sizeof(float));
            memcpy(ringL + (buf_len - n), inL + pos + off, n * sizeof(float));
            memcpy(ringR + (buf_len - n), inR + pos + off, n * sizeof(float));

            size_t dst_off = pad_front ? (N - buf_len) : 0;
            size_t read_off = dst_off + (buf_len - n);

            /* Forward FFT L */
            memset(tmp, 0, N * sizeof(float));
            memcpy(tmp + dst_off, ringL, buf_len * sizeof(float));
            vDSP_ctoz((const DSPComplex *)tmp, 2, &XL, 1, N2);
            if (use_zrop) {
                vDSP_fft_zrop(setup, &XL, 1, &T1, 1, log2n, FFT_FORWARD);
                memcpy(xl_r, t1_r, N2 * sizeof(float));
                memcpy(xl_i, t1_i, N2 * sizeof(float));
            } else {
                vDSP_fft_zrip(setup, &XL, 1, log2n, FFT_FORWARD);
            }

            /* Forward FFT R */
            memset(tmp, 0, N * sizeof(float));
            memcpy(tmp + dst_off, ringR, buf_len * sizeof(float));
            vDSP_ctoz((const DSPComplex *)tmp, 2, &XR, 1, N2);
            if (use_zrop) {
                vDSP_fft_zrop(setup, &XR, 1, &T1, 1, log2n, FFT_FORWARD);
                memcpy(xr_r, t1_r, N2 * sizeof(float));
                memcpy(xr_i, t1_i, N2 * sizeof(float));
            } else {
                vDSP_fft_zrip(setup, &XR, 1, log2n, FFT_FORWARD);
            }

            float out_scale = scale_H ? 1.0f : (half_H ? inv2N : inv4N);

            if (add_in_freq) {
                if (use_zvmul) {
                    cpx_mul_vdsp_zvmul(&XL, &Hs, &T1, N2);
                    cpx_mul_vdsp_zvmul(&XR, &Hc, &T2, N2);
                } else {
                    cpx_mul_packed(&XL, &Hs, &T1, N2);
                    cpx_mul_packed(&XR, &Hc, &T2, N2);
                }
                vDSP_zvadd(&T1, 1, &T2, 1, &YL, 1, N2);

                if (use_zvmul) {
                    cpx_mul_vdsp_zvmul(&XR, &Hs, &T1, N2);
                    cpx_mul_vdsp_zvmul(&XL, &Hc, &T2, N2);
                } else {
                    cpx_mul_packed(&XR, &Hs, &T1, N2);
                    cpx_mul_packed(&XL, &Hc, &T2, N2);
                }
                vDSP_zvadd(&T1, 1, &T2, 1, &YR, 1, N2);

                vDSP_fft_zrip(setup, &YL, 1, log2n, FFT_INVERSE);
                vDSP_ztoc(&YL, 1, (DSPComplex *)out_tmp1, 2, N2);
                if (out_scale != 1.0f) vDSP_vsmul(out_tmp1 + read_off, 1, &out_scale, outL + pos + off, 1, n);
                else memcpy(outL + pos + off, out_tmp1 + read_off, n * sizeof(float));

                vDSP_fft_zrip(setup, &YR, 1, log2n, FFT_INVERSE);
                vDSP_ztoc(&YR, 1, (DSPComplex *)out_tmp2, 2, N2);
                if (out_scale != 1.0f) vDSP_vsmul(out_tmp2 + read_off, 1, &out_scale, outR + pos + off, 1, n);
                else memcpy(outR + pos + off, out_tmp2 + read_off, n * sizeof(float));
            } else {
                /* IFFT each term separately then add in time domain */
                /* L out = L*Hs + R*Hc */
                if (use_zvmul) { cpx_mul_vdsp_zvmul(&XL, &Hs, &T1, N2); cpx_mul_vdsp_zvmul(&XR, &Hc, &T2, N2); }
                else { cpx_mul_packed(&XL, &Hs, &T1, N2); cpx_mul_packed(&XR, &Hc, &T2, N2); }
                vDSP_fft_zrip(setup, &T1, 1, log2n, FFT_INVERSE);
                vDSP_fft_zrip(setup, &T2, 1, log2n, FFT_INVERSE);
                vDSP_ztoc(&T1, 1, (DSPComplex *)out_tmp1, 2, N2);
                vDSP_ztoc(&T2, 1, (DSPComplex *)out_tmp2, 2, N2);
                if (out_scale != 1.0f) {
                    vDSP_vsmul(out_tmp1 + read_off, 1, &out_scale, out_tmp1 + read_off, 1, n);
                    vDSP_vsmul(out_tmp2 + read_off, 1, &out_scale, out_tmp2 + read_off, 1, n);
                }
                vDSP_vadd(out_tmp1 + read_off, 1, out_tmp2 + read_off, 1, outL + pos + off, 1, n);

                /* R out = R*Hs + L*Hc */
                if (use_zvmul) { cpx_mul_vdsp_zvmul(&XR, &Hs, &T1, N2); cpx_mul_vdsp_zvmul(&XL, &Hc, &T2, N2); }
                else { cpx_mul_packed(&XR, &Hs, &T1, N2); cpx_mul_packed(&XL, &Hc, &T2, N2); }
                vDSP_fft_zrip(setup, &T1, 1, log2n, FFT_INVERSE);
                vDSP_fft_zrip(setup, &T2, 1, log2n, FFT_INVERSE);
                vDSP_ztoc(&T1, 1, (DSPComplex *)out_tmp1, 2, N2);
                vDSP_ztoc(&T2, 1, (DSPComplex *)out_tmp2, 2, N2);
                if (out_scale != 1.0f) {
                    vDSP_vsmul(out_tmp1 + read_off, 1, &out_scale, out_tmp1 + read_off, 1, n);
                    vDSP_vsmul(out_tmp2 + read_off, 1, &out_scale, out_tmp2 + read_off, 1, n);
                }
                vDSP_vadd(out_tmp1 + read_off, 1, out_tmp2 + read_off, 1, outR + pos + off, 1, n);
            }

            off += n;
        }
        pos += n_req;
    }

    free(hs_r); free(hs_i); free(hc_r); free(hc_i); free(tmp);
    free(ringL); free(ringR);
    free(xl_r); free(xl_i); free(xr_r); free(xr_i);
    free(t1_r); free(t1_i); free(t2_r); free(t2_i);
    free(yl_r); free(yl_i); free(yr_r); free(yr_i);
    free(out_tmp1); free(out_tmp2);
    vDSP_destroy_fftsetup(setup);
}
