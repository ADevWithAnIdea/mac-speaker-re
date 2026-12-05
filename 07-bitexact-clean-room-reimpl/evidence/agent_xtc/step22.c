
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL;
    posix_memalign(&p, 64, ((n * sizeof(float) + 63) & ~63ULL));
    memset(p, 0, ((n * sizeof(float) + 63) & ~63ULL));
    return (float *)p;
}

void synth_stageA(const float *Wr, const float *Wi, float nyq, float *out95, int mode) {
    /*
     * mode bit 0: polar->rect roundtrip (f32 sqrtf/atan2f/cosf/sinf)
     * mode bits 1..2: 0=fft_zrip, 1=DFT_zrop, 2=fft_zip (complex 1024), 3=DFT_zropD (f64)
     * mode bit 3: DC correction in f32 vs f64
     * mode bit 4: scale 1/1024 vs 1/2048? (zrip inv of unscaled spectrum is N*x -> /1024; if scaled by 2 before inv -> /2048)
     */
    const int N = 1024, N2 = 512;
    int do_polar = (mode & 1) != 0;
    int api = (mode >> 1) & 3;
    int pre2 = (mode & 16) != 0;

    float *re = a64(N2), *im = a64(N2);
    for (int k = 0; k < N2; k++) {
        if (do_polar && k > 0) {
            float m = sqrtf(Wr[k]*Wr[k] + Wi[k]*Wi[k]);
            float ph = atan2f(Wi[k], Wr[k]);
            re[k] = m * cosf(ph);
            im[k] = m * sinf(ph);
        } else {
            re[k] = Wr[k];
            im[k] = Wi[k];
        }
    }
    im[0] = nyq;
    if (pre2) {
        for (int k = 0; k < N2; k++) { re[k] *= 2.0f; im[k] *= 2.0f; }
    }

    float *out = a64(N);
    if (api == 0) {
        FFTSetup s = vDSP_create_fftsetup(10, FFT_RADIX2);
        DSPSplitComplex A = {re, im};
        vDSP_fft_zrip(s, &A, 1, 10, FFT_INVERSE);
        vDSP_ztoc(&A, 1, (DSPComplex *)out, 2, N2);
        float sc = pre2 ? (1.0f / 2048.0f) : (1.0f / 1024.0f);
        vDSP_vsmul(out, 1, &sc, out, 1, N);
        vDSP_destroy_fftsetup(s);
    } else if (api == 1) {
        vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);
        float *yr = a64(N2), *yi = a64(N2);
        vDSP_DFT_Execute(inv, re, im, yr, yi);
        DSPSplitComplex Y = {yr, yi};
        vDSP_ztoc(&Y, 1, (DSPComplex *)out, 2, N2);
        float sc = pre2 ? (1.0f / 2048.0f) : (1.0f / 1024.0f);
        vDSP_vsmul(out, 1, &sc, out, 1, N);
        free(yr); free(yi);
        vDSP_DFT_DestroySetup(inv);
    } else if (api == 2) {
        /* Complex 1024-pt FFT (vDSP_fft_zip) with Hermitian mirror! */
        float *cr = a64(N), *ci = a64(N);
        cr[0] = re[0]; ci[0] = 0.0f;
        cr[N2] = nyq; ci[N2] = 0.0f;
        for (int k = 1; k < N2; k++) {
            cr[k] = re[k]; ci[k] = im[k];
            cr[N - k] = re[k]; ci[N - k] = -im[k];
        }
        FFTSetup s = vDSP_create_fftsetup(10, FFT_RADIX2);
        DSPSplitComplex C = {cr, ci};
        vDSP_fft_zip(s, &C, 1, 10, FFT_INVERSE);
        float sc = pre2 ? (1.0f / 2048.0f) : (1.0f / 1024.0f);
        vDSP_vsmul(cr, 1, &sc, out, 1, N);
        free(cr); free(ci);
        vDSP_destroy_fftsetup(s);
    } else {
        /* f64 */
        double *dr = calloc(N2, sizeof(double)), *di = calloc(N2, sizeof(double));
        double *yr = calloc(N2, sizeof(double)), *yi = calloc(N2, sizeof(double));
        double *dout = calloc(N, sizeof(double));
        for (int k = 0; k < N2; k++) { dr[k] = re[k]; di[k] = im[k]; }
        vDSP_DFT_SetupD inv = vDSP_DFT_zrop_CreateSetupD(NULL, N, vDSP_DFT_INVERSE);
        vDSP_DFT_ExecuteD(inv, dr, di, yr, yi);
        DSPDoubleSplitComplex Y = {yr, yi};
        vDSP_ztocD(&Y, 1, (DSPDoubleComplex *)dout, 2, N2);
        double sc = pre2 ? (1.0 / 2048.0) : (1.0 / 1024.0);
        for (int k = 0; k < N; k++) out[k] = (float)(dout[k] * sc);
        free(dr); free(di); free(yr); free(yi); free(dout);
        vDSP_DFT_DestroySetupD(inv);
    }

    /* Roll by 10 and take 0..94 */
    for (int i = 0; i < 95; i++) {
        out95[i] = out[(i - 10 + N) % N];
    }
    free(re); free(im); free(out);
}
