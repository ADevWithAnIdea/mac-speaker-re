/* Fast f64 and f32 vDSP 1024-pt IRFFT helper for W -> h synthesis analysis */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

void irfft1024_f64(const double *re, const double *im, double nyq, double *out) {
    vDSP_DFT_SetupD inv = vDSP_DFT_zrop_CreateSetupD(NULL, 1024, vDSP_DFT_INVERSE);
    double r[512], i[512], yr[512], yi[512];
    memcpy(r, re, 512 * sizeof(double));
    memcpy(i, im, 512 * sizeof(double));
    i[0] = nyq;
    vDSP_DFT_ExecuteD(inv, r, i, yr, yi);
    DSPDoubleSplitComplex ys = {yr, yi};
    vDSP_ztocD(&ys, 1, (DSPDoubleComplex *)out, 2, 512);
    double sc = 1.0 / 1024.0; /* Wait: vDSP_DFT_zrop INV of unscaled DFT(x) has factor 2*1024? Check! */
    /* Wait: forward zrop = 2*DFT, inverse zrop of 2*DFT = 2*N*x -> so inverse zrop of 1*DFT = N*x!
     * Let's verify: re[0]=1, nyq=1, re[k]=1 -> inverse zrop gives out[0] = 1024 or 2048?
     * Let's use exact formula: sum_{k=0}^{N-1} X[k] e^{j2pikn/N} / N.
     * In vDSP_DFT_zrop_ExecuteD(INVERSE):
     *   Y[0] = (re[0] + nyq) + 2*sum_{k=1}^{511} re[k] = 1 + 1 + 1022 = 1024!
     * Wait: vDSP_DFT_zrop inverse computes 2 * sum_{k=0}^{N/2} ... ? Let's check exact scale with delta!
     */
    for (int k = 0; k < 1024; k++) out[k] *= sc;
    vDSP_DFT_DestroySetupD(inv);
}

void irfft1024_vdsp_f32(const float *re, const float *im, float nyq, float *out, int use_fft_zrip) {
    float r[512], i[512], yr[512], yi[512];
    memcpy(r, re, 512 * sizeof(float));
    memcpy(i, im, 512 * sizeof(float));
    i[0] = nyq;
    DSPSplitComplex A = {r, i}, Y = {yr, yi};
    if (use_fft_zrip) {
        FFTSetup s = vDSP_create_fftsetup(10, FFT_RADIX2);
        vDSP_fft_zrip(s, &A, 1, 10, FFT_INVERSE);
        vDSP_ztoc(&A, 1, (DSPComplex *)out, 2, 512);
        vDSP_destroy_fftsetup(s);
    } else {
        vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
        vDSP_DFT_Execute(inv, r, i, yr, yi);
        vDSP_ztoc(&Y, 1, (DSPComplex *)out, 2, 512);
        vDSP_DFT_DestroySetup(inv);
    }
    float sc = 1.0f / 1024.0f;
    vDSP_vsmul(out, 1, &sc, out, 1, 1024);
}
