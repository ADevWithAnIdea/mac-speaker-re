
#include <Accelerate/Accelerate.h>
#include <stdlib.h>

void test_vdsp_biquadD_bs(const double *coeffs, const float *in, float *out, size_t n, size_t bs) {
    vDSP_biquad_SetupD setup = vDSP_biquad_CreateSetupD(coeffs, 1);
    double delay[4] = {0, 0, 0, 0};
    double *din = (double *)malloc(bs * sizeof(double));
    double *dout = (double *)malloc(bs * sizeof(double));
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        for (size_t i = 0; i < m; i++) din[i] = (double)in[pos + i];
        vDSP_biquadD(setup, delay, din, 1, dout, 1, (vDSP_Length)m);
        for (size_t i = 0; i < m; i++) out[pos + i] = (float)dout[i];
    }
    free(din); free(dout);
    vDSP_biquad_DestroySetupD(setup);
}

void test_vdsp_biquad_bs(const double *coeffs, const float *in, float *out, size_t n, size_t bs) {
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(coeffs, 1);
    float delay[4] = {0, 0, 0, 0};
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        vDSP_biquad(setup, delay, in + pos, 1, out + pos, 1, (vDSP_Length)m);
    }
    vDSP_biquad_DestroySetup(setup);
}

void test_vdsp_deq22_bs(const float *coeffs, const float *in, float *out, size_t n, size_t bs) {
    float *xin = (float *)calloc(n + 2, sizeof(float));
    float *xout = (float *)calloc(n + 2, sizeof(float));
    for (size_t i = 0; i < n; i++) xin[i + 2] = in[i];
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        vDSP_deq22(xin + pos, 1, coeffs, xout + pos, 1, (vDSP_Length)m);
    }
    for (size_t i = 0; i < n; i++) out[i] = xout[i + 2];
    free(xin); free(xout);
}
