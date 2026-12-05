
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <string.h>

void run_vdsp_biquad(const double *coeffs, size_t M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(coeffs, (vDSP_Length)M);
    float *delay = (float *)calloc(2 * M + 2, sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos > bs) ? bs : (n - pos);
        vDSP_biquad(setup, delay, x + pos, 1, y + pos, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    free(delay);
    vDSP_biquad_DestroySetup(setup);
}

void run_vdsp_biquadD(const double *coeffs, size_t M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquad_SetupD setup = vDSP_biquad_CreateSetupD(coeffs, (vDSP_Length)M);
    double *delay = (double *)calloc(2 * M + 2, sizeof(double));
    double *xd = (double *)malloc(n * sizeof(double));
    double *yd = (double *)malloc(n * sizeof(double));
    for (size_t i = 0; i < n; i++) xd[i] = (double)x[i];
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos > bs) ? bs : (n - pos);
        vDSP_biquadD(setup, delay, xd + pos, 1, yd + pos, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    for (size_t i = 0; i < n; i++) y[i] = (float)yd[i];
    free(delay); free(xd); free(yd);
    vDSP_biquad_DestroySetupD(setup);
}
