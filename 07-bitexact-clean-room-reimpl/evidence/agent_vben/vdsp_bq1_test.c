
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <string.h>

void run_vdsp_biquad(const double *coeffs_5m, int M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(coeffs_5m, (vDSP_Length)M);
    float *delay = (float *)calloc((size_t)(2 * M + 2), sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        vDSP_biquad(setup, delay, x + pos, 1, y + pos, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    free(delay);
    vDSP_biquad_DestroySetup(setup);
}

void run_vdsp_biquadm1(const double *coeffs_5m, int M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs_5m, (vDSP_Length)M, 1);
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        const float *in_p[1] = { x + pos };
        float *out_p[1] = { y + pos };
        vDSP_biquadm(setup, in_p, 1, out_p, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    vDSP_biquadm_DestroySetup(setup);
}
