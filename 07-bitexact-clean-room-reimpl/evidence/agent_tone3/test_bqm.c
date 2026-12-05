
#include <Accelerate/Accelerate.h>
#include <stdlib.h>

void test_vdsp_biquadm_bs(const double *coeffs, const float *in, float *out, size_t n, size_t bs) {
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, 1, 1);
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        const float *ins[1] = { in + pos };
        float *outs[1] = { out + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(setup);
}

void test_vdsp_biquadm_4ch_bs(const double *coeffs, const float *in, float *out, size_t n, size_t bs) {
    // coeffs for 4 channels, 1 section: length 5*4
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, 1, 4);
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        const float *ins[4] = { in + pos, in + pos, in + pos, in + pos };
        float *outs[4] = { out + pos, out + n + pos, out + 2*n + pos, out + 3*n + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(setup);
}

void test_vdsp_deq22D_bs(const double *coeffs, const float *in, float *out, size_t n, size_t bs) {
    double *xin = (double *)calloc(n + 2, sizeof(double));
    double *xout = (double *)calloc(n + 2, sizeof(double));
    for (size_t i = 0; i < n; i++) xin[i + 2] = (double)in[i];
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        vDSP_deq22D(xin + pos, 1, coeffs, xout + pos, 1, (vDSP_Length)m);
    }
    for (size_t i = 0; i < n; i++) out[i] = (float)xout[i + 2];
    free(xin); free(xout);
}
