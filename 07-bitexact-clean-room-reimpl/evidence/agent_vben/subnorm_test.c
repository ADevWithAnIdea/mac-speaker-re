
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

void run_bqm_c2(const double *sos5, int n_sec, const float *x, float *y, size_t n, size_t bs) {
    double *c2 = (double *)malloc((size_t)(n_sec * 10) * sizeof(double));
    for (int s = 0; s < n_sec; s++) {
        for (int ch = 0; ch < 2; ch++) {
            for (int k = 0; k < 5; k++) c2[s * 10 + ch * 5 + k] = sos5[s * 5 + k];
        }
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c2, (vDSP_Length)n_sec, 2);
    float *y2 = (float *)malloc(n * sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        const float *ins[2] = { x + pos, x + pos };
        float *outs[2] = { y + pos, y2 + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    vDSP_biquadm_DestroySetup(setup);
    free(y2);
    free(c2);
}

void run_bq_single(const double *sos5, int n_sec, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(sos5, (vDSP_Length)n_sec);
    float *delay = (float *)calloc((size_t)(2 * n_sec + 2), sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        vDSP_biquad(setup, delay, x + pos, 1, y + pos, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    vDSP_biquad_DestroySetup(setup);
    free(delay);
}

// Test DF-II / TDF-II with double state / TDF-II with non-FMA / etc.
void run_tdf2_subnorm_modes(const float *sos5, int n_sec, const float *x, float *y, size_t n, int mode) {
    float *bufA = (float *)malloc(n * sizeof(float));
    float *bufB = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) bufA[i] = x[i];
    const float *in = bufA;
    float *out = bufB;
    for (int s = 0; s < n_sec; s++) {
        float b0 = sos5[5*s+0], b1 = sos5[5*s+1], b2 = sos5[5*s+2], a1 = sos5[5*s+3], a2 = sos5[5*s+4];
        if (mode == 0) {
            // Standard f32 TDF-II with FMA
            float z1 = 0, z2 = 0;
            for (size_t i = 0; i < n; i++) {
                float xi = in[i];
                float o = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, o, fmaf(b1, xi, z2));
                z2 = fmaf(b2, xi, -a2 * o);
                out[i] = o;
            }
        } else if (mode == 1) {
            // Double z1, z2 state, f32 output
            double z1 = 0, z2 = 0;
            for (size_t i = 0; i < n; i++) {
                double xi = (double)in[i];
                float o = (float)((double)b0 * xi + z1);
                z1 = (double)b1 * xi - (double)a1 * (double)o + z2;
                z2 = (double)b2 * xi - (double)a2 * (double)o;
                out[i] = o;
            }
        } else if (mode == 2) {
            // Flush subnormal inputs/outputs only when |v| < FLT_MIN -> NO, test FTZ ONLY on z2!
            float z1 = 0, z2 = 0;
            for (size_t i = 0; i < n; i++) {
                float xi = in[i];
                float o = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, o, fmaf(b1, xi, z2));
                z2 = fmaf(-a2, o, b2 * xi);
                out[i] = o;
            }
        }
        const float *tmp = in; in = out; out = (float *)tmp;
    }
    for (size_t i = 0; i < n; i++) y[i] = in[i];
    free(bufA); free(bufB);
}
