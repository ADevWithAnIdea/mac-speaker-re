
#include <Accelerate/Accelerate.h>
#include <stdlib.h>

void run_bqm_nch(const double *c5m, int M, int C, const float *x, float *y, size_t n, size_t bs) {
    // Expand 1ch coeffs to C identical channels
    double *cc = (double *)malloc((size_t)(5 * M * C) * sizeof(double));
    for (int s = 0; s < M; s++) {
        for (int ch = 0; ch < C; ch++) {
            for (int k = 0; k < 5; k++) {
                cc[(s * C + ch) * 5 + k] = c5m[s * 5 + k];
            }
        }
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(cc, (vDSP_Length)M, (vDSP_Length)C);
    float *y2 = (float *)malloc(n * sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        const float *ins[2] = { x + pos, x + pos };
        float *outs[2] = { y + pos, y2 + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    free(y2); free(cc);
    vDSP_biquadm_DestroySetup(setup);
}
