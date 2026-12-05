
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
void run_bqm2_from_4ch(const double *c4, size_t n_sec, const float *inL, const float *inR, float *outL, float *outR, size_t n) {
    double *c2 = (double *)malloc(n_sec * 10 * sizeof(double));
    for (size_t s = 0; s < n_sec; s++) {
        for (int k = 0; k < 5; k++) {
            c2[s*10 + 0 + k] = c4[s*20 + 0 + k];
            c2[s*10 + 5 + k] = c4[s*20 + 5 + k];
        }
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c2, n_sec, 2);
    const float *ins[2] = {inL, inR};
    float *outs[2] = {outL, outR};
    vDSP_biquadm(setup, ins, 1, outs, 1, n);
    vDSP_biquadm_DestroySetup(setup);
    free(c2);
}
