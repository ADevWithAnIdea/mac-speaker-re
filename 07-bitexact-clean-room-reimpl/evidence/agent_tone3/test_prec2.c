
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

void test_bqm_coeff_prec(void) {
    // Compare vDSP_biquadm with exact double b1 vs float-cast b1!
    double b0 = 1.1564583102, b1 = -0.9926166642, a1 = -0.8361583540;
    double c_d[20], c_f[20];
    for (int ch = 0; ch < 4; ch++) {
        c_d[ch*5+0] = b0; c_d[ch*5+1] = b1; c_d[ch*5+2] = 0; c_d[ch*5+3] = a1; c_d[ch*5+4] = 0;
        c_f[ch*5+0] = (float)b0; c_f[ch*5+1] = (float)b1; c_f[ch*5+2] = 0; c_f[ch*5+3] = (float)a1; c_f[ch*5+4] = 0;
    }
    float in0[16] = {1.0f}, o_d[16], o_f[16], tmp[16];
    const float *ins[4] = {in0, in0, in0, in0};
    float *od[4] = {o_d, tmp, tmp, tmp};
    float *of[4] = {o_f, tmp, tmp, tmp};
    vDSP_biquadm_Setup sd = vDSP_biquadm_CreateSetup(c_d, 1, 4);
    vDSP_biquadm_Setup sf = vDSP_biquadm_CreateSetup(c_f, 1, 4);
    vDSP_biquadm(sd, ins, 1, od, 1, 16);
    vDSP_biquadm(sf, ins, 1, of, 1, 16);
    for (int k = 0; k < 5; k++) {
        printf("k=%d: double_coeff=%.10e (%08x) float_coeff=%.10e (%08x)\n",
               k, o_d[k], *(uint32_t*)&o_d[k], o_f[k], *(uint32_t*)&o_f[k]);
    }
    vDSP_biquadm_DestroySetup(sd);
    vDSP_biquadm_DestroySetup(sf);
}
