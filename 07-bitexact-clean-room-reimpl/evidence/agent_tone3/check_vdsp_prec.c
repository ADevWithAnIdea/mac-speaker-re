#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

int main(void) {
    // Test whether vDSP_biquadm_CreateSetup quantizes double coeffs to float internally
    double c1[20], c2[20];
    for (int i = 0; i < 20; i++) c1[i] = c2[i] = 0.0;
    for (int ch = 0; ch < 4; ch++) {
        c1[ch*5+0] = 1.0; c1[ch*5+1] = 0.5; c1[ch*5+2] = 0.25; c1[ch*5+3] = -1.5; c1[ch*5+4] = 0.7;
        c2[ch*5+0] = 1.0 + 1e-10; c2[ch*5+1] = 0.5 + 1e-10; c2[ch*5+2] = 0.25; c2[ch*5+3] = -1.5 + 1e-10; c2[ch*5+4] = 0.7 + 1e-10;
    }
    // Note: 1e-10 is << 0.5 ULP of float32 (6e-8), so float(c1) == float(c2),
    // whereas if vDSP_biquadm keeps double internally, outputs would differ!
    vDSP_biquadm_Setup s1 = vDSP_biquadm_CreateSetup(c1, 1, 4);
    vDSP_biquadm_Setup s2 = vDSP_biquadm_CreateSetup(c2, 1, 4);
    float in[4][512], o1[4][512], o2[4][512];
    memset(in, 0, sizeof(in));
    for (int ch = 0; ch < 4; ch++) in[ch][0] = 1.0f;
    const float *ins[4] = {in[0], in[1], in[2], in[3]};
    float *out1[4] = {o1[0], o1[1], o1[2], o1[3]};
    float *out2[4] = {o2[0], o2[1], o2[2], o2[3]};
    vDSP_biquadm(s1, ins, 1, out1, 1, 512);
    vDSP_biquadm(s2, ins, 1, out2, 1, 512);
    int diffs = 0;
    for (int i = 0; i < 512; i++) if (memcmp(&o1[0][i], &o2[0][i], 4) != 0) diffs++;
    printf("vDSP_biquadm +1e-10 coeff perturbation diffs: %d/512\n", diffs);

    // Also test +0.6 ULP of float32
    for (int ch = 0; ch < 4; ch++) c2[ch*5+3] = -1.5 + 8e-8;
    vDSP_biquadm_DestroySetup(s2);
    s2 = vDSP_biquadm_CreateSetup(c2, 1, 4);
    vDSP_biquadm(s2, ins, 1, out2, 1, 512);
    diffs = 0;
    for (int i = 0; i < 512; i++) if (memcmp(&o1[0][i], &o2[0][i], 4) != 0) diffs++;
    printf("vDSP_biquadm +8e-8 coeff perturbation diffs:  %d/512\n", diffs);
    vDSP_biquadm_DestroySetup(s1);
    vDSP_biquadm_DestroySetup(s2);
    return 0;
}
