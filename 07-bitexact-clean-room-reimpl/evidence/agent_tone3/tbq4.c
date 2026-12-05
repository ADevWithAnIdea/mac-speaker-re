
#include <Accelerate/Accelerate.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
int test_bq4(float b0, float b1, float b2, float a1, float a2, const float *ref, size_t n) {
    double c[20];
    for (int ch=0; ch<4; ch++) { c[ch*5+0]=b0; c[ch*5+1]=b1; c[ch*5+2]=b2; c[ch*5+3]=a1; c[ch*5+4]=a2; }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c, 1, 4);
    float in[4][512]={0}, out[4][512]={0};
    for (int ch=0; ch<4; ch++) in[ch][0] = 1.0f;
    const float *ins[4]={in[0],in[1],in[2],in[3]};
    float *outs[4]={out[0],out[1],out[2],out[3]};
    vDSP_biquadm(s, ins, 1, outs, 1, n);
    vDSP_biquadm_DestroySetup(s);
    int d=0; for (size_t i=0; i<n; i++) if (memcmp(&out[0][i], &ref[i], 4) != 0) d++;
    return d;
}
