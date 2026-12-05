#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static void run4(const double *secs, int nsec, const float in2[512], float out2[512]) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 2) for (int j=0;j<5;j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512]={0}, out0[512];
    const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={out0,out0,out2,out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
}

int main(void) {
    double hp4_s9[15] = {
        0.866835952, -1.7336719, 0.866835952, -1.68641508, 0.780928731,
        0.750567913, -1.50113583, 0.750567913, -1.46021748, 0.542054117,
        1.0442330837, -1.2827202082, 0.7642664313, -1.2765173912, 0.8022966385
    };
    float imp[512]={0}, y5[512], y5_then_9[512], y59[512];
    imp[0] = 1.0f;
    run4(hp4_s9, 2, imp, y5);
    run4(hp4_s9 + 10, 1, y5, y5_then_9);
    run4(hp4_s9, 3, imp, y59);
    int d = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t a, b; memcpy(&a, &y59[i], 4); memcpy(&b, &y5_then_9[i], 4);
        if (a != b) d++;
    }
    printf("vDSP_biquadm(HP4+S9) vs vDSP_biquadm(HP4)->vDSP_biquadm(S9) = %d/512 (oracle was 77/512!)\n", d);
    return 0;
}
