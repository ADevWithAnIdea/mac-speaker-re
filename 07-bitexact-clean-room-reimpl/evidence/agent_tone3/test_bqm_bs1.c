#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int diff_bs1_bs512(const double *secs, int nsec) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 2) for (int j = 0; j < 5; j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    float in0[512]={0}, in2[512]={0}, o512[512], o1[512], dum[512];
    in2[0] = 1.0f;
    vDSP_biquadm_Setup s512 = vDSP_biquadm_CreateSetup(c4, nsec, 4);
    const float *ins[4] = {in0, in0, in2, in0};
    float *outs[4] = {dum, dum, o512, dum};
    vDSP_biquadm(s512, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(s512);

    vDSP_biquadm_Setup s1 = vDSP_biquadm_CreateSetup(c4, nsec, 4);
    for (int i = 0; i < 512; i++) {
        const float *i1[4] = {in0+i, in0+i, in2+i, in0+i};
        float *oo[4] = {dum+i, dum+i, o1+i, dum+i};
        vDSP_biquadm(s1, i1, 1, oo, 1, 1);
    }
    vDSP_biquadm_DestroySetup(s1);
    int d = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t a, b; memcpy(&a, &o512[i], 4); memcpy(&b, &o1[i], 4);
        if (a != b) d++;
    }
    return d;
}

int main(void) {
    double s1_1st[5] = {1.15645838, -0.9926167, 0.0, -0.83615838, 0.0};
    double s1_2nd[5] = {1.74843585, -2.359656, 0.8992466, -1.110794, 0.3988201};
    double s2_1st[10] = {1.075153, -0.911311, 0.0, -0.836158, 0.0, 1.075622, -0.923233, 0.0, -0.847611, 0.0};
    double s2_hp4[10] = {0.866835952, -1.7336719, 0.866835952, -1.68641508, 0.780928731,
                         0.750567913, -1.50113583, 0.750567913, -1.46021748, 0.542054117};
    printf("vDSP_biquadm 1-sec 1st-order: bs512 vs bs1 = %d/512\n", diff_bs1_bs512(s1_1st, 1));
    printf("vDSP_biquadm 1-sec 2nd-order: bs512 vs bs1 = %d/512\n", diff_bs1_bs512(s1_2nd, 1));
    printf("vDSP_biquadm 2-sec 1st-order: bs512 vs bs1 = %d/512\n", diff_bs1_bs512(s2_1st, 2));
    printf("vDSP_biquadm 2-sec HP4:       bs512 vs bs1 = %d/512\n", diff_bs1_bs512(s2_hp4, 2));
    return 0;
}
