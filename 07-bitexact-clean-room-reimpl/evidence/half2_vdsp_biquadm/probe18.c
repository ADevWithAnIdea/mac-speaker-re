#include "vdsp_biquadm.h"
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    /* 2 sections, 2 channels, distinct targets */
    double cA[2 * 2 * 5] = {
        1.0, 0, 0, 0, 0,   1.0, 0, 0, 0, 0,
        1.0, 0, 0, 0, 0,   1.0, 0, 0, 0, 0
    };
    /* Give each (s, c) a unique target b0 so we immediately see BOTH layout AND snap timing! */
    double cB[2 * 2 * 5] = {
        /* [0] */ 2.0, 0, 0, 0, 0,
        /* [1] */ 3.0, 0, 0, 0, 0,
        /* [2] */ 5.0, 0, 0, 0, 0,
        /* [3] */ 7.0, 0, 0, 0, 0
    };
    float ones[40];
    for (int i = 0; i < 40; i++) ones[i] = 1.0f;
    float ro[2][40], co[2][40];

    vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(cA, 2, 2);
    cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(cA, 2, 2);
    vDSP_biquadm_SetTargetsDouble(vs, cB, 0.5f, 0.05f, 0, 0, 2, 2);
    cr_vDSP_biquadm_SetTargetsDouble(cs, cB, 0.5f, 0.05f, 0, 0, 2, 2);
    const float *ins[2] = {ones, ones};
    float *rp[2] = {ro[0], ro[1]};
    float *cp[2] = {co[0], co[1]};
    vDSP_biquadm(vs, ins, 1, rp, 1, 40);
    cr_vDSP_biquadm(cs, ins, 1, cp, 1, 40);
    vDSP_biquadm_DestroySetup(vs);
    cr_vDSP_biquadm_DestroySetup(cs);

    printf("ch0 steady-state: vDSP=%.6g (expected 2*5=10 if [s*C+c], 2*3=6 if [c*S+s]), cr=%.6g\n",
           ro[0][39], co[0][39]);
    printf("ch1 steady-state: vDSP=%.6g (expected 3*7=21 if [s*C+c], 5*7=35 if [c*S+s]), cr=%.6g\n",
           ro[1][39], co[1][39]);
    for (int i = 0; i < 15; i++) {
        printf("i=%2d: ch0 vDSP=%+.9g cr=%+.9g (d=%d) | ch1 vDSP=%+.9g cr=%+.9g (d=%d)\n",
               i, ro[0][i], co[0][i], f2u(ro[0][i])!=f2u(co[0][i]),
               ro[1][i], co[1][i], f2u(ro[1][i])!=f2u(co[1][i]));
    }
    return 0;
}
