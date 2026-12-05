#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "pk20_data.h"
#include "clean12_data.h"

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;
    PkCase ALL[32];
    for (int i = 0; i < 20; i++) ALL[i] = PK20[i];
    for (int i = 0; i < 12; i++) { ALL[20+i] = CL12[i]; ALL[20+i].slot = 100 + i; }

    printf("id  | f0       | Q     | g     | cosf  cosd  | exp2f expf  | cosf(wd) vs cos(wd) ulp | r_exp2 vs r_exp ulp\n");
    for (int i = 0; i < 32; i++) {
        float f0 = ALL[i].f0, Q = ALL[i].Q, g = ALL[i].g;
        float G = powf(10.0f, 0.05f * g), A = sqrtf(G), Qp = Q * A;
        float w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
        float sig = w0 / (2.0f * Qp), sw = sig / w0;
        float wd = w0 * sqrtf(1.0f - sw * sw);
        float r2 = exp2f(-sig * LOG2Ef), re = expf(-sig);
        float cf = cosf(wd), cd = (float)cos((double)wd);
        float a1_cf = -2.0f * r2 * cf, a1_cd = -2.0f * r2 * cd;
        float a2_2 = exp2f(-2.0f * sig * LOG2Ef), a2_e = expf(-2.0f * sig);
        int u_cf = ulpd(a1_cf, ALL[i].a1), u_cd = ulpd(a1_cd, ALL[i].a1);
        int u_2 = ulpd(a2_2, ALL[i].a2), u_e = ulpd(a2_e, ALL[i].a2);
        if (u_cf || u_cd || u_2 || u_e) {
            printf("%3d | %8.2f | %5.3f | %5.3f | %+4d  %+4d  | %+4d  %+4d  | cf-cd=%+d                 | r2-re=%+d\n",
                   ALL[i].slot, f0, Q, g, u_cf, u_cd, u_2, u_e, ulpd(cf, cd), ulpd(r2, re));
        }
    }
    return 0;
}
