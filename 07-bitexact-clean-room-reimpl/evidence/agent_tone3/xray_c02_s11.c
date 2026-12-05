#include <math.h>
#include <stdio.h>
#include <stdint.h>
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
    /* C02: f0=8000, Q=1, g=6.0 */
    float f0 = 8000.0f, Q = 1.0f, g = 6.0f;
    float a1_ref = CL12[2].a1, a2_ref = CL12[2].a2;
    printf("C02 ref: a1=%.9g (0x%08x)  a2=%.9g (0x%08x)\n", a1_ref, *(uint32_t*)&a1_ref, a2_ref, *(uint32_t*)&a2_ref);
    /* Implied sig from a2_ref = exp(-2*sig) -> sig_ora = -0.5 * log(a2_ref) */
    double sig_ora = -0.5 * log((double)a2_ref);
    double w0_ex = 2.0 * PId * 8000.0 / 48000.0;
    double A_ex = pow(10.0, 6.0 / 40.0);
    double sig_ex = w0_ex / (2.0 * A_ex);
    printf("  sig_ex  = %.12f (float=%.9g)\n", sig_ex, (float)sig_ex);
    printf("  sig_ora = %.12f (diff=%+.3e, implied A = %.12f vs A_ex=%.12f, diff=%+.3e)\n",
           sig_ora, sig_ora - sig_ex, w0_ex/(2.0*sig_ora), A_ex, w0_ex/(2.0*sig_ora) - A_ex);

    /* Check what happens with A = 1.41253757f vs 1.41253769f vs 1.41253746f on C02, C06, C10! */
    float As[5] = {
        sqrtf(powf(10.0f, 0.05f * 6.0f)),
        nextafterf(sqrtf(powf(10.0f, 0.05f * 6.0f)), 10.0f),
        nextafterf(sqrtf(powf(10.0f, 0.05f * 6.0f)), 0.0f),
        1.0f / powf(10.0f, -0.025f * 6.0f),
        1.0f / sqrtf(powf(10.0f, -0.05f * 6.0f))
    };
    const char *anm[5] = {"std", "+1ulp", "-1ulp", "1/pow(-0.025g)", "1/sqrt(pow(-0.05g))"};
    for (int k = 0; k < 5; k++) {
        printf("  A=%-20s (%.9g): ", anm[k], As[k]);
        int cids[4] = {2, 6, 9, 10}; /* all g=6.0 clean cases! */
        for (int j = 0; j < 4; j++) {
            int ci = cids[j];
            float w0 = (float)(2.0 * PId * (double)CL12[ci].f0 / 48000.0);
            float sig = w0 / (2.0f * CL12[ci].Q * As[k]), sw = sig / w0;
            float wd = w0 * sqrtf(1.0f - sw * sw);
            float r0 = exp2f(-sig * LOG2Ef);
            float a1 = (float)(-2.0 * (double)r0 * cos((double)wd));
            float a2 = exp2f(-2.0f * sig * LOG2Ef);
            printf("C%02d(%+d,%+d) ", ci, ulpd(a1, CL12[ci].a1), ulpd(a2, CL12[ci].a2));
        }
        printf("\n");
    }

    /* WAIT A SECOND!! Check what 10^(g/20) = exp(g * ln(10)/20) OR fast_expf / fast_powf OR
       WHAT IF Apple uses Q_p = Q * sqrt(G) with DOUBLE G -> float, OR what about
       C02 with w0 = (float)(2*PId*8000/48000) = 1.04719758f (vs 1.0471975512 = PId/3 -> +2.91e-8 = +0.24 ULP TOO BIG!!)?!
       CHECK w0 = nextafterf(w0, 0) (1.04719746f) on C02!! */
    printf("\nWAIT: Check exact double sig_ex -> exp(-2*sig_ex) vs float sig -> exp(-2*sig)!\n");
    float a2_exact = (float)exp(-2.0 * sig_ex);
    float a2_f32_expf = expf(-2.0f * (float)sig_ex);
    float a2_f32_exp2f = exp2f(-2.0f * (float)sig_ex * LOG2Ef);
    printf("  C02 a2: ref=%.9g | exp(-2*sig_ex)=%.9g(%+d) | expf=%.9g(%+d) | exp2f=%.9g(%+d)\n",
           a2_ref, a2_exact, ulpd(a2_exact, a2_ref), a2_f32_expf, ulpd(a2_f32_expf, a2_ref), a2_f32_exp2f, ulpd(a2_f32_exp2f, a2_ref));
    /* Wait: WHAT IS a1 on C02, C06, C10, S01, S11, S25 if we use f32 cosf AND check exact float32 value of 1-sw*sw?! */
    return 0;
}
