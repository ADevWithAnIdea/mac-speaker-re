#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}
int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    float f_s2 = 2495.068603515625f;
    double Kl = tan((double)PIf * (double)f_s2 / 48000.0);
    double c[2] = { 2.0 * sin(PId / 8.0), 2.0 * sin(3.0 * PId / 8.0) };
    for (int k = 0; k < 2; k++) {
        double d = 1.0 + c[k]*Kl + Kl*Kl;
        float ref_a1 = (float)(2.0*(Kl*Kl - 1.0)/d);
        float ref_a2 = (float)((1.0 - c[k]*Kl + Kl*Kl)/d);
        if (k == 0) ref_a2 = nextafterf(ref_a2, 10.0f);
        float ref_b0 = ((1.0f + ref_a2) + ref_a1) * 0.25f;

        float w0 = 2.0f * PIf * f_s2 / 48000.0f;
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin((2*k + 1) * PId / 8.0);
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ((1.0f + a2) + a1) * 0.25f;
        printf("Slot2 k=%d: ref=(%.9g, %.9g, %.9g) got=(%.9g, %.9g, %.9g) ulp=(%d, %d, %d)\n",
               k, ref_b0, ref_a1, ref_a2, b0, a1, a2, ulpd(b0, ref_b0), ulpd(a1, ref_a1), ulpd(a2, ref_a2));
    }
    /* Slot 5: f0 = 2500.0 */
    float f_s5 = 2500.0f;
    double Kh = tan((double)PIf * (double)f_s5 / 48000.0);
    for (int k = 0; k < 2; k++) {
        double d = 1.0 + c[k]*Kh + Kh*Kh;
        float ref_a1 = (float)(2.0*(Kh*Kh - 1.0)/d);
        float ref_a2 = (float)((1.0 - c[k]*Kh + Kh*Kh)/d);
        float ref_b0 = ((1.0f + ref_a2) - ref_a1) * 0.25f;

        float w0 = 2.0f * PIf * f_s5 / 48000.0f;
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin((2*k + 1) * PId / 8.0);
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ((1.0f + a2) - a1) * 0.25f;
        printf("Slot5 k=%d: ref=(%.9g, %.9g, %.9g) got=(%.9g, %.9g, %.9g) ulp=(%d, %d, %d)\n",
               k, ref_b0, ref_a1, ref_a2, b0, a1, a2, ulpd(b0, ref_b0), ulpd(a1, ref_a1), ulpd(a2, ref_a2));
    }
    return 0;
}
