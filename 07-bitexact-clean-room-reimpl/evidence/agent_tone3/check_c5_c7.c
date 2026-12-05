#include <Accelerate/Accelerate.h>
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
    float g = 12.041199826559248f;
    printf("powf(10, 0.05f*g) = %.9f, powf(10, g/20.0f) = %.9f, expf(g*ln10/20) = %.9f\n",
           powf(10.0f, 0.05f*g), powf(10.0f, g/20.0f), expf(g * 0.11512925464970229f));

    // c7: f0=6000, Q=1, G=4: target a1=-1.1907124519348145f, a2=0.67523193359375f
    float t7_a1 = -1.1907124519348145f, t7_a2 = 0.67523193359375f;
    float sig7_f = PIf / 16.0f;
    float w07_f = PIf / 4.0f;
    printf("\nc7 (6000Hz, Q=1, G=4) a2 tests (target=%.9f):\n", t7_a2);
    printf("  expf(-2*sig7_f)        = %.9f (d=%+d)\n", expf(-2.0f*sig7_f), ulpd(expf(-2.0f*sig7_f), t7_a2));
    printf("  (float)exp(-2*sig7_f)  = %.9f (d=%+d)\n", (float)exp(-2.0*(double)sig7_f), ulpd((float)exp(-2.0*(double)sig7_f), t7_a2));
    printf("  (float)exp(-PId/8)     = %.9f (d=%+d)\n", (float)exp(-PId/8.0), ulpd((float)exp(-PId/8.0), t7_a2));
    float r7 = expf(-sig7_f);
    printf("  r7*r7 (expf(-sig)^2)   = %.9f (d=%+d)\n", r7*r7, ulpd(r7*r7, t7_a2));
    printf("  exp2f(-2*sig7_f*LOG2E) = %.9f (d=%+d)\n", exp2f(-2.0f*sig7_f*1.4426950408889634f), ulpd(exp2f(-2.0f*sig7_f*1.4426950408889634f), t7_a2));
    float arg = -2.0f*sig7_f, out_vv = 0; int n1 = 1;
    vvexpf(&out_vv, &arg, &n1);
    printf("  vvexpf(-2*sig7_f)      = %.9f (d=%+d)\n", out_vv, ulpd(out_vv, t7_a2));

    // Check c7 a1 AND c5 a1 AND s11 a1 with (float)exp + (float)cos on float32 w0/sig vs double!
    float t5_a1 = -0.06733222305774689f, t5_a2 = 0.4559381306171417f;
    float s11_f0 = 12368.2119140625f, s11_Q = 3.0f, s11_g = 4.190000057220459f;
    float t11_a1 = 0.08703923225402832f, t11_a2 = 0.72434401512146f;

    printf("\nc5 (12000Hz, Q=1, G=4) a1 tests (target=%.9f):\n", t5_a1);
    float w05 = PIf / 2.0f, sig5 = PIf / 8.0f;
    float wd5_f = sqrtf(w05*w05 - sig5*sig5);
    double wd5_d = sqrt((double)w05*w05 - (double)sig5*sig5);
    printf("  f32 expf*cosf(wd_f)    = %.9f (d=%+d)\n", -2.0f*expf(-sig5)*cosf(wd5_f), ulpd(-2.0f*expf(-sig5)*cosf(wd5_f), t5_a1));
    printf("  f64 exp*cos(wd_d) [PIf]= %.9f (d=%+d)\n", (float)(-2.0*exp(-sig5)*cos(wd5_d)), ulpd((float)(-2.0*exp(-sig5)*cos(wd5_d)), t5_a1));
    // Check cos(PId/2 * sqrt(15)/4) [pure PId]!
    double w05_d = PId/2.0, sig5_d = PId/8.0;
    printf("  f64 pure PId           = %.9f (d=%+d)\n", (float)(-2.0*exp(-sig5_d)*cos(sqrt(w05_d*w05_d-sig5_d*sig5_d))), ulpd((float)(-2.0*exp(-sig5_d)*cos(sqrt(w05_d*w05_d-sig5_d*sig5_d))), t5_a1));
    // Check float32 pi = 3.14159265f vs 3.14159274f vs 2*pi = 6.28318548f!
    // WAIT A SECOND! Check w0 = 2.0f * (float)M_PI * f0 / fs vs 2.0 * M_PI * f0 / fs!
    // What about c5 with `expf` + `cosf` on `w05_f * sqrtf(1 - 1/16)`?
    float wd5_q = w05 * sqrtf(1.0f - 1.0f/16.0f);
    printf("  f32 w0*sqrtf(15/16)    = %.9f (d=%+d)\n", -2.0f*expf(-sig5)*cosf(wd5_q), ulpd(-2.0f*expf(-sig5)*cosf(wd5_q), t5_a1));
    // Check `a1 = -2*r*cosf(wd)` with `r = (float)exp(-sig)` vs `r = expf(-sig)`!
    // AND CHECK `c5` WITH `cos(wd)` IN DOUBLE ON `float` `wd5_f`!
    printf("  f64 cos(wd5_f)         = %.9f (d=%+d)\n", (float)(-2.0*exp(-(double)sig5)*cos((double)wd5_f)), ulpd((float)(-2.0*exp(-(double)sig5)*cos((double)wd5_f)), t5_a1));
    // Check vvcosf!
    float c5_vv = 0; vvcosf(&c5_vv, &wd5_f, &n1);
    printf("  vvcosf(wd5_f)          = %.9f (d=%+d)\n", -2.0f*expf(-sig5)*c5_vv, ulpd(-2.0f*expf(-sig5)*c5_vv, t5_a1));

    // Check s11!
    printf("\ns11 (12368.212Hz) target a1=%.9f a2=%.9f:\n", t11_a1, t11_a2);
    float G11 = powf(10.0f, 0.05f*s11_g), A11 = sqrtf(G11);
    float w11_f = 2.0f * PIf * s11_f0 / 48000.0f;
    float w11_d2f = (float)(2.0 * PId * (double)s11_f0 / 48000.0);
    printf("  w11_f=%.9f vs w11_d2f=%.9f (diff=%+d ULP)\n", w11_f, w11_d2f, ulpd(w11_f, w11_d2f));
    float sig11 = w11_f / (2.0f * s11_Q * A11);
    printf("  w11_f -> a1=%.9f (d=%+d) a2=%.9f (d=%+d)\n",
           -2.0f*expf(-sig11)*cosf(sqrtf(w11_f*w11_f-sig11*sig11)), ulpd(-2.0f*expf(-sig11)*cosf(sqrtf(w11_f*w11_f-sig11*sig11)), t11_a1),
           expf(-2.0f*sig11), ulpd(expf(-2.0f*sig11), t11_a2));
    double w11_pif_d = 2.0 * (double)PIf * (double)s11_f0 / 48000.0;
    double sig11_pif_d = w11_pif_d / (2.0 * (double)s11_Q * sqrt(pow(10.0, 0.05*(double)s11_g)));
    printf("  (double)PIf -> a1=%.9f (d=%+d) a2=%.9f (d=%+d)\n",
           (float)(-2.0*exp(-sig11_pif_d)*cos(sqrt(w11_pif_d*w11_pif_d-sig11_pif_d*sig11_pif_d))),
           ulpd((float)(-2.0*exp(-sig11_pif_d)*cos(sqrt(w11_pif_d*w11_pif_d-sig11_pif_d*sig11_pif_d))), t11_a1),
           (float)exp(-2.0*sig11_pif_d), ulpd((float)exp(-2.0*sig11_pif_d), t11_a2));
    return 0;
}
