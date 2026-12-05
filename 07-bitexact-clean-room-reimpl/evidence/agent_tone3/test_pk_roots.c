
#include <math.h>
#include <complex.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int slot;
    float f0, Q, g;
    float b0, b1, b2, a1, a2;
} RefSlot;

static const RefSlot REFS[11] = {
    {  1, 1124.0723876953125f, 1.9751181602478027f, 4.457756042480469f,
       1.019571066f, -1.923816442f, 0.925245583f, -1.922992945f, 0.943993211f },
    {  9, 6000.00390625f, 3.0f, 3.0f,
       1.044233084f, -1.282720208f, 0.764266431f, -1.276517391f, 0.802296638f },
    { 11, 12368.2119140625f, 3.0f, 4.190000057220459f,
       1.121900320f, 0.020396888f, 0.567537487f, 0.055416234f, 0.654418468f },
    { 15, 3978.03466796875f, 3.0f, 3.769963026046753f,
       1.037775517f, -1.625802755f, 0.835425615f, -1.622209311f, 0.869607747f },
    { 19, 202.0f, 1.2000000476837158f, 3.0999999046325684f,
       1.004026175f, -1.981092691f, 0.977759182f, -1.981042624f, 0.981735349f },
    { 29, 360.0f, 1.0f, 2.0f,
       1.005518198f, -1.956840277f, 0.953496277f, -1.956696272f, 0.958870530f },
    { 98, 98.0f, 1.0f, 6.0f,
       1.004599929f, -1.990830541f, 0.986394465f, -1.990795612f, 0.990959466f },
    { 99, 99.0f, 1.0f, 6.0f,
       1.004649758f, -1.990735888f, 0.986253262f, -1.990700483f, 0.990867615f },
    {100, 100.0f, 1.0f, 6.0f,
       1.004694819f, -1.990641713f, 0.986117363f, -1.990605354f, 0.990775824f },
    {101, 101.0f, 1.0f, 6.0f,
       1.004737139f, -1.990547180f, 0.985984147f, -1.990509987f, 0.990684032f },
    {102, 102.0f, 1.0f, 6.0f,
       1.004788995f, -1.990452409f, 0.985840857f, -1.990414739f, 0.990592182f },
};

static int ulpd(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    if ((ua >> 31) != (ub >> 31)) return 999999;
    return (ua >> 31) ? (int)(ub - ua) : (int)(ua - ub);
}

int main(void) {
    const float fs = 48000.0f;
    // Test Method A: c0,c1,c2 -> quadratic in u=z+1/z -> complex root z with |z|<1 -> b0,b1,b2!
    for (int norm_dc = 0; norm_dc < 2; norm_dc++) {
        int tot = 0, maxu = 0;
        for (int i = 0; i < 11; i++) {
            float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
            float a1 = REFS[i].a1, a2 = REFS[i].a2;
            float G = powf(10.0f, g / 20.0f);
            float s0 = 1.0f + a1 + a2;
            float M0 = s0 * s0;
            float u1 = (fs/6.0f)/f0, t1 = 1.0f - u1*u1, q1 = (u1/Q)*(u1/Q);
            float u2 = (fs/3.0f)/f0, t2 = 1.0f - u2*u2, q2 = (u2/Q)*(u2/Q);
            float H1 = (t1*t1 + G*q1) / (t1*t1 + q1/G);
            float H2 = (t2*t2 + G*q2) / (t2*t2 + q2/G);
            float M1 = (1.0f + a1*a1 + a2*a2 + a1 - a2 + a1*a2) * H1;
            float M2 = (1.0f + a1*a1 + a2*a2 - a1 - a2 - a1*a2) * H2;
            float c0 = (M0 + 2.0f*M2) / 3.0f;
            float c1 = 0.5f * (M1 - M2);
            float c2 = (2.0f*M0 - 3.0f*M1 + M2) / 6.0f;
            // Solve c2*u^2 + c1*u + (c0 - 2*c2) = 0
            float disc = c1*c1 - 4.0f*c2*(c0 - 2.0f*c2);
            float complex u = (-c1 + csqrtf(disc)) / (2.0f * c2);
            // Solve z^2 - u*z + 1 = 0
            float complex z1 = 0.5f * (u + csqrtf(u*u - 4.0f));
            float complex z2 = 0.5f * (u - csqrtf(u*u - 4.0f));
            float complex z = (cabsf(z1) < cabsf(z2)) ? z1 : z2;
            float b1n = -2.0f * crealf(z);
            float b2n = crealf(z)*crealf(z) + cimagf(z)*cimagf(z);
            float b0 = norm_dc ? (s0 / (1.0f + b1n + b2n)) : sqrtf(c2 / b2n);
            float b1 = b0 * b1n;
            float b2 = b0 * b2n;
            int e0 = abs(ulpd(b0, REFS[i].b0)), e1 = abs(ulpd(b1, REFS[i].b1)), e2 = abs(ulpd(b2, REFS[i].b2));
            if (e0 > maxu) maxu = e0; if (e1 > maxu) maxu = e1; if (e2 > maxu) maxu = e2;
            tot += e0 + e1 + e2;
            printf("  norm=%d s%3d: db0=%+4d db1=%+4d db2=%+4d\n", norm_dc, REFS[i].slot, ulpd(b0, REFS[i].b0), ulpd(b1, REFS[i].b1), ulpd(b2, REFS[i].b2));
        }
        printf("Method A norm=%d: max_ulp=%d tot_ulp=%d\n\n", norm_dc, maxu, tot);
    }
    return 0;
}
