
#include <math.h>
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
    const float PIf = 3.14159265358979323846f;

    // Test am=5, hm=4, b1m=1 with all B2 solvers (0..11)!
    for (int b_mode = 0; b_mode < 12; b_mode++) {
        int tot = 0, maxu = 0;
        for (int i = 0; i < 11; i++) {
            float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
            float a1 = REFS[i].a1, a2 = REFS[i].a2;
            float G = powf(10.0f, g / 20.0f);
            float s0 = 1.0f + a1 + a2;
            float M0 = s0 * s0;

            float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = 0.8660254037844386f*(a1+a2);
            float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = 0.8660254037844386f*(a1-a2);
            float A_1 = r1*r1 + i1*i1, A_2 = r2*r2 + i2*i2;

            float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
            float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
            float q1 = w0*w1/Q, q2 = w0*w2/Q;
            float H1 = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
            float H2 = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);

            float M1 = A_1 * H1, M2 = A_2 * H2;
            float B0 = M0;
            float B1 = M0 - 2.0f*M1 + 2.0f*M2;
            float B2;
            if (b_mode == 0) B2 = (6.0f*M1 - 4.0f*B0 - 2.0f*M2) / 3.0f;
            else if (b_mode == 1) B2 = (4.0f*M1 - 3.0f*B0 - B1) / 3.0f;
            else if (b_mode == 2) B2 = 2.0f*M1 - (4.0f/3.0f)*B0 - (2.0f/3.0f)*M2;
            else if (b_mode == 3) B2 = (4.0f*M1 - 3.0f*B0 - B1) * (1.0f/3.0f);
            else if (b_mode == 4) B2 = -(4.0f/3.0f)*B0 + 2.0f*M1 - (2.0f/3.0f)*M2;
            else if (b_mode == 5) B2 = (4.0f/3.0f)*M1 - B0 - (1.0f/3.0f)*B1;
            else if (b_mode == 6) B2 = 2.0f*(3.0f*M1 - 2.0f*B0 - M2) / 3.0f;
            else if (b_mode == 7) B2 = (-4.0f*B0 + 6.0f*M1 - 2.0f*M2) * (1.0f/3.0f);
            else if (b_mode == 8) B2 = -4.0f * ((2.0f*B0 - 3.0f*M1 + M2) / 6.0f);
            else if (b_mode == 9) B2 = -4.0f * ((1.0f/3.0f)*B0 - 0.5f*M1 + (1.0f/6.0f)*M2);
            else if (b_mode == 10) B2 = (4.0f/3.0f)*(M1 - B0) - (1.0f/3.0f)*(B1 - B0);
            else B2 = 2.0f*M1 - (2.0f/3.0f)*M2 - (4.0f/3.0f)*B0;

            float sB1 = sqrtf(B1);
            float W = 0.5f * (s0 + sB1);
            float b1 = 0.5f * (s0 - sB1);
            float disc = W*W + B2;
            float b0 = 0.5f * (W + sqrtf(disc));
            float b2 = W - b0;
            int u0 = abs(ulpd(b0, REFS[i].b0)), u1 = abs(ulpd(b1, REFS[i].b1)), u2 = abs(ulpd(b2, REFS[i].b2));
            if (u0 > maxu) maxu = u0; if (u1 > maxu) maxu = u1; if (u2 > maxu) maxu = u2;
            tot += u0 + u1 + u2;
        }
        printf("b_mode=%2d: max_ulp=%3d tot_ulp=%4d\n", b_mode, maxu, tot);
    }

    // Print detailed per-slot for b_mode=5!
    printf("\nDetailed per-slot for b_mode=2 (NO-FMA):\n");
    for (int i = 0; i < 11; i++) {
        float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
        float a1 = REFS[i].a1, a2 = REFS[i].a2;
        float G = powf(10.0f, g / 20.0f);
        float s0 = 1.0f + a1 + a2;
        float M0 = s0 * s0;
        float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = 0.8660254037844386f*(a1+a2);
        float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = 0.8660254037844386f*(a1-a2);
        float A_1 = r1*r1 + i1*i1, A_2 = r2*r2 + i2*i2;
        float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
        float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
        float q1 = w0*w1/Q, q2 = w0*w2/Q;
        float H1 = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
        float H2 = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);
        float M1 = A_1 * H1, M2 = A_2 * H2;
        float B1 = M0 - 2.0f*M1 + 2.0f*M2;
        float B2 = 2.0f*M1 - (4.0f/3.0f)*M0 - (2.0f/3.0f)*M2;
        float sB1 = sqrtf(B1);
        float W = 0.5f * (s0 + sB1);
        float b1 = 0.5f * (s0 - sB1);
        float b0 = 0.5f * (W + sqrtf(W*W + B2));
        float b2 = W - b0;
        printf("  s%3d: db0=%+4d db1=%+2d db2=%+4d\n", REFS[i].slot, ulpd(b0, REFS[i].b0), ulpd(b1, REFS[i].b1), ulpd(b2, REFS[i].b2));
    }
    return 0;
}
