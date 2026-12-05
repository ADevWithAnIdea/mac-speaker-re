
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

// Check what M1 and M2 values (in float32 ULPs around exact f64 M1, M2) can hit 0 ULP on b0, b1, b2!
static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if (x == 0.0f) return 0.0f;
    if ((int32_t)u < 0) u = (uint32_t)((int32_t)u - d);
    else u = (uint32_t)((int32_t)u + d);
    float r; memcpy(&r, &u, 4); return r;
}

int main(void) {
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    const float fs = 48000.0f;

    // 1. Check whether ANY (dM1, dM2) within +-4 ULP of exact f64 M1, M2 hits (0, 0, 0) on b0, b1, b2
    //    using standard B0,B1,B2 solver!
    printf("=== 1. Find exact (dM1, dM2) ULP offsets from f64 that give (0,0,0) on b0,b1,b2 ===\n");
    for (int i = 0; i < 11; i++) {
        double f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
        double a1 = REFS[i].a1, a2 = REFS[i].a2;
        double G = pow(10.0, g/20.0), A = sqrt(G);
        double u1 = 8000.0/f0, t1 = 1-u1*u1, H1 = (t1*t1+(u1*A/Q)*(u1*A/Q))/(t1*t1+(u1/(Q*A))*(u1/(Q*A)));
        double u2 = 16000.0/f0, t2 = 1-u2*u2, H2 = (t2*t2+(u2*A/Q)*(u2*A/Q))/(t2*t2+(u2/(Q*A))*(u2/(Q*A)));
        float s0 = 1.0f + REFS[i].a1 + REFS[i].a2;
        float M0 = s0 * s0;
        float M1_0 = (float)((1 + a1*a1 + a2*a2 + a1 - a2 + a1*a2) * H1);
        float M2_0 = (float)((1 + a1*a1 + a2*a2 - a1 - a2 - a1*a2) * H2);
        int best = 999, bm1 = 0, bm2 = 0;
        for (int dm1 = -6; dm1 <= 6; dm1++) {
            float M1 = step_ulp(M1_0, dm1);
            for (int dm2 = -6; dm2 <= 6; dm2++) {
                float M2 = step_ulp(M2_0, dm2);
                float B1 = M0 - 2.0f*M1 + 2.0f*M2;
                float B2 = (6.0f*M1 - 4.0f*M0 - 2.0f*M2) / 3.0f;
                float sB1 = sqrtf(B1);
                float W = 0.5f*(s0 + sB1);
                float b1 = 0.5f*(s0 - sB1);
                float b0 = 0.5f*(W + sqrtf(W*W + B2));
                float b2 = W - b0;
                int e = abs(ulpd(b0, REFS[i].b0)) + abs(ulpd(b1, REFS[i].b1)) + abs(ulpd(b2, REFS[i].b2));
                if (e < best) { best = e; bm1 = dm1; bm2 = dm2; }
            }
        }
        // Also compare M1, M2 of am=5 hm=4 against M1_0, M2_0!
        float a1f = REFS[i].a1, a2f = REFS[i].a2;
        float r1 = 1.0f + 0.5f*a1f - 0.5f*a2f, i1 = 0.8660254037844386f*(a1f+a2f);
        float r2 = 1.0f - 0.5f*a1f - 0.5f*a2f, i2 = 0.8660254037844386f*(a1f-a2f);
        float w0f = 2.0f*PIf*(REFS[i].f0/fs), w1f = PIf/3.0f, w2f = 2.0f*PIf/3.0f;
        float d1f = w0f*w0f - w1f*w1f, d2f = w0f*w0f - w2f*w2f;
        float q1f = w0f*w1f/REFS[i].Q, q2f = w0f*w2f/REFS[i].Q;
        float Gf = powf(10.0f, REFS[i].g/20.0f);
        float M1_54 = (r1*r1 + i1*i1) * ((d1f*d1f + Gf*q1f*q1f)/(d1f*d1f + q1f*q1f/Gf));
        float M2_54 = (r2*r2 + i2*i2) * ((d2f*d2f + Gf*q2f*q2f)/(d2f*d2f + q2f*q2f/Gf));
        printf("  s%3d: best_err=%2d at (dm1=%+2d, dm2=%+2d) | am5hm4=(%+2d, %+2d)\n",
               REFS[i].slot, best, bm1, bm2, ulpd(M1_54, M1_0), ulpd(M2_54, M2_0));
    }
    return 0;
}
