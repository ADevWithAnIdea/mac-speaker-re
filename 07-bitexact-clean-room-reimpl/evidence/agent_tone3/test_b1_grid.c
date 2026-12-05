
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

    int best_b1 = 999;
    for (int am = 0; am < 10; am++) {
        for (int hm = 0; hm < 8; hm++) {
            for (int b1m = 0; b1m < 4; b1m++) {
                int tot_b1 = 0, e_b1[11];
                for (int i = 0; i < 11; i++) {
                    float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
                    float a1 = REFS[i].a1, a2 = REFS[i].a2;
                    float G = powf(10.0f, g / 20.0f), A = sqrtf(G);
                    float s0 = 1.0f + a1 + a2;
                    float M0 = s0 * s0;

                    float A_1 = 0, A_2 = 0;
                    if (am == 0) {
                        A_1 = 1.0f + a1*a1 + a2*a2 + a1 - a2 + a1*a2;
                        A_2 = 1.0f + a1*a1 + a2*a2 - a1 - a2 - a1*a2;
                    } else if (am == 1) {
                        float base = 1.0f + a1*a1 + a2*a2 - a2;
                        float diff = a1 * (1.0f + a2);
                        A_1 = base + diff;
                        A_2 = base - diff;
                    } else if (am == 2) {
                        float base = (1.0f - a2) + a1*a1 + a2*a2;
                        float diff = a1 + a1*a2;
                        A_1 = base + diff;
                        A_2 = base - diff;
                    } else if (am == 3) {
                        float c0 = 1.0f + a1*a1 + a2*a2;
                        float c1 = a1 * (1.0f + a2);
                        A_1 = c0 + c1 - a2;
                        A_2 = c0 - c1 - a2;
                    } else if (am == 4) {
                        // (1 - a2)^2 + a2 + a1^2 +- a1*(1+a2)
                        float base = (1.0f - a2)*(1.0f - a2) + a2 + a1*a1;
                        float diff = a1 * (1.0f + a2);
                        A_1 = base + diff; A_2 = base - diff;
                    } else if (am == 5) {
                        float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = 0.8660254037844386f*(a1+a2);
                        float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = 0.8660254037844386f*(a1-a2);
                        A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                    } else if (am == 6) {
                        float s3 = sqrtf(3.0f) * 0.5f;
                        float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s3*(a1+a2);
                        float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s3*(a1-a2);
                        A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                    } else if (am == 7) {
                        // a1^2 + a2^2 + 1 - a2 +- a1*(1+a2)
                        float base = a1*a1 + a2*a2 + 1.0f - a2;
                        float diff = a1 * (1.0f + a2);
                        A_1 = base + diff; A_2 = base - diff;
                    } else if (am == 8) {
                        // (1 + a2)*(1 + a2) + a1*a1 - 3*a2 +- a1*(1+a2)
                        float s = 1.0f + a2;
                        float base = s*s + a1*a1 - 3.0f*a2;
                        float diff = a1 * s;
                        A_1 = base + diff; A_2 = base - diff;
                    } else {
                        // a1*(a1 + 1 + a2) + 1 - a2 + a2*a2
                        A_1 = a1*(a1 + 1.0f + a2) + 1.0f - a2 + a2*a2;
                        A_2 = a1*(a1 - 1.0f - a2) + 1.0f - a2 + a2*a2;
                    }

                    float H1 = 0, H2 = 0;
                    if (hm == 0) {
                        float u1 = (fs/6.0f)/f0, t1 = 1.0f - u1*u1, q1 = (u1/Q)*(u1/Q);
                        float u2 = (fs/3.0f)/f0, t2 = 1.0f - u2*u2, q2 = (u2/Q)*(u2/Q);
                        H1 = (t1*t1 + G*q1) / (t1*t1 + q1/G);
                        H2 = (t2*t2 + G*q2) / (t2*t2 + q2/G);
                    } else if (hm == 1) {
                        float u1 = (fs/6.0f)/f0, t1 = 1.0f - u1*u1;
                        float u2 = (fs/3.0f)/f0, t2 = 1.0f - u2*u2;
                        float n1 = u1*A/Q, d1 = u1/(Q*A), n2 = u2*A/Q, d2 = u2/(Q*A);
                        H1 = (t1*t1 + n1*n1) / (t1*t1 + d1*d1);
                        H2 = (t2*t2 + n2*n2) / (t2*t2 + d2*d2);
                    } else if (hm == 2) {
                        float f1 = fs/6.0f, f2 = fs/3.0f;
                        float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                        float q1 = f0*f1/Q, q2 = f0*f2/Q;
                        H1 = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
                        H2 = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);
                    } else if (hm == 3) {
                        float f1 = fs/6.0f, f2 = fs/3.0f;
                        float d1 = f1*f1 - f0*f0, d2 = f2*f2 - f0*f0;
                        float n1 = f0*f1*A/Q, m1 = f0*f1/(Q*A);
                        float n2 = f0*f2*A/Q, m2 = f0*f2/(Q*A);
                        H1 = (d1*d1 + n1*n1) / (d1*d1 + m1*m1);
                        H2 = (d2*d2 + n2*n2) / (d2*d2 + m2*m2);
                    } else if (hm == 4) {
                        float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                        float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                        float q1 = w0*w1/Q, q2 = w0*w2/Q;
                        H1 = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
                        H2 = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);
                    } else if (hm == 5) {
                        // u = f0/f instead of f/f0!
                        float u1 = f0/(fs/6.0f), t1 = 1.0f - u1*u1, q1 = (u1/Q)*(u1/Q);
                        float u2 = f0/(fs/3.0f), t2 = 1.0f - u2*u2, q2 = (u2/Q)*(u2/Q);
                        H1 = (t1*t1 + G*q1) / (t1*t1 + q1/G);
                        H2 = (t2*t2 + G*q2) / (t2*t2 + q2/G);
                    } else if (hm == 6) {
                        // (f/f0 - f0/f)^2 + G/Q^2  /  (f/f0 - f0/f)^2 + 1/(G*Q^2) !
                        float u1 = (fs/6.0f)/f0, x1 = u1 - 1.0f/u1;
                        float u2 = (fs/3.0f)/f0, x2 = u2 - 1.0f/u2;
                        float iQ2 = 1.0f/(Q*Q);
                        H1 = (x1*x1 + G*iQ2) / (x1*x1 + iQ2/G);
                        H2 = (x2*x2 + G*iQ2) / (x2*x2 + iQ2/G);
                    } else {
                        // 1 + (G - 1/G) / (Q^2*(u - 1/u)^2 + 1/G) !
                        float u1 = (fs/6.0f)/f0, x1 = Q*(u1 - 1.0f/u1);
                        float u2 = (fs/3.0f)/f0, x2 = Q*(u2 - 1.0f/u2);
                        H1 = (x1*x1 + G) / (x1*x1 + 1.0f/G);
                        H2 = (x2*x2 + G) / (x2*x2 + 1.0f/G);
                    }

                    float M1 = A_1 * H1, M2 = A_2 * H2;
                    float B1;
                    if (b1m == 0) B1 = M0 + 2.0f * (M2 - M1);
                    else if (b1m == 1) B1 = M0 - 2.0f * M1 + 2.0f * M2;
                    else if (b1m == 2) B1 = 2.0f * M2 - 2.0f * M1 + M0;
                    else B1 = (M0 + 2.0f * M2) - 2.0f * M1;
                    float b1 = 0.5f * (s0 - sqrtf(B1));
                    e_b1[i] = ulpd(b1, REFS[i].b1);
                    tot_b1 += abs(e_b1[i]);
                }
                if (tot_b1 < best_b1) {
                    best_b1 = tot_b1;
                    printf("BEST b1 (tot=%2d) am=%d hm=%d b1m=%d:", tot_b1, am, hm, b1m);
                    for (int i = 0; i < 11; i++) printf(" %+d", e_b1[i]);
                    printf("\n");
                }
            }
        }
    }
    return 0;
}
