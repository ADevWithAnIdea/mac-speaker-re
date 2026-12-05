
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

// WAIT A SECOND!
// What if Tone3 computes the 3-point matching using:
//   - A 6-point or 4-point FFT / DFT?!
//   - OR Vicanek's exact formula with phi0, phi1, phi2 computed via sinf(w/2)^2 for w = 0, pi/3, 2*pi/3?
//   - OR solving a 3x3 linear system (Gaussian elimination / Cramer's rule) for [B0, B1, B2] or [c0, c1, c2]?
//   - OR: CHECK WHAT HAPPENS WHEN WE USE f32 H1, H2 AT w1, w2 WITH f32 |H_ana| = sqrt(num/den) -> M = (|A|*|H|)^2!!
// Let's check b1 ULP error (ONLY b1!) across a wide set of M1, M2, B1 formulas!
int main(void) {
    const float PIf = 3.14159265358979323846f;
    const float fs = 48000.0f;

    // Check b1 error on f0=98..102 AND all 11 slots for different ways of computing B1!
    for (int mode = 0; mode < 12; mode++) {
        int tot_b1 = 0;
        int e_b1[11];
        for (int i = 0; i < 11; i++) {
            float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
            float a1 = REFS[i].a1, a2 = REFS[i].a2;
            float G = powf(10.0f, g / 20.0f), A = sqrtf(G);
            float s0 = 1.0f + a1 + a2;
            float M0 = s0 * s0;
            float H1, H2, A_1, A_2;
            {
                float u1 = (fs/6.0f)/f0, t1 = 1.0f - u1*u1, q1 = (u1/Q)*(u1/Q);
                float u2 = (fs/3.0f)/f0, t2 = 1.0f - u2*u2, q2 = (u2/Q)*(u2/Q);
                H1 = (t1*t1 + G*q1) / (t1*t1 + q1/G);
                H2 = (t2*t2 + G*q2) / (t2*t2 + q2/G);
            }
            if (mode == 0) { // exact f64 B1 -> f32 b1
                double a1d=a1, a2d=a2, Ad=sqrt(pow(10.0,(double)g/20.0)), Qd=Q;
                double u1=8000.0/f0, t1=1-u1*u1, h1=(t1*t1+(u1*Ad/Qd)*(u1*Ad/Qd))/(t1*t1+(u1/(Qd*Ad))*(u1/(Qd*Ad)));
                double u2=16000.0/f0, t2=1-u2*u2, h2=(t2*t2+(u2*Ad/Qd)*(u2*Ad/Qd))/(t2*t2+(u2/(Qd*Ad))*(u2/(Qd*Ad)));
                double m0=(1+a1d+a2d)*(1+a1d+a2d);
                double m1=(1+a1d*a1d+a2d*a2d+a1d-a2d+a1d*a2d)*h1;
                double m2=(1+a1d*a1d+a2d*a2d-a1d-a2d-a1d*a2d)*h2;
                float b1 = (float)(0.5*(sqrt(m0) - sqrt(m0 + 2*(m2 - m1))));
                e_b1[i] = ulpd(b1, REFS[i].b1);
            } else {
                // Various f32 A_1, A_2 and H1, H2!
                if (mode == 1) {
                    A_1 = 1.0f + a1*a1 + a2*a2 + a1 - a2 + a1*a2;
                    A_2 = 1.0f + a1*a1 + a2*a2 - a1 - a2 - a1*a2;
                } else if (mode == 2) {
                    float A1 = (1.0f-a1+a2)*(1.0f-a1+a2), A2 = -4.0f*a2;
                    A_1 = 0.75f*M0 + 0.25f*A1 + 0.75f*A2;
                    A_2 = 0.25f*M0 + 0.75f*A1 + 0.75f*A2;
                } else if (mode == 3) {
                    // Using sinf(w/2)^2!
                    float p1 = sinf(PIf/6.0f); p1 *= p1; float p0 = 1.0f - p1;
                    float q1 = sinf(PIf/3.0f); q1 *= q1; float q0 = 1.0f - q1;
                    float A1 = (1.0f-a1+a2)*(1.0f-a1+a2), A2 = -4.0f*a2;
                    A_1 = p0*M0 + p1*A1 + 4.0f*p0*p1*A2;
                    A_2 = q0*M0 + q1*A1 + 4.0f*q0*q1*A2;
                } else if (mode == 4) {
                    // Using (|A| * |H|)^2 (sqrt first!)
                    float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = -0.8660254037844386f*(a1+a2);
                    float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = -0.8660254037844386f*(a1-a2);
                    float m1a = sqrtf(r1*r1+i1*i1) * sqrtf(H1);
                    float m2a = sqrtf(r2*r2+i2*i2) * sqrtf(H2);
                    A_1 = m1a*m1a / H1; A_2 = m2a*m2a / H2;
                } else if (mode == 5) {
                    // General 2x2 solve using sinf(PIf/6)^2 and sinf(PIf/3)^2!
                    float p1 = sinf(PIf/6.0f); p1 *= p1; float p0 = 1.0f - p1; float p2 = 4.0f*p0*p1;
                    float q1 = sinf(PIf/3.0f); q1 *= q1; float q0 = 1.0f - q1; float q2 = 4.0f*q0*q1;
                    float A1 = (1.0f-a1+a2)*(1.0f-a1+a2), A2 = -4.0f*a2;
                    float M1 = (p0*M0 + p1*A1 + p2*A2) * H1;
                    float M2 = (q0*M0 + q1*A1 + q2*A2) * H2;
                    // Solve p1*B1 + p2*B2 = M1 - p0*M0; q1*B1 + q2*B2 = M2 - q0*M0
                    float rhs1 = M1 - p0*M0, rhs2 = M2 - q0*M0;
                    float det = p1*q2 - q1*p2;
                    float B1 = (rhs1*q2 - rhs2*p2) / det;
                    float b1 = 0.5f * (s0 - sqrtf(B1));
                    e_b1[i] = ulpd(b1, REFS[i].b1);
                    tot_b1 += abs(e_b1[i]);
                    continue;
                } else if (mode == 6) {
                    // General 3x3 solve of [1, 2*cos(w), 2*cos(2w)] * [c0, c1, c2] = [M0, M1, M2] with cosf!
                    float c11 = cosf(PIf/3.0f), c12 = cosf(2.0f*PIf/3.0f);
                    float c21 = cosf(2.0f*PIf/3.0f), c22 = cosf(4.0f*PIf/3.0f);
                    float s11 = sinf(PIf/3.0f), s12 = sinf(2.0f*PIf/3.0f);
                    float s21 = sinf(2.0f*PIf/3.0f), s22 = sinf(4.0f*PIf/3.0f);
                    float r1 = 1.0f + a1*c11 + a2*c12, im1 = -a1*s11 - a2*s12;
                    float r2 = 1.0f + a1*c21 + a2*c22, im2 = -a1*s21 - a2*s22;
                    A_1 = r1*r1 + im1*im1; A_2 = r2*r2 + im2*im2;
                } else {
                    // mode 7..11: check if b1 is close to a1 when f0 is low -> wait: on f0=99, b1 - b1_f64 = +1.815e-7 (+1.5 ULP),
                    // on f0=101, b1 - b1_f64 = -1.577e-7 (-1.3 ULP)!
                    // Wait: what about H_ana evaluated via (1 - G)/(1 + ...) or bilinear?! No, we verified exact analog H_ana at 8k & 16k!
                    A_1 = 1.0f + a1*a1 + a2*a2 + a1 - a2 + a1*a2;
                    A_2 = 1.0f + a1*a1 + a2*a2 - a1 - a2 - a1*a2;
                }
                float M1 = A_1 * H1, M2 = A_2 * H2;
                float B1 = M0 + 2.0f * (M2 - M1);
                float b1 = 0.5f * (s0 - sqrtf(B1));
                e_b1[i] = ulpd(b1, REFS[i].b1);
            }
            tot_b1 += abs(e_b1[i]);
        }
        if (mode <= 6) {
            printf("mode %d (tot_b1=%2d):", mode, tot_b1);
            for (int i = 0; i < 11; i++) printf(" %+d", e_b1[i]);
            printf("\n");
        }
    }
    return 0;
}
