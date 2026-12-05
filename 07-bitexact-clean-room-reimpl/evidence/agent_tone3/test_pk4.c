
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

// Evaluate different algebraic expressions for A2(pi/3), A2(2pi/3), H_ana(pi/3), H_ana(2pi/3), and B0,B1,B2->b0,b1,b2!
int main(void) {
    const float PIf = 3.14159265358979323846f;
    const float fs = 48000.0f;

    // First check: how is B0, B1, B2 solved in 3x3 matrix form?
    // Notice: M0 = B0
    //         M1 = 0.75*B0 + 0.25*B1 + 0.75*B2
    //         M2 = 0.25*B0 + 0.75*B1 + 0.75*B2
    // Inverse matrix from [M0, M1, M2] -> [B0, B1, B2]:
    //   B0 = M0
    //   B1 = M0 - 2*M1 + 2*M2
    //   B2 = (-4/3)*M0 + 2*M1 - (2/3)*M2
    // OR from [M0, M1, M2] -> [c0, c1, c2] (where M(w) = c0 + 2*c1*cos(w) + 2*c2*cos(2w)):
    //   c0 = (1/3)*M0 + (2/3)*M2  ? Wait: earlier M0 = c0 + 2c1 + 2c2, M1 = c0 + c1 - c2, M2 = c0 - c1 - c2!
    //   c1 = 0.5*(M1 - M2)
    //   c2 = (1/3)*M0 - 0.5*M1 + (1/6)*M2
    //   c0 = (1/3)*M0 + (2/3)*M2
    // Wait: what about 3-point REAL DFT of [M0, M1, M2, M3]?? No, we don't use M3 (Nyquist)!
    // WAIT A SECOND! Look at the 3x3 system for [b0^2+b1^2+b2^2, b0*b1+b1*b2, b0*b2] OR [B0, B1, B2]:
    // What if we solve for [b0, b1, b2] via:
    //   1) B0, B1, B2 with various groupings (g=0..7)
    //   2) OR direct roots of z-polynomial (spectral factorization via complex roots!)
    //   3) OR Vicanek's exact formula with phi1=0.25, phi2=0.75:
    //      R0 = M0, R1 = M1, R2 = M2
    //      B0 = R0
    //      B1 = R0 + 2*(R2 - R1)
    //      B2 = (4*R1 - 3*R0 - B1) / 3  vs  (4*R1 - 3*R0 - B1) * (1.0f/3.0f)  vs  (4/3)*R1 - R0 - (1/3)*B1!
    // Let's test ALL of those!!

    int best_tot = 999999;
    for (int a_mode = 0; a_mode < 6; a_mode++) {
        for (int h_mode = 0; h_mode < 6; h_mode++) {
            for (int b_mode = 0; b_mode < 12; b_mode++) {
                int tot = 0, maxu = 0;
                for (int i = 0; i < 11; i++) {
                    float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
                    float a1 = REFS[i].a1, a2 = REFS[i].a2;
                    float G = powf(10.0f, g / 20.0f);
                    float A = sqrtf(G);

                    // Compute |A(w)|^2 at 0, pi/3, 2pi/3
                    float s0 = 1.0f + a1 + a2;
                    float A0 = s0 * s0;
                    float A_1, A_2;
                    if (a_mode == 0) {
                        float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = -0.8660254037844386f*(a1 + a2);
                        float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = -0.8660254037844386f*(a1 - a2);
                        A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                    } else if (a_mode == 1) {
                        float c1 = cosf(PIf/3.0f), s1 = sinf(PIf/3.0f);
                        float c2 = cosf(2.0f*PIf/3.0f), s2 = sinf(2.0f*PIf/3.0f);
                        float r1 = 1.0f + a1*c1 + a2*c2, i1 = -a1*s1 - a2*s2;
                        float r2 = 1.0f + a1*c2 + a2*c1, i2 = -a1*s2 + a2*s1;
                        A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                    } else if (a_mode == 2) {
                        float a1s = a1*a1, a2s = a2*a2, a12 = a1*a2;
                        A_1 = 1.0f + a1s + a2s + a1 - a2 + a12;
                        A_2 = 1.0f + a1s + a2s - a1 - a2 - a12;
                    } else if (a_mode == 3) {
                        float A1 = (1.0f - a1 + a2)*(1.0f - a1 + a2);
                        float A2 = -4.0f * a2;
                        A_1 = 0.75f*A0 + 0.25f*A1 + 0.75f*A2;
                        A_2 = 0.25f*A0 + 0.75f*A1 + 0.75f*A2;
                    } else if (a_mode == 4) {
                        // Complex Horner: (1 + z*(a1 + z*a2)) with z = exp(-j*w)
                        float c1 = 0.5f, s1 = -0.8660254037844386f;
                        float c2 = -0.5f, s2 = -0.8660254037844386f;
                        // w = pi/3: z = (c1, s1), z^2 = (c2, s2)
                        float r1 = 1.0f + a1*c1 + a2*c2, i1 = a1*s1 + a2*s2;
                        // w = 2pi/3: z = (c2, s2), z^2 = (c1, -s1)
                        float r2 = 1.0f + a1*c2 + a2*c1, i2 = a1*s2 - a2*s1;
                        A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                    } else {
                        // A(w) via a0=1, c0 = 1+a1^2+a2^2, c1 = a1*(1+a2), c2 = a2:
                        // M = c0 + 2*c1*cos(w) + 2*c2*cos(2w) -> at pi/3: c0 + c1 - c2; at 2pi/3: c0 - c1 - c2!
                        float c0 = 1.0f + a1*a1 + a2*a2;
                        float c1 = a1 * (1.0f + a2);
                        A_1 = c0 + c1 - a2;
                        A_2 = c0 - c1 - a2;
                    }

                    // Compute |H_ana(w)|^2 at fs/6 and fs/3
                    float H1, H2;
                    if (h_mode == 0) {
                        float u1 = (fs/6.0f)/f0, t1 = 1.0f - u1*u1;
                        float u2 = (fs/3.0f)/f0, t2 = 1.0f - u2*u2;
                        H1 = (t1*t1 + (u1*A/Q)*(u1*A/Q)) / (t1*t1 + (u1/(Q*A))*(u1/(Q*A)));
                        H2 = (t2*t2 + (u2*A/Q)*(u2*A/Q)) / (t2*t2 + (u2/(Q*A))*(u2/(Q*A)));
                    } else if (h_mode == 1) {
                        float u1 = (fs/6.0f)/f0, t1 = 1.0f - u1*u1, q1 = u1/Q;
                        float u2 = (fs/3.0f)/f0, t2 = 1.0f - u2*u2, q2 = u2/Q;
                        H1 = (t1*t1 + G*q1*q1) / (t1*t1 + q1*q1/G);
                        H2 = (t2*t2 + G*q2*q2) / (t2*t2 + q2*q2/G);
                    } else if (h_mode == 2) {
                        float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                        float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                        float p1 = w0*w1*A/Q, m1 = w0*w1/(Q*A);
                        float p2 = w0*w2*A/Q, m2 = w0*w2/(Q*A);
                        H1 = (d1*d1 + p1*p1) / (d1*d1 + m1*m1);
                        H2 = (d2*d2 + p2*p2) / (d2*d2 + m2*m2);
                    } else if (h_mode == 3) {
                        float f1 = fs/6.0f, f2 = fs/3.0f;
                        float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                        float p1 = f0*f1*A/Q, m1 = f0*f1/(Q*A);
                        float p2 = f0*f2*A/Q, m2 = f0*f2/(Q*A);
                        H1 = (d1*d1 + p1*p1) / (d1*d1 + m1*m1);
                        H2 = (d2*d2 + p2*p2) / (d2*d2 + m2*m2);
                    } else if (h_mode == 4) {
                        // Normalized freq fn = f0/fs, test at 1/6 and 1/3!
                        float fn = f0 / fs;
                        float d1 = fn*fn - (1.0f/36.0f), d2 = fn*fn - (1.0f/9.0f);
                        float p1 = fn*(1.0f/6.0f)*A/Q, m1 = fn*(1.0f/6.0f)/(Q*A);
                        float p2 = fn*(1.0f/3.0f)*A/Q, m2 = fn*(1.0f/3.0f)/(Q*A);
                        H1 = (d1*d1 + p1*p1) / (d1*d1 + m1*m1);
                        H2 = (d2*d2 + p2*p2) / (d2*d2 + m2*m2);
                    } else {
                        // Analog H(j*u) = (1 - u^2 + j*u*A/Q) / (1 - u^2 + j*u/(Q*A)) -> G via powf(10, g/40)
                        float A2 = powf(10.0f, g / 40.0f);
                        float u1 = (fs/6.0f)/f0, t1 = u1*u1 - 1.0f;
                        float u2 = (fs/3.0f)/f0, t2 = u2*u2 - 1.0f;
                        float n1 = u1 * (A2 / Q), d1 = u1 / (Q * A2);
                        float n2 = u2 * (A2 / Q), d2 = u2 / (Q * A2);
                        H1 = (t1*t1 + n1*n1) / (t1*t1 + d1*d1);
                        H2 = (t2*t2 + n2*n2) / (t2*t2 + d2*d2);
                    }

                    float M0 = A0, M1 = A_1 * H1, M2 = A_2 * H2;
                    float B0 = M0, B1, B2;
                    if (b_mode == 0) {
                        B1 = B0 + 2.0f * (M2 - M1);
                        B2 = (6.0f * M1 - 4.0f * B0 - 2.0f * M2) / 3.0f;
                    } else if (b_mode == 1) {
                        B1 = B0 + 2.0f * (M2 - M1);
                        B2 = (4.0f * M1 - 3.0f * B0 - B1) / 3.0f;
                    } else if (b_mode == 2) {
                        B1 = B0 + 2.0f * (M2 - M1);
                        B2 = 2.0f * M1 - (4.0f/3.0f) * B0 - (2.0f/3.0f) * M2;
                    } else if (b_mode == 3) {
                        B1 = B0 + 2.0f * (M2 - M1);
                        B2 = (4.0f * M1 - 3.0f * B0 - B1) * (1.0f/3.0f);
                    } else if (b_mode == 4) {
                        B1 = B0 - 2.0f * M1 + 2.0f * M2;
                        B2 = -(4.0f/3.0f) * B0 + 2.0f * M1 - (2.0f/3.0f) * M2;
                    } else if (b_mode == 5) {
                        B1 = B0 + 2.0f * (M2 - M1);
                        B2 = (4.0f/3.0f) * (M1 - B0) - (1.0f/3.0f) * (B1 - B0);
                    } else if (b_mode == 6) {
                        // Use c2 = (2*M0 - 3*M1 + M2)/6 -> B2 = -4*c2!
                        B1 = B0 + 2.0f * (M2 - M1);
                        float c2 = (2.0f*M0 - 3.0f*M1 + M2) / 6.0f;
                        B2 = -4.0f * c2;
                    } else if (b_mode == 7) {
                        B1 = B0 + 2.0f * (M2 - M1);
                        float c2 = (1.0f/3.0f)*M0 - 0.5f*M1 + (1.0f/6.0f)*M2;
                        B2 = -4.0f * c2;
                    } else if (b_mode == 8) {
                        // 3x3 solve for [c0, c1, c2], then b0,b1,b2 via:
                        // c0 = (M0 + 2*M2)/3, c1 = 0.5*(M1 - M2), c2 = (2*M0 - 3*M1 + M2)/6
                        // B1 = c0 - 2*c1 + 2*c2, B2 = -4*c2
                        float c0 = (1.0f/3.0f)*M0 + (2.0f/3.0f)*M2;
                        float c1 = 0.5f*(M1 - M2);
                        float c2 = (1.0f/3.0f)*M0 - 0.5f*M1 + (1.0f/6.0f)*M2;
                        B1 = c0 - 2.0f*c1 + 2.0f*c2;
                        B2 = -4.0f * c2;
                    } else if (b_mode == 9) {
                        B1 = B0 + 2.0f * (M2 - M1);
                        B2 = (1.0f/3.0f) * (4.0f*M1 - 3.0f*B0 - B1);
                    } else if (b_mode == 10) {
                        B1 = B0 + 2.0f * (M2 - M1);
                        B2 = (4.0f/3.0f)*M1 - B0 - (1.0f/3.0f)*B1;
                    } else {
                        // b_mode == 11: B2 = 2*(3*M1 - 2*B0 - M2)/3
                        B1 = B0 + 2.0f * (M2 - M1);
                        B2 = 2.0f * (3.0f*M1 - 2.0f*B0 - M2) / 3.0f;
                    }
                    float sB0 = (b_mode >= 9) ? s0 : sqrtf(B0);
                    float sB1 = sqrtf(B1);
                    float W = 0.5f * (sB0 + sB1);
                    float b1 = 0.5f * (sB0 - sB1);
                    float disc = W*W + B2;
                    float b0 = (disc >= 0.0f) ? (0.5f * (W + sqrtf(disc))) : (0.5f * W);
                    float b2 = W - b0;
                    int u0 = abs(ulpd(b0, REFS[i].b0)), u1 = abs(ulpd(b1, REFS[i].b1)), u2 = abs(ulpd(b2, REFS[i].b2));
                    if (u0 > maxu) maxu = u0; if (u1 > maxu) maxu = u1; if (u2 > maxu) maxu = u2;
                    tot += u0 + u1 + u2;
                }
                if (tot < best_tot) {
                    best_tot = tot;
                    printf("NEW BEST a=%d h=%d b=%2d: max_ulp=%3d tot_ulp=%4d\n", a_mode, h_mode, b_mode, maxu, tot);
                }
            }
        }
    }
    return 0;
}
