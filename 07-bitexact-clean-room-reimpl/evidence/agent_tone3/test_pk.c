#include <stdlib.h>

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int slot;
    float f0, Q, g;
    float b0, b1, b2, a1, a2;
} RefSlot;

static const RefSlot REFS[6] = {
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
};

static int ulpd(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    if ((ua >> 31) != (ub >> 31)) return 999999;
    return (ua >> 31) ? (int)(ub - ua) : (int)(ua - ub);
}

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const float fs = 48000.0f;

    printf("=== 1. Test a1, a2 variants across all 6 BOOST slots ===\n");
    for (int v = 0; v < 8; v++) {
        int max_u = 0, tot_u = 0;
        for (int i = 0; i < 6; i++) {
            float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
            float A, w0, Qp, q, a1, a2;
            if (v == 0) { // powf(10, g/40), w0 = 2*PIf*f0/fs
                A = powf(10.0f, g / 40.0f);
                w0 = 2.0f * PIf * f0 / fs;
            } else if (v == 1) { // sqrtf(powf(10, g/20)), w0 = 2*PIf*(f0/fs)
                A = sqrtf(powf(10.0f, g / 20.0f));
                w0 = 2.0f * PIf * (f0 / fs);
            } else if (v == 2) { // powf(10, g/40), w0 = (2*PIf/fs)*f0
                A = powf(10.0f, g / 40.0f);
                w0 = (2.0f * PIf / fs) * f0;
            } else if (v == 3) { // expf(g * logf(10)/40), w0 = 2*PIf*f0/fs
                A = expf(g * 0.05756462732485114f);
                w0 = 2.0f * PIf * f0 / fs;
            } else if (v == 4) { // __exp10f(g/40), w0 = 2*PIf*f0/fs
                A = __exp10f(g / 40.0f);
                w0 = 2.0f * PIf * f0 / fs;
            } else if (v == 5) { // __exp10f(g * 0.025f), w0 = (2*PIf/fs)*f0
                A = __exp10f(g * 0.025f);
                w0 = (2.0f * PIf / fs) * f0;
            } else if (v == 6) { // powf(10, g*0.025f), w0 = 2*PIf*f0/fs, q = w0 / (2*Q*A) vs (w0/(2*Q))/A
                A = powf(10.0f, g * 0.025f);
                w0 = 2.0f * PIf * f0 / fs;
            } else { // double w0 -> float?
                A = (float)pow(10.0, (double)g / 40.0);
                w0 = (float)(2.0 * 3.14159265358979323846 * (double)f0 / 48000.0);
            }
            Qp = Q * A;
            q = (v == 6) ? ((w0 * 0.5f) / Qp) : (w0 / (2.0f * Qp));
            float disc = (v == 6) ? (1.0f - (0.5f/Qp)*(0.5f/Qp)) : (1.0f - 1.0f / (4.0f * Qp * Qp));
            a1 = -2.0f * expf(-q) * cosf(w0 * sqrtf(disc));
            a2 = expf(-2.0f * q);
            int u1 = abs(ulpd(a1, REFS[i].a1)), u2 = abs(ulpd(a2, REFS[i].a2));
            if (u1 > max_u) max_u = u1;
            if (u2 > max_u) max_u = u2;
            tot_u += u1 + u2;
        }
        printf("  v=%d: max_ulp=%2d tot_ulp=%2d\n", v, max_u, tot_u);
    }

    // Print per-slot details for v=0, 1, 2, 4, 5!
    printf("\n=== 2. Check exact b0, b1, b2 spectral factorization variants (using EXACT ref a1, a2) ===\n");
    for (int m = 0; m < 8; m++) {
        int max_u = 0, tot_u = 0;
        for (int i = 0; i < 6; i++) {
            float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
            float a1 = REFS[i].a1, a2 = REFS[i].a2;
            float G = powf(10.0f, g / 20.0f);
            float A = sqrtf(G);
            // Compute M0, M1, M2 in different algebraic forms!
            float A0 = (1.0f + a1 + a2); A0 = A0 * A0;
            float A1 = (1.0f - a1 + a2); A1 = A1 * A1;
            float A2_v = -4.0f * a2;
            float H1_sq, H2_sq;
            {
                float u1 = (fs / 6.0f) / f0; float t1 = 1.0f - u1*u1;
                float u2 = (fs / 3.0f) / f0; float t2 = 1.0f - u2*u2;
                float qa = Q * A, qia = Q / A;
                H1_sq = (t1*t1 + (u1/qia)*(u1/qia)) / (t1*t1 + (u1/qa)*(u1/qa));
                H2_sq = (t2*t2 + (u2/qia)*(u2/qia)) / (t2*t2 + (u2/qa)*(u2/qa));
            }
            float M0, M1, M2;
            if (m == 0) { // Exact trig 0.5 / 0.75 via 1+a1^2+a2^2...
                M0 = A0;
                M1 = (1.0f + a1*a1 + a2*a2 + a1 - a2 + a1*a2) * H1_sq;
                M2 = (1.0f + a1*a1 + a2*a2 - a1 - a2 - a1*a2) * H2_sq;
            } else if (m == 1) { // Vicanek A0, A1, A2 basis
                M0 = A0;
                M1 = (0.75f * A0 + 0.25f * A1 + 0.75f * A2_v) * H1_sq;
                M2 = (0.25f * A0 + 0.75f * A1 + 0.75f * A2_v) * H2_sq;
            } else if (m == 2) { // re/im with 0.5 and sqrt(3)/2
                M0 = A0;
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = -0.8660254037844386f*(a1 + a2);
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = -0.8660254037844386f*(a1 - a2);
                M1 = (r1*r1 + i1*i1) * H1_sq;
                M2 = (r2*r2 + i2*i2) * H2_sq;
            } else if (m == 3) { // Same as m=1, but solve via c0, c1, c2!
                M0 = A0;
                M1 = (0.75f * A0 + 0.25f * A1 + 0.75f * A2_v) * H1_sq;
                M2 = (0.25f * A0 + 0.75f * A1 + 0.75f * A2_v) * H2_sq;
            } else if (m == 4) { // Same as m=0, solve via c0, c1, c2!
                M0 = A0;
                M1 = (1.0f + a1*a1 + a2*a2 + a1 - a2 + a1*a2) * H1_sq;
                M2 = (1.0f + a1*a1 + a2*a2 - a1 - a2 - a1*a2) * H2_sq;
            } else if (m == 5) { // f64 M0, M1, M2 -> f32 B0, B1, B2!
                double a1d = a1, a2d = a2;
                double A0d = (1+a1d+a2d)*(1+a1d+a2d);
                double u1 = (48000.0/6.0)/(double)f0, t1 = 1-u1*u1;
                double u2 = (48000.0/3.0)/(double)f0, t2 = 1-u2*u2;
                double Ad = pow(10.0, (double)g/40.0), Qd = Q;
                double H1d = (t1*t1 + (u1*Ad/Qd)*(u1*Ad/Qd)) / (t1*t1 + (u1/(Qd*Ad))*(u1/(Qd*Ad)));
                double H2d = (t2*t2 + (u2*Ad/Qd)*(u2*Ad/Qd)) / (t2*t2 + (u2/(Qd*Ad))*(u2/(Qd*Ad)));
                M0 = (float)A0d;
                M1 = (float)((1 + a1d*a1d + a2d*a2d + a1d - a2d + a1d*a2d) * H1d);
                M2 = (float)((1 + a1d*a1d + a2d*a2d - a1d - a2d - a1d*a2d) * H2d);
            } else if (m == 6) { // f64 ALL the way (using f32 a1, a2)!
                double a1d = a1, a2d = a2;
                double A0d = (1+a1d+a2d)*(1+a1d+a2d);
                double u1 = (48000.0/6.0)/(double)f0, t1 = 1-u1*u1;
                double u2 = (48000.0/3.0)/(double)f0, t2 = 1-u2*u2;
                double Ad = pow(10.0, (double)g/40.0), Qd = Q;
                double H1d = (t1*t1 + (u1*Ad/Qd)*(u1*Ad/Qd)) / (t1*t1 + (u1/(Qd*Ad))*(u1/(Qd*Ad)));
                double H2d = (t2*t2 + (u2*Ad/Qd)*(u2*Ad/Qd)) / (t2*t2 + (u2/(Qd*Ad))*(u2/(Qd*Ad)));
                double M0d = A0d;
                double M1d = (1 + a1d*a1d + a2d*a2d + a1d - a2d + a1d*a2d) * H1d;
                double M2d = (1 + a1d*a1d + a2d*a2d - a1d - a2d - a1d*a2d) * H2d;
                double B0d = M0d, B1d = B0d + 2*(M2d - M1d), B2d = (6*M1d - 4*B0d - 2*M2d)/3.0;
                double Wd = 0.5*(sqrt(B0d) + sqrt(B1d));
                float b1 = (float)(0.5*(sqrt(B0d) - sqrt(B1d)));
                float b0 = (float)(0.5*(Wd + sqrt(Wd*Wd + B2d)));
                float b2 = (float)(Wd - b0);
                int u0 = abs(ulpd(b0, REFS[i].b0)), u1i = abs(ulpd(b1, REFS[i].b1)), u2i = abs(ulpd(b2, REFS[i].b2));
                if (u0 > max_u) max_u = u0; if (u1i > max_u) max_u = u1i; if (u2i > max_u) max_u = u2i;
                tot_u += u0 + u1i + u2i;
                continue;
            } else { // m == 7: cosf/sinf
                M0 = A0;
                float w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                float r1 = 1.0f + a1*cosf(w1) + a2*cosf(2*w1), i1 = -a1*sinf(w1) - a2*sinf(2*w1);
                float r2 = 1.0f + a1*cosf(w2) + a2*cosf(2*w2), i2 = -a1*sinf(w2) - a2*sinf(2*w2);
                M1 = (r1*r1 + i1*i1) * H1_sq;
                M2 = (r2*r2 + i2*i2) * H2_sq;
            }
            float b0, b1, b2;
            if (m == 3 || m == 4) {
                float c0 = (M0 + 2.0f * M2) / 3.0f;
                float c1 = 0.5f * (M1 - M2);
                float c2 = (2.0f * M0 - 3.0f * M1 + M2) / 6.0f;
                float s0 = sqrtf(c0 + 2.0f*c1 + 2.0f*c2);
                float s1 = sqrtf(c0 - 2.0f*c1 + 2.0f*c2);
                float W = 0.5f * (s0 + s1);
                b1 = 0.5f * (s0 - s1);
                b0 = 0.5f * (W + sqrtf(W*W - 4.0f*c2));
                b2 = W - b0;
            } else {
                float B0 = M0;
                float B1 = B0 + 2.0f * (M2 - M1);
                float B2 = (6.0f * M1 - 4.0f * B0 - 2.0f * M2) / 3.0f;
                float sB0 = sqrtf(B0), sB1 = sqrtf(B1);
                float W = 0.5f * (sB0 + sB1);
                b1 = 0.5f * (sB0 - sB1);
                b0 = 0.5f * (W + sqrtf(W*W + B2));
                b2 = W - b0;
            }
            int u0 = abs(ulpd(b0, REFS[i].b0)), u1i = abs(ulpd(b1, REFS[i].b1)), u2i = abs(ulpd(b2, REFS[i].b2));
            if (u0 > max_u) max_u = u0; if (u1i > max_u) max_u = u1i; if (u2i > max_u) max_u = u2i;
            tot_u += u0 + u1i + u2i;
        }
        printf("  m=%d: max_ulp=%3d tot_ulp=%4d\n", m, max_u, tot_u);
    }
    return 0;
}
