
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

// Also test solving b0,b1,b2 from B0,B1,B2 via DIFFERENT algebra in f32!
// Wait: what if Tone3 computes b0, b1, b2 via Vicanek's alternative formula OR roots of quadratic in z?!
// Let's test BOTH:
//   (A) How M0, M1, M2 are computed (in f32)
//   (B) How b0, b1, b2 are extracted from M0, M1, M2 (in f32 vs f64)
static void solve_B(float M0, float M1, float M2, int solver, float *b0, float *b1, float *b2) {
    if (solver == 0) {
        // f32 B0,B1,B2
        float B0 = M0;
        float B1 = B0 + 2.0f * (M2 - M1);
        float B2 = (6.0f * M1 - 4.0f * B0 - 2.0f * M2) / 3.0f;
        float s0 = sqrtf(B0), s1 = sqrtf(B1);
        float W = 0.5f * (s0 + s1);
        *b1 = 0.5f * (s0 - s1);
        *b0 = 0.5f * (W + sqrtf(W*W + B2));
        *b2 = W - *b0;
    } else if (solver == 1) {
        // f64 solve from f32 M0, M1, M2!
        double B0 = M0;
        double B1 = B0 + 2.0 * ((double)M2 - (double)M1);
        double B2 = (6.0 * (double)M1 - 4.0 * B0 - 2.0 * (double)M2) / 3.0;
        double s0 = sqrt(B0), s1 = sqrt(B1);
        double W = 0.5 * (s0 + s1);
        *b1 = (float)(0.5 * (s0 - s1));
        double b0d = 0.5 * (W + sqrt(W*W + B2));
        *b0 = (float)b0d;
        *b2 = (float)(W - b0d);
    } else if (solver == 2) {
        // f32 via Vicanek's A=sqrt(B0), B=sqrt(B1), W=0.5*(A+B), b0 = 0.5*(W + sqrt(W^2 + B2)), b2 = -B2/(4*b0)!
        float B0 = M0;
        float B1 = B0 + 2.0f * (M2 - M1);
        float B2 = (2.0f * M1 - (4.0f/3.0f) * B0 - (2.0f/3.0f) * M2);
        float s0 = sqrtf(B0), s1 = sqrtf(B1);
        float W = 0.5f * (s0 + s1);
        *b1 = 0.5f * (s0 - s1);
        *b0 = 0.5f * (W + sqrtf(W*W + B2));
        *b2 = W - *b0;
    } else if (solver == 3) {
        // f32 using s0 = 1+a1+a2 directly (passed in M0 as s0!) -> wait handled below
        float B0 = M0 * M0;
        float B1 = B0 + 2.0f * (M2 - M1);
        float B2 = (6.0f * M1 - 4.0f * B0 - 2.0f * M2) / 3.0f;
        float s0 = M0, s1 = sqrtf(B1);
        float W = 0.5f * (s0 + s1);
        *b1 = 0.5f * (s0 - s1);
        *b0 = 0.5f * (W + sqrtf(W*W + B2));
        *b2 = W - *b0;
    } else if (solver == 4) {
        // Wait: 3-point DFT / autocorrelation c0, c1, c2 -> quadratic roots!
        // M(w) = c0 + 2*c1*cos(w) + 2*c2*cos(2w)
        // Solve in f64 from f32 M0,M1,M2? No, same as solver 1 in f64!
        // In f32: B0 = M0, B1 = M0 + 2*M2 - 2*M1, B2 = 2*M1 - 4/3*M0 - 2/3*M2
        // What about: b0 + b2 = 0.5*(s0 + s1), b0 - b2 = sqrt((s0+s1)^2/4 + B2)
        // Notice: (s0+s1)^2/4 + B2 = (B0 + B1 + 2*s0*s1)/4 + B2
        //   = (2*M0 + 2*M2 - 2*M1 + 2*s0*s1)/4 + (6*M1 - 4*M0 - 2*M2)/3
        //   = (6*M0 + 6*M2 - 6*M1 + 6*s0*s1 + 24*M1 - 16*M0 - 8*M2)/12
        //   = (-10*M0 + 18*M1 - 2*M2 + 6*s0*s1)/12!
        float s0 = sqrtf(M0);
        float B1 = M0 + 2.0f * (M2 - M1);
        float s1 = sqrtf(B1);
        float disc = (-10.0f*M0 + 18.0f*M1 - 2.0f*M2 + 6.0f*s0*s1) / 12.0f;
        float W = 0.5f * (s0 + s1);
        *b1 = 0.5f * (s0 - s1);
        *b0 = 0.5f * (W + sqrtf(disc));
        *b2 = W - *b0;
    } else if (solver == 5) {
        // WAIT A SECOND! What about Apple's EXACT 3-point cosine formula using R = [M0, M1, M2] and b0+b2, b0-b2:
        // Or what if B2 = (4*M1 - 3*B0 - B1)/3.0f!! (Using B1 already computed!)
        float B0 = M0;
        float B1 = B0 + 2.0f * (M2 - M1);
        float B2 = (4.0f * M1 - 3.0f * B0 - B1) / 3.0f;
        float s0 = sqrtf(B0), s1 = sqrtf(B1);
        float W = 0.5f * (s0 + s1);
        *b1 = 0.5f * (s0 - s1);
        *b0 = 0.5f * (W + sqrtf(W*W + B2));
        *b2 = W - *b0;
    } else {
        // solver 6: c0,c1,c2 -> b0,b1,b2 via:
        // c0 = (M0 + 2*M2)/3, c1 = (M1 - M2)/2, c2 = (2*M0 - 3*M1 + M2)/6
        // Wait: b1^2 + (b0+b2)^2 = c0 + 2*c2, b1*(b0+b2) = c1!
        // Let x = b0+b2, y = b1: (x+y)^2 = c0+2*c2+2*c1 (= M0), (x-y)^2 = c0+2*c2-2*c1!
        // Use M0 directly for (x+y), and c0+2*c2-2*c1 for (x-y)^2!
        float c0 = (M0 + 2.0f * M2) / 3.0f;
        float c1 = 0.5f * (M1 - M2);
        float c2 = (2.0f * M0 - 3.0f * M1 + M2) / 6.0f;
        float s0 = sqrtf(M0);
        float s1 = sqrtf(c0 + 2.0f * c2 - 2.0f * c1);
        float W = 0.5f * (s0 + s1);
        *b1 = 0.5f * (s0 - s1);
        *b0 = 0.5f * (W + sqrtf(W*W - 4.0f * c2));
        *b2 = W - *b0;
    }
}

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const float fs = 48000.0f;

    // Test combinations of M_mode (0..7) and solver (0..6)!
    for (int mm = 0; mm < 8; mm++) {
        for (int sv = 0; sv < 7; sv++) {
            int max_u = 0, tot_u = 0;
            for (int i = 0; i < 6; i++) {
                float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
                float a1 = REFS[i].a1, a2 = REFS[i].a2;
                float G = powf(10.0f, g / 20.0f);
                float A = sqrtf(G);
                float M0, M1, M2;
                float H1, H2;
                if (mm < 4) {
                    // H_ana via u = f/f0, G = 10^(g/20)
                    float u1 = (fs/6.0f)/f0, t1 = 1.0f - u1*u1, q1 = (u1/Q)*(u1/Q);
                    float u2 = (fs/3.0f)/f0, t2 = 1.0f - u2*u2, q2 = (u2/Q)*(u2/Q);
                    if (mm == 0 || mm == 2) {
                        H1 = (t1*t1 + G*q1) / (t1*t1 + q1/G);
                        H2 = (t2*t2 + G*q2) / (t2*t2 + q2/G);
                    } else {
                        float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                        float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                        float s1 = w0*w1/Q, s2 = w0*w2/Q;
                        H1 = (d1*d1 + G*s1*s1) / (d1*d1 + s1*s1/G);
                        H2 = (d2*d2 + G*s2*s2) / (d2*d2 + s2*s2/G);
                    }
                } else {
                    // H_ana via f0^2 - f^2!
                    float f1 = fs/6.0f, f2 = fs/3.0f;
                    float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                    float s1 = f0*f1/Q, s2 = f0*f2/Q;
                    H1 = (d1*d1 + G*s1*s1) / (d1*d1 + s1*s1/G);
                    H2 = (d2*d2 + G*s2*s2) / (d2*d2 + s2*s2/G);
                }
                float s0_lin = 1.0f + a1 + a2;
                M0 = s0_lin * s0_lin;
                if (mm % 2 == 0) {
                    // Direct polynomial |A(e^jw)|^2 at pi/3 and 2pi/3
                    M1 = (1.0f + a1*a1 + a2*a2 + a1 - a2 + a1*a2) * H1;
                    M2 = (1.0f + a1*a1 + a2*a2 - a1 - a2 - a1*a2) * H2;
                } else {
                    // Complex re/im |1 + a1*z + a2*z^2|^2
                    float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = -0.8660254037844386f*(a1 + a2);
                    float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = -0.8660254037844386f*(a1 - a2);
                    M1 = (r1*r1 + i1*i1) * H1;
                    M2 = (r2*r2 + i2*i2) * H2;
                }
                if (mm >= 6) {
                    // Wait: what if M1, M2 use f32 sqrt(|A|^2 * H) then squared, OR A0,A1,A2?
                    float A0 = s0_lin*s0_lin, A1 = (1.0f-a1+a2)*(1.0f-a1+a2), A2 = -4.0f*a2;
                    M1 = (0.75f*A0 + 0.25f*A1 + 0.75f*A2) * H1;
                    M2 = (0.25f*A0 + 0.75f*A1 + 0.75f*A2) * H2;
                }
                float b0, b1, b2;
                solve_B((sv == 3) ? s0_lin : M0, M1, M2, sv, &b0, &b1, &b2);
                int u0 = abs(ulpd(b0, REFS[i].b0)), u1 = abs(ulpd(b1, REFS[i].b1)), u2 = abs(ulpd(b2, REFS[i].b2));
                if (u0 > max_u) max_u = u0; if (u1 > max_u) max_u = u1; if (u2 > max_u) max_u = u2;
                tot_u += u0 + u1 + u2;
            }
            if (tot_u < 120) {
                printf("  mm=%d sv=%d: max_ulp=%2d tot_ulp=%3d\n", mm, sv, max_u, tot_u);
            }
        }
    }
    return 0;
}
