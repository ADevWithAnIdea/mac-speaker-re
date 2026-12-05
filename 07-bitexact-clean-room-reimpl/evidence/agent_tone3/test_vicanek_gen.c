#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulp_diff(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

typedef struct { float f0, Q, g, b0, b1, b2, a1, a2; } Ref;
static const Ref REFS[] = {
    { 20.0f, 5.0f, 1.5f, 1.000180364f, -1.999512911f, 0.999339342f, -1.999513030f, 0.999519825f },
    { 20.0f, 5.0f, 2.0f, 1.000132561f, -1.999526620f, 0.999400914f, -1.999526620f, 0.999533474f },
    { 20.0f, 5.0f, 2.5f, 1.000135064f, -1.999539852f, 0.999411643f, -1.999539852f, 0.999546707f },
    { 20.0f, 5.0f, 3.0f, 1.000000119f, -1.999552965f, 0.999559641f, -1.999552727f, 0.999559522f },
    { 20.0f, 5.0f, 3.5f, 0.999863923f, -1.999565601f, 0.999708474f, -1.999565244f, 0.999572039f },
    { 20.0f, 5.0f, 4.0f, 1.000000000f, -1.999577522f, 0.999584436f, -1.999577284f, 0.999584198f },
    { 20.0f, 5.0f, 5.0f, 1.000000000f, -1.999600887f, 0.999607623f, -1.999600649f, 0.999607444f },
    { 20.0f, 5.0f, 6.0f, 1.000152111f, -1.999622822f, 0.999477565f, -1.999622583f, 0.999629378f },
    { 100.0f, 5.0f, 0.1f, 0.999999940f, -1.997229338f, 0.997400463f, -1.997229338f, 0.997400403f },
    { 100.0f, 5.0f, 0.5f, 1.000061035f, -1.997288585f, 0.997398794f, -1.997288346f, 0.997459531f },
    { 100.0f, 5.0f, 6.0f, 1.000949144f, -1.997978449f, 0.997200429f, -1.997977138f, 0.998148322f },
};

int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    // Test:
    // 1. General phi0/phi1/phi2 with sinf(w/2)^2 AND cosf(w/2)^2
    // 2. Fixed cosf/sinf complex eval (c2 = cos(2w))
    // 3. Direct 3x3 linear solve for (B0, B1, B2) or (r0, r1, r2) or (c0^2, X, c2^2)
    float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
    for (int pm = 0; pm < 5; pm++) {
        // phi1, phi0, phi2 at w1 and w2
        float p1, q1, r1, p2, q2, r2;
        if (pm == 0) {
            p1 = sinf(w1/2); p1 *= p1; q1 = 1 - p1; r1 = 4*p1*q1;
            p2 = sinf(w2/2); p2 *= p2; q2 = 1 - p2; r2 = 4*p2*q2;
        } else if (pm == 1) {
            p1 = sinf(w1/2); p1 *= p1; q1 = cosf(w1/2); q1 *= q1; r1 = 4*p1*q1;
            p2 = sinf(w2/2); p2 *= p2; q2 = cosf(w2/2); q2 *= q2; r2 = 4*p2*q2;
        } else if (pm == 2) {
            p1 = 0.5f*(1 - cosf(w1)); q1 = 1 - p1; r1 = 4*p1*q1;
            p2 = 0.5f*(1 - cosf(w2)); q2 = 1 - p2; r2 = 4*p2*q2;
        } else if (pm == 3) {
            p1 = 0.25f; q1 = 0.75f; r1 = 0.75f;
            p2 = 0.75f; q2 = 0.25f; r2 = 0.75f;
        } else {
            // Fixed complex cosf/sinf
            p1 = sinf(w1/2); p1 *= p1; q1 = 1 - p1; r1 = sinf(w1); r1 *= r1;
            p2 = sinf(w2/2); p2 *= p2; q2 = 1 - p2; r2 = sinf(w2); r2 *= r2;
        }
        float det = p1*r2 - p2*r1;
        for (int hm = 0; hm < 2; hm++) {
            for (int sm = 0; sm < 4; sm++) {
                int ex_b0=0, ex_b1=0, sum_b1=0, max_b0=0;
                int d0[11], d1[11];
                for (int i = 0; i < 11; i++) {
                    float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
                    float a1 = REFS[i].a1, a2 = REFS[i].a2;
                    float G = powf(10.0f, g/20.0f);
                    float s0 = 1.0f + a1 + a2;
                    float A0 = s0 * s0;
                    float s1 = 1.0f - a1 + a2;
                    float A1 = s1 * s1;
                    float A2 = -4.0f * a2;
                    float Aw1 = A0*q1 + A1*p1 + A2*r1;
                    float Aw2 = A0*q2 + A1*p2 + A2*r2;
                    float w0 = 2.0f*PIf*(f0/fs);
                    float H1, H2;
                    if (hm == 0) { float x1=w0*w0-w1*w1,x2=w0*w0-w2*w2,y1=w0*w1/Q,y2=w0*w2/Q; H1=(x1*x1+G*y1*y1)/(x1*x1+y1*y1/G); H2=(x2*x2+G*y2*y2)/(x2*x2+y2*y2/G); }
                    else { float u1=(fs/6.0f)/f0,u2=(fs/3.0f)/f0,x1=1-u1*u1,x2=1-u2*u2,y1=u1/Q,y2=u2/Q; H1=(x1*x1+G*y1*y1)/(x1*x1+y1*y1/G); H2=(x2*x2+G*y2*y2)/(x2*x2+y2*y2/G); }
                    float M0 = A0, M1 = Aw1 * H1, M2 = Aw2 * H2;
                    float B1, B2;
                    if (sm == 0) {
                        // General 2x2 solve: p1*B1 + r1*B2 = M1 - q1*M0; p2*B1 + r2*B2 = M2 - q2*M0
                        float rhs1 = M1 - q1*M0, rhs2 = M2 - q2*M0;
                        B1 = (rhs1*r2 - rhs2*r1) / det;
                        B2 = (p1*rhs2 - p2*rhs1) / det;
                    } else if (sm == 1) {
                        B1 = M0 - 2.0f*M1 + 2.0f*M2;
                        B2 = (M1 - q1*M0 - p1*B1) / r1;
                    } else if (sm == 2) {
                        B1 = M0 - 2.0f*M1 + 2.0f*M2;
                        B2 = (M2 - q2*M0 - p2*B1) / r2;
                    } else {
                        // Solve for B1, then c1^2 = B1 + B0 + 2*sqrt(B0*B1) + 4*B2 ... wait:
                        // (b0 - b2)^2 = W^2 + B2 = (0.5*(s0+sB1))^2 + B2
                        // Wait: c1 = 2*(b0-b2), c1^2 = 4*(W^2+B2) = (s0+sB1)^2 + 4*B2 = B0 + B1 + 2*s0*sB1 + 4*B2
                        float rhs1 = M1 - q1*M0, rhs2 = M2 - q2*M0;
                        B1 = (rhs1*r2 - rhs2*r1) / det;
                        B2 = (p1*rhs2 - p2*rhs1) / det;
                    }
                    float sB1 = sqrtf(B1);
                    float W = 0.5f*(s0 + sB1);
                    float b1 = 0.5f*(s0 - sB1);
                    float b0;
                    if (sm == 3) {
                        float c1_sq = (M0 + B1 + 4.0f*B2) + 2.0f*s0*sB1;
                        float c1 = (c1_sq > 0) ? sqrtf(c1_sq) : 0.0f;
                        b0 = 0.25f*(s0 + c1 + sB1);
                    } else {
                        float disc = W*W + B2;
                        b0 = (disc > 0) ? 0.5f*(W + sqrtf(disc)) : 0.5f*W;
                    }
                    int u0 = ulp_diff(b0, REFS[i].b0);
                    int u1 = ulp_diff(b1, REFS[i].b1);
                    d0[i] = u0; d1[i] = u1;
                    if (u0 == 0) ex_b0++;
                    if (u1 == 0) ex_b1++;
                    sum_b1 += abs(u1);
                    if (abs(u0) > max_b0) max_b0 = abs(u0);
                }
                if (sum_b1 <= 12 || ex_b0 >= 3) {
                    printf("pm=%d hm=%d sm=%d: ex_b1=%2d/11 sum_b1=%2d ex_b0=%2d/11 max_b0=%5d | b1:", pm, hm, sm, ex_b1, sum_b1, ex_b0, max_b0);
                    for (int i = 0; i < 11; i++) printf(" %+3d", d1[i]);
                    printf(" | b0:");
                    for (int i = 0; i < 11; i++) printf(" %+5d", d0[i]);
                    printf("\n");
                }
            }
        }
    }
    return 0;
}
