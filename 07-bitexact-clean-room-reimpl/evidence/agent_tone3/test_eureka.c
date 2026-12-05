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
    for (int am = 0; am < 6; am++) {
        for (int hm = 0; hm < 3; hm++) {
            int max_b0 = 0, exact_b0 = 0, total = 11;
            int diffs[11];
            for (int i = 0; i < total; i++) {
                float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
                float a1 = REFS[i].a1, a2 = REFS[i].a2;
                float G = powf(10.0f, g/20.0f);
                float s0 = 1.0f + a1 + a2;
                float M0 = s0 * s0;
                float A_1, A_2;
                if (am == 0) {
                    A_1 = 1.0f + a1*a1 + a2*a2 + a1 - a2 + a1*a2;
                    A_2 = 1.0f + a1*a1 + a2*a2 - a1 - a2 - a1*a2;
                } else if (am == 1) {
                    float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = 0.86602540378f*(a1+a2);
                    float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = 0.86602540378f*(a1-a2);
                    A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                } else if (am == 2) {
                    float c1 = cosf(PIf/3), s1 = sinf(PIf/3), c2 = cosf(2*PIf/3), s2 = sinf(2*PIf/3);
                    float r1 = 1 + a1*c1 + a2*c2, i1 = -a1*s1 - a2*s2;
                    float r2 = 1 + a1*c2 + a2*c1, i2 = -a1*s2 + a2*s1;
                    A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                } else if (am == 3) {
                    float s1 = 1.0f - a1 + a2;
                    float A1 = s1 * s1, A2 = -4.0f * a2;
                    A_1 = 0.75f*M0 + 0.25f*A1 + 0.75f*A2;
                    A_2 = 0.25f*M0 + 0.75f*A1 + 0.75f*A2;
                } else if (am == 4) {
                    float c1 = cosf(PIf/3), c2 = cosf(2*PIf/3);
                    float base = 1.0f + a1*a1 + a2*a2;
                    A_1 = base + 2*a1*(1+a2)*c1 + 2*a2*c2;
                    A_2 = base + 2*a1*(1+a2)*c2 + 2*a2*c1;
                } else {
                    // exact f64 A_1, A_2 rounded to f32
                    double a1d=a1, a2d=a2;
                    A_1 = (float)(1 + a1d*a1d + a2d*a2d + a1d - a2d + a1d*a2d);
                    A_2 = (float)(1 + a1d*a1d + a2d*a2d - a1d - a2d - a1d*a2d);
                }
                float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                float H1, H2;
                if (hm == 0) {
                    float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                    float q1 = w0*w1/Q, q2 = w0*w2/Q;
                    H1 = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
                    H2 = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);
                } else if (hm == 1) {
                    float u1 = (fs/6.0f)/f0, u2 = (fs/3.0f)/f0;
                    float d1 = 1.0f - u1*u1, d2 = 1.0f - u2*u2;
                    float q1 = u1/Q, q2 = u2/Q;
                    H1 = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
                    H2 = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);
                } else {
                    float u1 = w1/w0, u2 = w2/w0;
                    float d1 = 1.0f - u1*u1, d2 = 1.0f - u2*u2;
                    float q1 = u1/Q, q2 = u2/Q;
                    H1 = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
                    H2 = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);
                }
                float M1f = A_1 * H1;
                float M2f = A_2 * H2;
                // Now solve in double from float32 (M0, M1f, M2f)
                double M0d = M0, M1d = M1f, M2d = M2f;
                double B1d = M0d - 2.0*M1d + 2.0*M2d;
                double B2d = 2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
                double s0d = sqrt(M0d), sB1d = sqrt(B1d);
                double Wd = 0.5*(s0d + sB1d);
                double disc = Wd*Wd + B2d;
                float b0 = (disc >= 0) ? (float)(0.5*(Wd + sqrt(disc))) : 1.0f;
                int du = ulp_diff(b0, REFS[i].b0);
                diffs[i] = du;
                if (du == 0) exact_b0++;
                if (abs(du) > max_b0) max_b0 = abs(du);
            }
            printf("HypA am=%d hm=%d: exact=%2d/11 max=%6d |", am, hm, exact_b0, max_b0);
            for (int i = 0; i < total; i++) printf(" %+5d", diffs[i]);
            printf("\n");
        }
    }
    return 0;
}
