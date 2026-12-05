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
    // First check ONLY b1 = 0.5*(c0 - sqrt(c2_sq)) across all am/hm!
    for (int am = 0; am < 10; am++) {
        for (int hm = 0; hm < 3; hm++) {
            int ex_b1 = 0, sum_b1 = 0, d_b1[11];
            for (int i = 0; i < 11; i++) {
                float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
                float a1 = REFS[i].a1, a2 = REFS[i].a2;
                float G = powf(10.0f, g/20.0f);
                float c0 = 1.0f + a1 + a2;
                float M0 = c0 * c0;
                float A_1, A_2;
                if (am == 0) { A_1 = 1+a1*a1+a2*a2+a1-a2+a1*a2; A_2 = 1+a1*a1+a2*a2-a1-a2-a1*a2; }
                else if (am == 1) { float r1=1+0.5f*a1-0.5f*a2,i1=0.86602540378f*(a1+a2),r2=1-0.5f*a1-0.5f*a2,i2=0.86602540378f*(a1-a2); A_1=r1*r1+i1*i1; A_2=r2*r2+i2*i2; }
                else if (am == 2) { float c1_=cosf(PIf/3),s1_=sinf(PIf/3),c2_=cosf(2*PIf/3),s2_=sinf(2*PIf/3); float r1=1+a1*c1_+a2*c2_,i1=-a1*s1_-a2*s2_,r2=1+a1*c2_+a2*c1_,i2=-a1*s2_+a2*s1_; A_1=r1*r1+i1*i1; A_2=r2*r2+i2*i2; }
                else if (am == 3) { float s1=1-a1+a2, A1=s1*s1, A2=-4*a2; A_1=0.75f*M0+0.25f*A1+0.75f*A2; A_2=0.25f*M0+0.75f*A1+0.75f*A2; }
                else if (am == 4) { float s1=1-a1+a2, A1=s1*s1, A2=-4*a2; A_1=0.75f*(M0+A2)+0.25f*A1; A_2=0.25f*M0+0.75f*(A1+A2); }
                else if (am == 5) { float c1_=cosf(PIf/3),c2_=cosf(2*PIf/3); float base=1+a1*a1+a2*a2; A_1=base+2*a1*(1+a2)*c1_+2*a2*c2_; A_2=base+2*a1*(1+a2)*c2_+2*a2*c1_; }
                else if (am == 6) { float t = 1+a2; A_1 = a1*a1 + t*t - 3*a2 + a1*t; A_2 = a1*a1 + t*t - 3*a2 - a1*t; }
                else if (am == 7) {
                    // Using cos(w/2)^2, sin(w/2)^2 from sinf(w/2)
                    float p1 = sinf(PIf/6); p1 *= p1; float q1 = 1 - p1;
                    float p2 = sinf(PIf/3); p2 *= p2; float q2 = 1 - p2;
                    float s1 = 1 - a1 + a2; float A1 = s1*s1, A2 = -4*a2;
                    A_1 = M0*q1 + A1*p1 + 4*p1*q1*A2;
                    A_2 = M0*q2 + A1*p2 + 4*p2*q2*A2;
                } else if (am == 8) {
                    // cos(w) = 0.5, -0.5 with exact 0.5f:
                    // |1 + a1*z^-1 + a2*z^-2|^2 = (1-a2)^2 + a1^2 + 4*a2*cos^2(w) + 2*a1*(1+a2)*cos(w)
                    // At cos(w) = 0.5: (1-a2)^2 + a1^2 + a2 + a1*(1+a2)
                    float d = 1 - a2, s = 1 + a2;
                    A_1 = d*d + a1*a1 + a2 + a1*s;
                    A_2 = d*d + a1*a1 + a2 - a1*s;
                } else {
                    // Use complex exp(-j*w) with double cos/sin cast to float
                    float c1_ = 0.5f, s1_ = 0.8660254037844386f;
                    float r1 = 1.0f + a1*c1_ - a2*c1_, i1 = -a1*s1_ - a2*s1_;
                    float r2 = 1.0f - a1*c1_ - a2*c1_, i2 = -a1*s1_ + a2*s1_;
                    A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                }
                float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                float H1, H2;
                if (hm == 0) { float d1=w0*w0-w1*w1,d2=w0*w0-w2*w2,q1=w0*w1/Q,q2=w0*w2/Q; H1=(d1*d1+G*q1*q1)/(d1*d1+q1*q1/G); H2=(d2*d2+G*q2*q2)/(d2*d2+q2*q2/G); }
                else if (hm == 1) { float u1=(fs/6.0f)/f0,u2=(fs/3.0f)/f0,d1=1-u1*u1,d2=1-u2*u2,q1=u1/Q,q2=u2/Q; H1=(d1*d1+G*q1*q1)/(d1*d1+q1*q1/G); H2=(d2*d2+G*q2*q2)/(d2*d2+q2*q2/G); }
                else { float u1=w1/w0,u2=w2/w0,d1=1-u1*u1,d2=1-u2*u2,q1=u1/Q,q2=u2/Q; H1=(d1*d1+G*q1*q1)/(d1*d1+q1*q1/G); H2=(d2*d2+G*q2*q2)/(d2*d2+q2*q2/G); }
                float M1 = A_1 * H1, M2 = A_2 * H2;
                float c2_sq = M0 - 2.0f*M1 + 2.0f*M2;
                float c2 = sqrtf(c2_sq);
                float b1 = 0.5f * (c0 - c2);
                int u1 = ulp_diff(b1, REFS[i].b1);
                d_b1[i] = u1;
                if (u1 == 0) ex_b1++;
                sum_b1 += abs(u1);
            }
            if (hm == 0 || sum_b1 < 10) {
                printf("b1 am=%d hm=%d: ex=%2d/11 sum=%3d |", am, hm, ex_b1, sum_b1);
                for (int i = 0; i < 11; i++) printf(" %+3d", d_b1[i]);
                printf("\n");
            }
        }
    }
    return 0;
}
