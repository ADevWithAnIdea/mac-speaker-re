#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

typedef struct { int slot; float f0, Q, g; float b0, b1, b2, a1, a2; } S;
static const S SLOTS[20] = {
    {  0,   278.9331970214844f,  2.200000047683716f,  1.899999976158142f, 1.001853704f, -1.983927011f, 0.983396590f, -1.983909845f, 0.985233068f },
    {  1,  1124.0723876953125f,  1.9751181602478027f, 4.457756042480469f, 1.019571066f, -1.923816442f, 0.925245583f, -1.922992945f, 0.943993211f },
    {  3,  1788.0f,              2.0f,                5.0f,               1.034450054f, -1.866050005f, 0.883805037f, -1.863779426f, 0.915984452f },
    {  4,   991.2008056640625f,  3.0f,                3.2192158699035645f,1.008186460f, -1.948390484f, 0.956716537f, -1.948192000f, 0.964704514f },
    {  9,  6000.00390625f,       3.0f,                3.0f,               1.044233084f, -1.282720208f, 0.764266431f, -1.276517391f, 0.802296638f },
    { 11, 12368.2119140625f,     3.0f,                4.190000057220459f, 1.121900320f,  0.020396888f, 0.567537487f,  0.055416234f, 0.654418468f },
    { 13,  2307.24560546875f,    3.0f,                1.7200000286102295f,1.010021210f, -1.826882601f, 0.903380454f, -1.826332092f, 0.912851155f },
    { 14,  3000.0f,              2.4561920166015625f, 2.0f,               1.018317699f, -1.726878405f, 0.850452840f, -1.725300312f, 0.867192507f },
    { 15,  3978.03466796875f,    3.0f,                3.769963026046753f, 1.037775517f, -1.625802755f, 0.835425615f, -1.622209311f, 0.869607747f },
    { 17,   918.4442138671875f,  2.0f,                4.565900802612305f, 1.016210318f, -1.941279292f, 0.939176857f, -1.940725565f, 0.954833508f },
    { 18,  7698.33984375f,       1.399999976158142f,  4.31573486328125f,  1.166398764f, -0.913627505f, 0.461024165f, -0.856583536f, 0.570379019f },
    { 19,   202.0f,              1.2000000476837158f, 3.0999999046325684f,1.004026175f, -1.981092691f, 0.977759182f, -1.981042624f, 0.981735349f },
    { 20,   555.0f,              2.5f,                6.0f,               1.010418892f, -1.974593639f, 0.969396353f, -1.974415779f, 0.979637444f },
    { 21,   874.596923828125f,   2.0f,                0.9018499851226807f,1.003011346f, -1.934455514f, 0.944187224f, -1.934360981f, 0.947104037f },
    { 22,  2306.484130859375f,   7.880000114440918f,  4.874906063079834f, 1.011055946f, -1.882551670f, 0.960663497f, -1.882307529f, 0.971475303f },
    { 25,  1167.4461669921875f,  4.0f,                2.0f,               1.004479766f, -1.943702459f, 0.962138414f, -1.943607569f, 0.966523290f },
    { 26,  8945.30859375f,       5.078359127044678f,  1.392557978630066f, 1.017699718f, -0.710247159f, 0.792853892f, -0.708001494f, 0.808308005f },
    { 27,  5500.0f,              4.0f,                2.5f,               1.025587320f, -1.398601413f, 0.832597315f, -1.396093726f, 0.855676949f },
    { 28,   950.0f,              3.0f,                3.5f,               1.008543849f, -1.951693773f, 0.958335400f, -1.951494694f, 0.966680169f },
    { 29,   360.0f,              1.0f,                2.0f,               1.005518198f, -1.956840277f, 0.953496277f, -1.956696272f, 0.958870530f },
};

int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    // 1. Test a1, a2 variants across all 20 slots!
    printf("=== A1, A2 ACROSS ALL 20 SLOTS ===\n");
    for (int m = 0; m < 8; m++) {
        int ex1 = 0, ex2 = 0, max1 = 0, max2 = 0;
        for (int i = 0; i < 20; i++) {
            float f0 = SLOTS[i].f0, Q = SLOTS[i].Q, g = SLOTS[i].g;
            float a1, a2;
            float G = powf(10.0f, g/20.0f);
            float A = (m == 1) ? powf(10.0f, g/40.0f) : sqrtf(G);
            float w0 = (m == 2) ? (2.0f*PIf*f0/fs) : (m == 3) ? (f0 * (2.0f*PIf/fs)) : (2.0f*PIf*(f0/fs));
            float sig = (m == 4) ? (w0 / (2.0f*Q) / A) : (m == 5) ? (0.5f*w0/(Q*A)) : (w0 / (2.0f*Q*A));
            if (m == 6) {
                // Q_p = Q * A, wd = w0 * sqrtf(1 - 1/(4*Qp*Qp))
                float Qp = Q * A;
                sig = w0 / (2.0f * Qp);
                float wd = w0 * sqrtf(1.0f - 1.0f/(4.0f*Qp*Qp));
                a1 = -2.0f * expf(-sig) * cosf(wd);
                a2 = expf(-2.0f * sig);
            } else if (m == 7) {
                // r = expf(-sig), a2 = r*r!
                float r = expf(-sig);
                float wd = sqrtf(w0*w0 - sig*sig);
                a1 = -2.0f * r * cosf(wd);
                a2 = r * r;
            } else {
                float wd = sqrtf(w0*w0 - sig*sig);
                a1 = -2.0f * expf(-sig) * cosf(wd);
                a2 = expf(-2.0f * sig);
            }
            int d1 = abs(ulpd(a1, SLOTS[i].a1)), d2 = abs(ulpd(a2, SLOTS[i].a2));
            if (d1 == 0) ex1++; if (d2 == 0) ex2++;
            if (d1 > max1) max1 = d1; if (d2 > max2) max2 = d2;
        }
        printf("a_mode=%d: ex_a1=%2d/20 (max=%2d), ex_a2=%2d/20 (max=%2d)\n", m, ex1, max1, ex2, max2);
    }

    // 2. Test hybrid float32 -> double b0, b1, b2 solver!
    // What if a1,a2 are float32, M0,M1,M2 are float32, and B1,B2,W,b0,b1,b2 are double?
    // OR M0,M1,M2,B1,B2 are float32, and W,b0,b1,b2 are double?
    // OR A_1,A_2,H1,H2 are float32, and M1,M2,B1,B2,W,b0,b1,b2 are double?
    printf("\n=== HYBRID F32->F64 B0,B1,B2 ACROSS ALL 20 SLOTS ===\n");
    for (int stage = 0; stage < 4; stage++) {
        // stage 0: all f32 up to M1, M2, then double
        // stage 1: all f32 up to B1, B2, then double
        // stage 2: all f32 up to H1, H2 (A_1,A_2 double), then double
        // stage 3: all f32 up to b0, b1, b2
        for (int am = 0; am < 4; am++) {
            int ex0=0, ex1=0, ex2=0, tot=0, maxu=0;
            for (int i = 0; i < 20; i++) {
                float f0 = SLOTS[i].f0, Q = SLOTS[i].Q, g = SLOTS[i].g;
                float a1 = SLOTS[i].a1, a2 = SLOTS[i].a2;
                float G = powf(10.0f, g/20.0f);
                float s0 = 1.0f + a1 + a2;
                float M0f = s0 * s0;
                float A1f, A2f;
                if (am == 0) {
                    float r1=1+0.5f*a1-0.5f*a2, i1=0.8660254037844386f*(a1+a2);
                    float r2=1-0.5f*a1-0.5f*a2, i2=0.8660254037844386f*(a1-a2);
                    A1f = r1*r1+i1*i1; A2f = r2*r2+i2*i2;
                } else if (am == 1) {
                    A1f = 1+a1*a1+a2*a2+a1-a2+a1*a2;
                    A2f = 1+a1*a1+a2*a2-a1-a2-a1*a2;
                } else if (am == 2) {
                    float A1=(1-a1+a2)*(1-a1+a2), A2=-4*a2;
                    A1f = 0.75f*M0f + 0.25f*A1 + 0.75f*A2;
                    A2f = 0.25f*M0f + 0.75f*A1 + 0.75f*A2;
                } else {
                    float p1 = sinf(PIf/6); p1 *= p1; float q1 = 1-p1;
                    float p2 = sinf(PIf/3); p2 *= p2; float q2 = 1-p2;
                    float A1=(1-a1+a2)*(1-a1+a2), A2=-4*a2;
                    A1f = M0f*q1 + A1*p1 + 4*p1*q1*A2;
                    A2f = M0f*q2 + A1*p2 + 4*p2*q2*A2;
                }
                float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                float q1 = w0*w1/Q, q2 = w0*w2/Q;
                float H1f = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
                float H2f = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);
                float b0, b1, b2;
                if (stage == 0) {
                    double M0d = M0f, M1d = (float)(A1f*H1f), M2d = (float)(A2f*H2f);
                    double B1d = M0d - 2*M1d + 2*M2d;
                    double B2d = 2*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
                    double s0d = sqrt(M0d), sB1d = sqrt(B1d);
                    double Wd = 0.5*(s0d + sB1d);
                    b1 = (float)(0.5*(s0d - sB1d));
                    b0 = (float)(0.5*(Wd + sqrt(Wd*Wd + B2d)));
                    b2 = (float)(Wd - 0.5*(Wd + sqrt(Wd*Wd + B2d)));
                } else if (stage == 1) {
                    float M1f = A1f*H1f, M2f = A2f*H2f;
                    double B1d = (float)(M0f - 2*M1f + 2*M2f);
                    double B2d = (float)(2*M1f - (4.0f/3.0f)*M0f - (2.0f/3.0f)*M2f);
                    double s0d = s0, sB1d = sqrt(B1d);
                    double Wd = 0.5*(s0d + sB1d);
                    b1 = (float)(0.5*(s0d - sB1d));
                    b0 = (float)(0.5*(Wd + sqrt(Wd*Wd + B2d)));
                    b2 = (float)(Wd - 0.5*(Wd + sqrt(Wd*Wd + B2d)));
                } else if (stage == 2) {
                    double a1d=a1, a2d=a2;
                    double s0d = 1+a1d+a2d, M0d = s0d*s0d;
                    double A1d = 1+a1d*a1d+a2d*a2d+a1d-a2d+a1d*a2d;
                    double A2d = 1+a1d*a1d+a2d*a2d-a1d-a2d-a1d*a2d;
                    double M1d = A1d*H1f, M2d = A2d*H2f;
                    double B1d = M0d - 2*M1d + 2*M2d;
                    double B2d = 2*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
                    double sB1d = sqrt(B1d), Wd = 0.5*(s0d + sB1d);
                    b1 = (float)(0.5*(s0d - sB1d));
                    b0 = (float)(0.5*(Wd + sqrt(Wd*Wd + B2d)));
                    b2 = (float)(Wd - 0.5*(Wd + sqrt(Wd*Wd + B2d)));
                } else {
                    float M1f = A1f*H1f, M2f = A2f*H2f;
                    float B1f = M0f - 2*M1f + 2*M2f;
                    float B2f = 2*M1f - (4.0f/3.0f)*M0f - (2.0f/3.0f)*M2f;
                    float sB1 = sqrtf(B1f), W = 0.5f*(s0 + sB1);
                    b1 = 0.5f*(s0 - sB1);
                    b0 = 0.5f*(W + sqrtf(W*W + B2f));
                    b2 = W - b0;
                }
                int u0=abs(ulpd(b0, SLOTS[i].b0)), u1=abs(ulpd(b1, SLOTS[i].b1)), u2=abs(ulpd(b2, SLOTS[i].b2));
                if (u0==0) ex0++; if (u1==0) ex1++; if (u2==0) ex2++;
                tot += u0+u1+u2;
                if (u0>maxu) maxu=u0; if (u1>maxu) maxu=u1; if (u2>maxu) maxu=u2;
            }
            printf("stage=%d am=%d: ex=(%2d,%2d,%2d)/20 max=%3d tot=%4d\n", stage, am, ex0, ex1, ex2, maxu, tot);
        }
    }
    return 0;
}
