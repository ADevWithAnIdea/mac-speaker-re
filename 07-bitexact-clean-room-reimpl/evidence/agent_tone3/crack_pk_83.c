#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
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

// WAIT A SECOND!
// Look at WHY am=1 + hm=3 gave corr=+0.83!
// In am=1: A1 = 1 + a1^2 + a2^2 + a1 - a2 + a1*a2  (has a systematic float32 bias when a1 ~ -2, a2 ~ 1!)
// Wait: check if obs_err IS correlated with 1/(b0-b2) (i.e. random sign or systematic sign?)
// Test clean M1 = (sqrtf(A1)*sqrtf(H1))^2 AND M1 = A1 * H1 with ALL A1, A2 orderings (no /A1 hack)!
int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    double f64_b0[20], obs_err[20];
    for (int i = 0; i < 20; i++) {
        double f0=SLOTS[i].f0, Q=SLOTS[i].Q, g=SLOTS[i].g, a1=SLOTS[i].a1, a2=SLOTS[i].a2;
        double G=pow(10.0,g/20.0), w0=2*M_PI*(f0/48000.0), w1=M_PI/3, w2=2*M_PI/3;
        double s0=1+a1+a2, M0=s0*s0;
        double A1=1+a1*a1+a2*a2+a1-a2+a1*a2, A2=1+a1*a1+a2*a2-a1-a2-a1*a2;
        double d1=w0*w0-w1*w1, d2=w0*w0-w2*w2, q1=w0*w1/Q, q2=w0*w2/Q;
        double H1=(d1*d1+G*q1*q1)/(d1*d1+q1*q1/G), H2=(d2*d2+G*q2*q2)/(d2*d2+q2*q2/G);
        double M1=A1*H1, M2=A2*H2;
        double B1=M0-2*M1+2*M2, B2=2*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
        double W=0.5*(s0+sqrt(B1));
        f64_b0[i] = 0.5*(W+sqrt(W*W+B2));
        obs_err[i] = (double)SLOTS[i].b0 - f64_b0[i];
    }

    // Test clean m1 = sqrtf(A1)*sqrtf(H1), M1 = m1*m1 (and double M1 = (double)m1*m1) across A1 variants!
    for (int am = 0; am < 8; am++)
    for (int sq = 0; sq < 3; sq++) // 0: A*H, 1: m=sqrtf(A)*sqrtf(H), M=m*m (f32), 2: m=sqrtf(A)*sqrtf(H), M=(double)m*m
    for (int solve = 0; solve < 2; solve++) { // 0: double solve, 1: f32 solve
        double dot=0, n1=0, n2=0;
        int ex0=0, ex1=0, ex2=0, tot=0, maxu=0;
        for (int i = 0; i < 20; i++) {
            float f0=SLOTS[i].f0, Q=SLOTS[i].Q, g=SLOTS[i].g, a1=SLOTS[i].a1, a2=SLOTS[i].a2;
            float G=powf(10.0f,g/20.0f);
            float s0=1.0f+a1+a2, M0=s0*s0;
            float A1, A2;
            if (am==0) { A1=1+a1*a1+a2*a2+a1-a2+a1*a2; A2=1+a1*a1+a2*a2-a1-a2-a1*a2; }
            else if (am==1) { float r1=1+0.5f*a1-0.5f*a2,i1=0.86602540378f*(a1+a2),r2=1-0.5f*a1-0.5f*a2,i2=0.86602540378f*(a1-a2); A1=r1*r1+i1*i1; A2=r2*r2+i2*i2; }
            else if (am==2) { A1=1+(a1*a1+a2*a2)+(a1-a2)+a1*a2; A2=1+(a1*a1+a2*a2)-(a1+a2)-a1*a2; }
            else if (am==3) { float q=a1*a1+a2*a2+1; A1=q+a1-a2+a1*a2; A2=q-a1-a2-a1*a2; }
            else if (am==4) { float t=1+a2; A1=t*t+a1*a1-3*a2+a1*t; A2=t*t+a1*a1-3*a2-a1*t; }
            else if (am==5) { float c1=cosf(PIf/3), s1=sinf(PIf/3), c2=cosf(2*PIf/3), s2=sinf(2*PIf/3);
                float r1=1+a1*c1+a2*c2, i1=-a1*s1-a2*s2;
                float r2=1+a1*c2+a2*c2, i2=-a1*s2+a2*s2;
                A1=r1*r1+i1*i1; A2=r2*r2+i2*i2; }
            else if (am==6) { // Complex magnitude using hypotf(r, i)!
                float r1=1+0.5f*a1-0.5f*a2, i1=0.86602540378f*(a1+a2);
                float r2=1-0.5f*a1-0.5f*a2, i2=0.86602540378f*(a1-a2);
                float h1=hypotf(r1,i1), h2=hypotf(r2,i2); A1=h1*h1; A2=h2*h2; }
            else { float s1=1-a1+a2, A1_=s1*s1, A2_=-4*a2; A1=0.75f*M0+0.25f*A1_+0.75f*A2_; A2=0.25f*M0+0.75f*A1_+0.75f*A2_; }

            float w0=2*PIf*(f0/fs), w1=PIf/3, w2=2*PIf/3;
            float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2, q1=w0*w1/Q, q2=w0*w2/Q;
            float H1=(d1*d1+G*q1*q1)/(d1*d1+q1*q1/G), H2=(d2*d2+G*q2*q2)/(d2*d2+q2*q2/G);
            double M0d=M0, M1d, M2d;
            if (sq == 0) { M1d = (float)(A1*H1); M2d = (float)(A2*H2); }
            else if (sq == 1) { float m1=sqrtf(A1)*sqrtf(H1), m2=sqrtf(A2)*sqrtf(H2); M1d=(float)(m1*m1); M2d=(float)(m2*m2); }
            else { float m1=sqrtf(A1)*sqrtf(H1), m2=sqrtf(A2)*sqrtf(H2); M1d=(double)m1*(double)m1; M2d=(double)m2*(double)m2; }

            float b0, b1, b2;
            if (solve == 0) {
                double B1=M0d-2*M1d+2*M2d, B2=2*M1d-(4.0/3.0)*M0d-(2.0/3.0)*M2d;
                double s0d=sqrt(M0d), W=0.5*(s0d+sqrt(B1));
                b1=(float)(0.5*(s0d-sqrt(B1))); b0=(float)(0.5*(W+sqrt(W*W+B2))); b2=(float)(W-0.5*(W+sqrt(W*W+B2)));
            } else {
                float M1f=(float)M1d, M2f=(float)M2d;
                float B1=M0-2*M1f+2*M2f, B2=2*M1f-(4.0f/3.0f)*M0-(2.0f/3.0f)*M2f;
                float sB1=sqrtf(B1), W=0.5f*(s0+sB1);
                b1=0.5f*(s0-sB1); b0=0.5f*(W+sqrtf(W*W+B2)); b2=W-b0;
            }
            double pe = (double)b0 - f64_b0[i];
            dot += pe*obs_err[i]; n1 += pe*pe; n2 += obs_err[i]*obs_err[i];
            int u0=abs(ulpd(b0,SLOTS[i].b0)), u1=abs(ulpd(b1,SLOTS[i].b1)), u2=abs(ulpd(b2,SLOTS[i].b2));
            if(u0==0)ex0++; if(u1==0)ex1++; if(u2==0)ex2++;
            if(u0>maxu)maxu=u0; if(u1>maxu)maxu=u1; if(u2>maxu)maxu=u2;
            tot += u0+u1+u2;
        }
        double corr = (n1>0 && n2>0) ? dot/sqrt(n1*n2) : 0;
        if (corr > 0.72 || tot < 250) {
            printf("am=%d sq=%d solve=%d: corr=%+.3f ex=(%2d,%2d,%2d)/20 max=%3d tot=%4d\n", am, sq, solve, corr, ex0, ex1, ex2, maxu, tot);
        }
    }
    return 0;
}
