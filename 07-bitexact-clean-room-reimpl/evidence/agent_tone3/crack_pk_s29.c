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

int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    // Check: what if we use 6-point or 3-point with f32 A1, A2 = |1 + a1*e^-jw + a2*e^-2jw|^2
    // AND ALSO check using COMPUTED a1, a2 vs oracle a1, a2!
    // AND check: what if Tone3 computes |H(w)| in dB or with analog s = j*2*pi*f (Hz) or f/f0?
    // Wait: check if B1, B2 are computed in float32 OR double when M1 = A1 * h1^2!
    for (int fmode = 0; fmode < 6; fmode++)
    for (int bmode = 0; bmode < 3; bmode++) {
        int ex0=0, ex1=0, ex2=0, tot=0, maxu=0;
        for (int i = 0; i < 20; i++) {
            float f0=SLOTS[i].f0, Q=SLOTS[i].Q, g=SLOTS[i].g, a1=SLOTS[i].a1, a2=SLOTS[i].a2;
            float G=powf(10.0f,g/20.0f), A=sqrtf(G);
            float w0=2*PIf*(f0/fs), w1=PIf/3, w2=2*PIf/3;
            float h1, h2;
            if (fmode == 0) { // (d^2 + G*q^2)/(d^2 + q^2/G)
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2, q1=w0*w1/Q, q2=w0*w2/Q;
                h1=sqrtf((d1*d1+G*q1*q1)/(d1*d1+q1*q1/G));
                h2=sqrtf((d2*d2+G*q2*q2)/(d2*d2+q2*q2/G));
            } else if (fmode == 1) { // analog complex H(jw) = (w0^2 - w^2 + j*w0*w*A/Q)/(w0^2 - w^2 + j*w0*w/(Q*A)) -> |num|/|den|
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
                h1=sqrtf(d1*d1+n1*n1)/sqrtf(d1*d1+k1*k1);
                h2=sqrtf(d2*d2+n2*n2)/sqrtf(d2*d2+k2*k2);
            } else if (fmode == 2) { // Hz: W0=2*pi*f0, W1=2*pi*8000, W2=2*pi*16000!
                float W0=2*PIf*f0, W1=2*PIf*(fs/6), W2=2*PIf*(fs/3);
                float d1=W0*W0-W1*W1, d2=W0*W0-W2*W2, q1=W0*W1/Q, q2=W0*W2/Q;
                h1=sqrtf((d1*d1+G*q1*q1)/(d1*d1+q1*q1/G));
                h2=sqrtf((d2*d2+G*q2*q2)/(d2*d2+q2*q2/G));
            } else if (fmode == 3) { // (f/f0 - f0/f)*Q!
                float u1 = (fs/6)/f0 - f0/(fs/6), u2 = (fs/3)/f0 - f0/(fs/3);
                float t1 = u1*Q, t2 = u2*Q;
                h1=sqrtf((t1*t1+G)/(t1*t1+1.0f/G));
                h2=sqrtf((t2*t2+G)/(t2*t2+1.0f/G));
            } else if (fmode == 4) { // 1 + (G - 1/G) / (1 + ((w^2-w0^2)/(w0*w/(Q*A)))^2)
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float r1 = d1 / (w0*w1/(Q*A)), r2 = d2 / (w0*w2/(Q*A));
                h1 = sqrtf(1.0f + (G*G - 1.0f) / (1.0f + r1*r1));
                h2 = sqrtf(1.0f + (G*G - 1.0f) / (1.0f + r2*r2));
            } else { // Same as 0 but w1 = 2*PIf*(fs/6)/fs, w2 = 2*PIf*(fs/3)/fs
                float w1_=2*PIf*((fs/6)/fs), w2_=2*PIf*((fs/3)/fs);
                float d1=w0*w0-w1_*w1_, d2=w0*w0-w2_*w2_, q1=w0*w1_/Q, q2=w0*w2_/Q;
                h1=sqrtf((d1*d1+G*q1*q1)/(d1*d1+q1*q1/G));
                h2=sqrtf((d2*d2+G*q2*q2)/(d2*d2+q2*q2/G));
            }
            float r1=1+0.5f*a1-0.5f*a2, i1=0.8660254037844386f*(a1+a2);
            float r2=1-0.5f*a1-0.5f*a2, i2=0.8660254037844386f*(a1-a2);
            float A1=r1*r1+i1*i1, A2=r2*r2+i2*i2;
            float b0, b1, b2;
            if (bmode == 0) {
                double s0d=1.0+a1+a2, M0d=s0d*s0d;
                double M1d=(double)A1*((double)h1*h1), M2d=(double)A2*((double)h2*h2);
                double B1=M0d-2*M1d+2*M2d, B2=2*M1d-(4.0/3.0)*M0d-(2.0/3.0)*M2d;
                double W=0.5*(s0d+sqrt(B1));
                b1=(float)(0.5*(s0d-sqrt(B1))); b0=(float)(0.5*(W+sqrt(W*W+B2))); b2=(float)(W-0.5*(W+sqrt(W*W+B2)));
            } else if (bmode == 1) {
                // M1, M2 in f32 -> double B1, B2 -> double W, b0, b1, b2
                float s0f=1.0f+a1+a2;
                double M0d=(float)(s0f*s0f);
                double M1d=(float)(A1*(h1*h1)), M2d=(float)(A2*(h2*h2));
                double B1=M0d-2*M1d+2*M2d, B2=2*M1d-(4.0/3.0)*M0d-(2.0/3.0)*M2d;
                double s0d=sqrt(M0d), W=0.5*(s0d+sqrt(B1));
                b1=(float)(0.5*(s0d-sqrt(B1))); b0=(float)(0.5*(W+sqrt(W*W+B2))); b2=(float)(W-0.5*(W+sqrt(W*W+B2)));
            } else {
                // pure f32 with h1*h1!
                float s0f=1.0f+a1+a2, M0=s0f*s0f, M1=A1*(h1*h1), M2=A2*(h2*h2);
                float B1=M0-2*M1+2*M2, B2=2*M1-(4.0f/3.0f)*M0-(2.0f/3.0f)*M2;
                float sB1=sqrtf(B1), W=0.5f*(s0f+sB1);
                b1=0.5f*(s0f-sB1); b0=0.5f*(W+sqrtf(W*W+B2)); b2=W-b0;
            }
            int u0=abs(ulpd(b0,SLOTS[i].b0)), u1=abs(ulpd(b1,SLOTS[i].b1)), u2=abs(ulpd(b2,SLOTS[i].b2));
            if(u0==0)ex0++; if(u1==0)ex1++; if(u2==0)ex2++;
            if(u0>maxu)maxu=u0; if(u1>maxu)maxu=u1; if(u2>maxu)maxu=u2;
            tot += u0+u1+u2;
        }
        printf("fmode=%d bmode=%d: ex=(%2d,%2d,%2d)/20 max=%3d tot=%4d\n", fmode, bmode, ex0, ex1, ex2, maxu, tot);
    }
    return 0;
}
