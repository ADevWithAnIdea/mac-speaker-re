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

    // Modes:
    // 0: A1,A2 in f32 (am0: 1+a1^2+a2^2+a1-a2+a1a2), H1,H2 in double, solve in double!
    // 1: A1,A2 in f32 (am1: r^2+i^2), H1,H2 in double, solve in double!
    // 2: A1,A2 in double, H1,H2 in f32 (d^2+Gq^2)/(d^2+q^2/G), solve in double!
    // 3: A1,A2 in double, h1=sqrtf(H1), H1=h1*h1 (f32), solve in double!
    // 4: a1_f=sqrtf(A1_am0), H1 in double, M1 = a1_f*a1_f*H1!
    // 5: a1_f=sqrtf(A1_am1), H1 in double, M1 = a1_f*a1_f*H1!
    // 6: A1_am0 in f32 -> float M1 = A1*(float)H1_d, solve in double!
    // 7: A1_am1 in f32 -> float M1 = A1*(float)H1_d, solve in double!
    // 8: A1_d, H1_d -> float M1 = (float)(A1_d * H1_d), solve in double!
    // 9: A1_am0 in f32, H1 in f32 -> M1 = (double)A1 * (double)H1, solve in double!
    // 10: A1_am1 in f32, H1 in f32 -> M1 = (double)A1 * (double)H1, solve in double!
    // 11: A1 = 1 + a1^2 + a2^2 + a1*(1+a2) - a2 in f32, H1 in double, solve in double!
    // 12: A1 = (1-a2)^2 + a1^2 + a2 + a1*(1+a2) in f32, H1 in double!
    // 13: A1 = 1 + a1*(a1 + 1 + a2) + a2*(a2 - 1) in f32, H1 in double!
    // 14: A1 = (1 + a1 + a2)^2 - a1 - 3*a2 - a1*a2 in f32, H1 in double!
    for (int m = 0; m < 15; m++) {
        double dot=0, n1=0, n2=0;
        int ex0=0, ex1=0, ex2=0, tot=0, maxu=0;
        for (int i = 0; i < 20; i++) {
            float f0=SLOTS[i].f0, Q=SLOTS[i].Q, g=SLOTS[i].g, a1=SLOTS[i].a1, a2=SLOTS[i].a2;
            double a1d=a1, a2d=a2, Gd=pow(10.0,(double)g/20.0);
            double w0d=2*M_PI*((double)f0/48000.0), w1d=M_PI/3, w2d=2*M_PI/3;
            double d1d=w0d*w0d-w1d*w1d, d2d=w0d*w0d-w2d*w2d, q1d=w0d*w1d/Q, q2d=w0d*w2d/Q;
            double H1d=(d1d*d1d+Gd*q1d*q1d)/(d1d*d1d+q1d*q1d/Gd);
            double H2d=(d2d*d2d+Gd*q2d*q2d)/(d2d*d2d+q2d*q2d/Gd);
            double A1d=1+a1d*a1d+a2d*a2d+a1d-a2d+a1d*a2d;
            double A2d=1+a1d*a1d+a2d*a2d-a1d-a2d-a1d*a2d;

            float G=powf(10.0f,g/20.0f), w0=2*PIf*(f0/fs), w1=PIf/3, w2=2*PIf/3;
            float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2, q1=w0*w1/Q, q2=w0*w2/Q;
            float H1f=(d1*d1+G*q1*q1)/(d1*d1+q1*q1/G), H2f=(d2*d2+G*q2*q2)/(d2*d2+q2*q2/G);
            float A1_0=1+a1*a1+a2*a2+a1-a2+a1*a2, A2_0=1+a1*a1+a2*a2-a1-a2-a1*a2;
            float r1=1+0.5f*a1-0.5f*a2, i1=0.8660254037844386f*(a1+a2);
            float r2=1-0.5f*a1-0.5f*a2, i2=0.8660254037844386f*(a1-a2);
            float A1_1=r1*r1+i1*i1, A2_1=r2*r2+i2*i2;

            double s0d=1+a1d+a2d, M0d=s0d*s0d, M1d, M2d;
            if (m==0) { M1d=(double)A1_0*H1d; M2d=(double)A2_0*H2d; }
            else if (m==1) { M1d=(double)A1_1*H1d; M2d=(double)A2_1*H2d; }
            else if (m==2) { M1d=A1d*(double)H1f; M2d=A2d*(double)H2f; }
            else if (m==3) { float h1=sqrtf(H1f), h2=sqrtf(H2f); M1d=A1d*(double)(h1*h1); M2d=A2d*(double)(h2*h2); }
            else if (m==4) { float s1=sqrtf(A1_0), s2=sqrtf(A2_0); M1d=(double)s1*s1*H1d; M2d=(double)s2*s2*H2d; }
            else if (m==5) { float s1=sqrtf(A1_1), s2=sqrtf(A2_1); M1d=(double)s1*s1*H1d; M2d=(double)s2*s2*H2d; }
            else if (m==6) { M1d=(float)(A1_0*(float)H1d); M2d=(float)(A2_0*(float)H2d); }
            else if (m==7) { M1d=(float)(A1_1*(float)H1d); M2d=(float)(A2_1*(float)H2d); }
            else if (m==8) { M1d=(float)(A1d*H1d); M2d=(float)(A2d*H2d); }
            else if (m==9) { M1d=(double)A1_0*(double)H1f; M2d=(double)A2_0*(double)H2f; }
            else if (m==10) { M1d=(double)A1_1*(double)H1f; M2d=(double)A2_1*(double)H2f; }
            else if (m==11) { float a1_=1+a1*a1+a2*a2+a1*(1+a2)-a2, a2_=1+a1*a1+a2*a2-a1*(1+a2)-a2; M1d=a1_*H1d; M2d=a2_*H2d; }
            else if (m==12) { float d_=1-a2, a1_=d_*d_+a1*a1+a2+a1*(1+a2), a2_=d_*d_+a1*a1+a2-a1*(1+a2); M1d=a1_*H1d; M2d=a2_*H2d; }
            else if (m==13) { float a1_=1+a1*(a1+1+a2)+a2*(a2-1), a2_=1+a1*(a1-1-a2)+a2*(a2-1); M1d=a1_*H1d; M2d=a2_*H2d; }
            else { float s0f=1+a1+a2, a1_=s0f*s0f-a1-3*a2-a1*a2, a2_=s0f*s0f-3*a1-3*a2-3*a1*a2; M1d=a1_*H1d; M2d=a2_*H2d; }

            double B1=M0d-2*M1d+2*M2d, B2=2*M1d-(4.0/3.0)*M0d-(2.0/3.0)*M2d;
            double W=0.5*(s0d+sqrt(B1));
            float b1=(float)(0.5*(s0d-sqrt(B1)));
            float b0=(float)(0.5*(W+sqrt(W*W+B2)));
            float b2=(float)(W-0.5*(W+sqrt(W*W+B2)));

            double pe = (double)b0 - f64_b0[i];
            dot += pe*obs_err[i]; n1 += pe*pe; n2 += obs_err[i]*obs_err[i];
            int u0=abs(ulpd(b0,SLOTS[i].b0)), u1=abs(ulpd(b1,SLOTS[i].b1)), u2=abs(ulpd(b2,SLOTS[i].b2));
            if(u0==0)ex0++; if(u1==0)ex1++; if(u2==0)ex2++;
            if(u0>maxu)maxu=u0; if(u1>maxu)maxu=u1; if(u2>maxu)maxu=u2;
            tot += u0+u1+u2;
        }
        double corr = (n1>0 && n2>0) ? dot/sqrt(n1*n2) : 0;
        printf("m=%2d: corr=%+.3f ex=(%2d,%2d,%2d)/20 max=%3d tot=%4d\n", m, corr, ex0, ex1, ex2, maxu, tot);
    }
    return 0;
}
