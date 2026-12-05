#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

typedef struct { float f0, Q, g, b0, b1, b2, a1, a2; } C;
static const C CASES[12] = {
    {  8000.0f, 1.0f, 12.041199826559248f, 1.799528837f, -1.206591368f,  0.185886249f, -0.813561082f, 0.592384815f },
    {  8000.0f, 2.0f, 12.041199826559248f, 1.406453729f, -1.014669657f,  0.488124728f, -0.889756560f, 0.769665420f },
    {  8000.0f, 1.0f,  6.0f,               1.334245205f, -0.922003210f,  0.294546843f, -0.769677043f, 0.476465911f },
    { 16000.0f, 1.0f, 12.041199826559248f, 2.173770905f, -0.247082636f, -0.052880552f,  0.522888064f, 0.350919783f },
    { 16000.0f, 2.0f, 12.041199826559248f, 1.726331353f,  0.381199032f,  0.232518509f,  0.747664094f, 0.592384815f },
    { 12000.0f, 1.0f, 12.041199826559248f, 2.078237772f, -0.715377390f,  0.025745610f, -0.067332223f, 0.455938131f },
    { 12000.0f, 2.0f,  6.0f,               1.254585743f, -0.136020482f,  0.417367965f, -0.037554126f, 0.573487401f },
    {  6000.0f, 1.0f, 12.041199826559248f, 1.613521814f, -1.441532373f,  0.312529981f, -1.190712452f, 0.675231934f },
    {  4000.0f, 1.0f, 12.041199826559248f, 1.411324382f, -1.658136368f,  0.482563555f, -1.533913851f, 0.769665420f },
    {  1000.0f, 0.5f,  6.0f,               1.092410207f, -1.828454733f,  0.751662791f, -1.815203667f, 0.830821931f },
    {  1000.0f, 1.0f,  6.0f,               1.046619654f, -1.898632646f,  0.868354321f, -1.895153046f, 0.911494315f },
    {  1000.0f, 2.0f, 12.0f,               1.049979448f, -1.953135729f,  0.919988930f, -1.950896859f, 0.967729568f },
};

static void test_variant(const char *name, int mode) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    const double PId = 3.14159265358979323846;
    int tot = 0, mx = 0, ex = 0;
    printf("%-28s:", name);
    for (int i = 0; i < 12; i++) {
        float f0=CASES[i].f0, Q=CASES[i].Q, g=CASES[i].g;
        float a1=CASES[i].a1, a2=CASES[i].a2;
        double G = (mode & 1) ? pow(10.0, (double)g/20.0) : (double)powf(10.0f, 0.05f*g);
        double A = (mode & 1) ? sqrt(G) : (double)sqrtf((float)G);
        double b0d, b1d, b2d;
        if (mode == 0) {
            // Pure f64 from oracle's f32 a1,a2
            double w0 = 2*PId*f0/48000.0, w1 = PId/3, w2 = 2*PId/3;
            double r1=1+0.5*a1-0.5*a2, i1=0.86602540378443864676*(a1+a2);
            double r2=1-0.5*a1-0.5*a2, i2=0.86602540378443864676*(a1-a2);
            double A1=r1*r1+i1*i1, A2=r2*r2+i2*i2;
            double d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
            double H1=(d1*d1+(w0*w1*A/Q)*(w0*w1*A/Q))/(d1*d1+(w0*w1/(Q*A))*(w0*w1/(Q*A)));
            double H2=(d2*d2+(w0*w2*A/Q)*(w0*w2*A/Q))/(d2*d2+(w0*w2/(Q*A))*(w0*w2/(Q*A)));
            double s0=1.0+a1+a2, M0=s0*s0, M1=A1*H1, M2=A2*H2;
            double B1=M0-2*M1+2*M2, B2=2*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
            double W=0.5*(s0+sqrt(B1));
            b1d=0.5*(s0-sqrt(B1)); b0d=0.5*(W+sqrt(W*W+B2)); b2d=W-b0d;
        } else if (mode == 2) {
            // Pure f32 throughout, Vicanek phi basis!
            float w0=2*PIf*(f0/fs), w1=PIf/3.0f, w2=2*PIf/3.0f;
            float A0 = (1+a1+a2)*(1+a1+a2);
            float A1p = (1-a1+a2)*(1-a1+a2);
            float A2p = -4.0f*a2;
            // M_A(w) = A0*(1-s) + A1p*s + A2p*4*s*(1-s), s=0.25 and s=0.75
            float A1 = 0.75f*A0 + 0.25f*A1p + 0.75f*A2p;
            float A2 = 0.25f*A0 + 0.75f*A1p + 0.75f*A2p;
            float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
            float n1=w0*w1*(float)A/Q, k1=w0*w1/(Q*(float)A);
            float n2=w0*w2*(float)A/Q, k2=w0*w2/(Q*(float)A);
            float H1=(d1*d1+n1*n1)/(d1*d1+k1*k1), H2=(d2*d2+n2*n2)/(d2*d2+k2*k2);
            float M0=A0, M1=A1*H1, M2=A2*H2;
            float B1=M0-2*M1+2*M2, B2=2*M1-(4.0f/3.0f)*M0-(2.0f/3.0f)*M2;
            float s0=1+a1+a2, sB1=sqrtf(B1), W=0.5f*(s0+sB1);
            b1d=0.5f*(s0-sB1); b0d=0.5f*(W+sqrtf(W*W+B2)); b2d=W-(float)b0d;
        } else if (mode == 3) {
            // Pure f32, sqrtf(H) then square, Vicanek A0/A1p/A2p
            float w0=2*PIf*(f0/fs), w1=PIf/3.0f, w2=2*PIf/3.0f;
            float A0 = (1+a1+a2)*(1+a1+a2);
            float A1p = (1-a1+a2)*(1-a1+a2);
            float A2p = -4.0f*a2;
            float A1 = 0.75f*A0 + 0.25f*A1p + 0.75f*A2p;
            float A2 = 0.25f*A0 + 0.75f*A1p + 0.75f*A2p;
            float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
            float n1=w0*w1*(float)A/Q, k1=w0*w1/(Q*(float)A);
            float n2=w0*w2*(float)A/Q, k2=w0*w2/(Q*(float)A);
            float h1=sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1)), h2=sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2));
            float M0=A0, M1=A1*(h1*h1), M2=A2*(h2*h2);
            float B1=M0-2*M1+2*M2, B2=2*M1-(4.0f/3.0f)*M0-(2.0f/3.0f)*M2;
            float s0=1+a1+a2, sB1=sqrtf(B1), W=0.5f*(s0+sB1);
            b1d=0.5f*(s0-sB1); b0d=0.5f*(W+sqrtf(W*W+B2)); b2d=W-(float)b0d;
        } else if (mode == 4) {
            // Pure f32, Vicanek f/f0 form: H = ((1-(f/f0)^2)^2 + (f/f0*A/Q)^2) / ...
            float f1=8000.0f, f2=16000.0f;
            float A0=(1+a1+a2)*(1+a1+a2), A1p=(1-a1+a2)*(1-a1+a2), A2p=-4.0f*a2;
            float A1=0.75f*A0+0.25f*A1p+0.75f*A2p, A2=0.25f*A0+0.75f*A1p+0.75f*A2p;
            float u1=f1/f0, u2=f2/f0;
            float d1=1-u1*u1, d2=1-u2*u2;
            float Af=(float)A;
            float H1=(d1*d1+(u1*Af/Q)*(u1*Af/Q))/(d1*d1+(u1/(Q*Af))*(u1/(Q*Af)));
            float H2=(d2*d2+(u2*Af/Q)*(u2*Af/Q))/(d2*d2+(u2/(Q*Af))*(u2/(Q*Af)));
            float M0=A0, M1=A1*H1, M2=A2*H2;
            float B1=M0-2*M1+2*M2, B2=2*M1-(4.0f/3.0f)*M0-(2.0f/3.0f)*M2;
            float s0=1+a1+a2, sB1=sqrtf(B1), W=0.5f*(s0+sB1);
            b1d=0.5f*(s0-sB1); b0d=0.5f*(W+sqrtf(W*W+B2)); b2d=W-(float)b0d;
        } else if (mode == 5) {
            // Double solve, f32 H = (f/f0) form with sqrtf(H)^2
            float f1=8000.0f, f2=16000.0f;
            float A0=(1+a1+a2)*(1+a1+a2), A1p=(1-a1+a2)*(1-a1+a2), A2p=-4.0f*a2;
            float A1=0.75f*A0+0.25f*A1p+0.75f*A2p, A2=0.25f*A0+0.75f*A1p+0.75f*A2p;
            float u1=f1/f0, u2=f2/f0;
            float d1=1-u1*u1, d2=1-u2*u2;
            float Af=(float)A;
            float h1=sqrtf((d1*d1+(u1*Af/Q)*(u1*Af/Q))/(d1*d1+(u1/(Q*Af))*(u1/(Q*Af))));
            float h2=sqrtf((d2*d2+(u2*Af/Q)*(u2*Af/Q))/(d2*d2+(u2/(Q*Af))*(u2/(Q*Af))));
            double s0=1.0+a1+a2, M0=s0*s0, M1=(double)A1*((double)h1*h1), M2=(double)A2*((double)h2*h2);
            double B1=M0-2*M1+2*M2, B2=2*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
            double W=0.5*(s0+sqrt(B1));
            b1d=0.5*(s0-sqrt(B1)); b0d=0.5*(W+sqrt(W*W+B2)); b2d=W-b0d;
        }
        int e0=ulpd((float)b0d, CASES[i].b0), e1=ulpd((float)b1d, CASES[i].b1), e2=ulpd((float)b2d, CASES[i].b2);
        int m = abs(e0); if (abs(e1)>m) m=abs(e1); if (abs(e2)>m) m=abs(e2);
        if (m>mx) mx=m;
        tot += abs(e0)+abs(e1)+abs(e2);
        if (e0==0 && e1==0 && e2==0) ex++;
        if (i==0 || i==3 || i==5 || i==10) printf(" [%d:(%+d,%+d,%+d)]", i, e0, e1, e2);
    }
    printf(" | ex=%d/12 max=%d tot=%d\n", ex, mx, tot);
}

int main(void) {
    test_variant("0: pure f64 (f32 a1,a2)", 0);
    test_variant("2: pure f32 Vicanek phi", 2);
    test_variant("3: pure f32 sqrtf + phi", 3);
    test_variant("4: pure f32 u=f/f0", 4);
    test_variant("5: f64 solve, f32 u=f/f0", 5);
    return 0;
}
