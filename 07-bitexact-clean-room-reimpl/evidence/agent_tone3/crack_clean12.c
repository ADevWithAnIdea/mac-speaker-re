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

int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    printf("=== CHECKING a1, a2 ON 12 CLEAN CASES ===\n");
    for (int m = 0; m < 6; m++) {
        int ex1=0, ex2=0, tot=0;
        printf("m=%d:", m);
        for (int i = 0; i < 12; i++) {
            float f0=CASES[i].f0, Q=CASES[i].Q, g=CASES[i].g;
            float G = (m==4) ? powf(10.0f, 0.05f*g) : powf(10.0f, g/20.0f);
            float A = (m==3) ? powf(10.0f, g/40.0f) : sqrtf(G);
            float w0 = (m==1) ? (2*PIf*f0/fs) : (m==2) ? (f0*(2*PIf/fs)) : (2*PIf*(f0/fs));
            float sig = w0 / (2.0f*Q*A);
            float wd = (m==5) ? (w0 * sqrtf(1.0f - 1.0f/(4.0f*Q*Q*G))) : sqrtf(w0*w0 - sig*sig);
            float a1 = -2.0f * expf(-sig) * cosf(wd);
            float a2 = expf(-2.0f * sig);
            int d1 = ulpd(a1, CASES[i].a1), d2 = ulpd(a2, CASES[i].a2);
            if (!d1) ex1++; if (!d2) ex2++;
            tot += abs(d1) + abs(d2);
            printf(" (%+d,%+d)", d1, d2);
        }
        printf(" | ex=(%2d,%2d) tot=%d\n", ex1, ex2, tot);
    }

    printf("\n=== CHECKING b0, b1, b2 GIVEN EXACT ORACLE (a1, a2) ===\n");
    for (int i = 0; i < 12; i++) {
        double f0=CASES[i].f0, Q=CASES[i].Q, g=CASES[i].g, a1=CASES[i].a1, a2=CASES[i].a2;
        double G=pow(10.0,g/20.0), w0=2*M_PI*(f0/48000.0), w1=M_PI/3, w2=2*M_PI/3;
        double s0=1+a1+a2, M0=s0*s0;
        double A1=1+a1*a1+a2*a2+a1-a2+a1*a2, A2=1+a1*a1+a2*a2-a1-a2-a1*a2;
        double d1=w0*w0-w1*w1, d2=w0*w0-w2*w2, q1=w0*w1/Q, q2=w0*w2/Q;
        double H1=(d1*d1+G*q1*q1)/(d1*d1+q1*q1/G), H2=(d2*d2+G*q2*q2)/(d2*d2+q2*q2/G);
        double M1=A1*H1, M2=A2*H2;
        double B1=M0-2*M1+2*M2, B2=2*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
        double W=0.5*(s0+sqrt(B1));
        float rb1=(float)(0.5*(s0-sqrt(B1))), rb0=(float)(0.5*(W+sqrt(W*W+B2))), rb2=(float)(W-0.5*(W+sqrt(W*W+B2)));
        printf("f0=%5.0f Q=%.1f g=%5.2f: dULP_f64(b0,b1,b2)=(%+3d, %+3d, %+4d)\n",
            f0, Q, g, ulpd(CASES[i].b0, rb0), ulpd(CASES[i].b1, rb1), ulpd(CASES[i].b2, rb2));
    }
    return 0;
}
