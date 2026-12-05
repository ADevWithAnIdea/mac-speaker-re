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
    // Test ALL clean ways to compute G, A, w0, sig, wd, a1, a2!
    for (int gm = 0; gm < 8; gm++)
    for (int dm = 0; dm < 4; dm++)
    for (int wm = 0; wm < 3; wm++) {
        int ex1=0, ex2=0, tot=0;
        for (int i = 0; i < 12; i++) {
            float f0=CASES[i].f0, Q=CASES[i].Q, g=CASES[i].g;
            float G, A;
            if (gm==0) { G=powf(10.0f, 0.05f*g); A=sqrtf(G); }
            else if (gm==1) { G=powf(10.0f, 0.05f*g); A=powf(10.0f, 0.025f*g); }
            else if (gm==2) { G=expf(g*0.11512925464970229f); A=sqrtf(G); }
            else if (gm==3) { A=expf(g*0.057564627324851146f); G=A*A; }
            else if (gm==4) { G=exp2f(g*0.16609640474436812f); A=sqrtf(G); }
            else if (gm==5) { A=exp2f(g*0.08304820237218406f); G=A*A; }
            else if (gm==6) { G=(float)pow(10.0, 0.05*(double)g); A=sqrtf(G); }
            else { G=powf(10.0f, g/20.0f); A=powf(10.0f, g/40.0f); }

            float w0 = (wm==0)?(2*PIf*(f0/fs)) : (wm==1)?(2*PIf*f0/fs) : (f0*(2*PIf/fs));
            float sig = w0 / (2.0f*Q*A);
            float wd;
            if (dm==0) wd = sqrtf(w0*w0 - sig*sig);
            else if (dm==1) wd = sqrtf((w0 - sig)*(w0 + sig));
            else if (dm==2) { float q = 1.0f/(2.0f*Q*A); wd = w0 * sqrtf(1.0f - q*q); }
            else { float s_w = sig/w0; wd = w0 * sqrtf(1.0f - s_w*s_w); }

            float a1 = -2.0f * expf(-sig) * cosf(wd);
            float a2 = expf(-2.0f * sig);
            int d1 = abs(ulpd(a1, CASES[i].a1)), d2 = abs(ulpd(a2, CASES[i].a2));
            if (!d1) ex1++; if (!d2) ex2++;
            tot += d1 + d2;
        }
        if (tot <= 6) {
            printf("gm=%d dm=%d wm=%d: ex1=%2d/12 ex2=%2d/12 tot=%2d\n", gm, dm, wm, ex1, ex2, tot);
        }
    }

    // Print exact diffs for gm=0 dm=0..3 wm=0
    printf("\nDetailed gm=0 (0.05f*g) wm=0:\n");
    for (int dm = 0; dm < 4; dm++) {
        printf("  dm=%d:", dm);
        int tot = 0;
        for (int i = 0; i < 12; i++) {
            float f0=CASES[i].f0, Q=CASES[i].Q, g=CASES[i].g;
            float G=powf(10.0f, 0.05f*g), A=sqrtf(G);
            float w0=2*PIf*(f0/fs), sig=w0/(2*Q*A);
            float wd = (dm==0)?sqrtf(w0*w0-sig*sig) : (dm==1)?sqrtf((w0-sig)*(w0+sig)) : (dm==2)?(w0*sqrtf(1-1/(4*Q*Q*G))) : (w0*sqrtf(1-(sig/w0)*(sig/w0)));
            float a1=-2*expf(-sig)*cosf(wd), a2=expf(-2*sig);
            int d1=ulpd(a1,CASES[i].a1), d2=ulpd(a2,CASES[i].a2);
            tot += abs(d1)+abs(d2);
            printf(" (%+d,%+d)", d1, d2);
        }
        printf(" tot=%d\n", tot);
    }

    // ALSO check our current stage08_tone3.c peaking formula (NO FMA) on the 12 clean cases!
    printf("\nstage08_tone3.c peaking (h=sqrtf, A1=r^2+i^2, double solve) on 12 clean cases:\n");
    for (int i = 0; i < 12; i++) {
        float f0=CASES[i].f0, Q=CASES[i].Q, g=CASES[i].g;
        float a1=CASES[i].a1, a2=CASES[i].a2;
        float G=powf(10.0f, 0.05f*g), A=sqrtf(G);
        float w0=2*PIf*f0/fs, w1=PIf/3, w2=2*PIf/3;
        float r1=1+0.5f*a1-0.5f*a2, i1=0.8660254037844386f*(a1+a2);
        float r2=1-0.5f*a1-0.5f*a2, i2=0.8660254037844386f*(a1-a2);
        float A1f=r1*r1+i1*i1, A2f=r2*r2+i2*i2;
        float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
        float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
        float h1=sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1)), h2=sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2));
        double s0d=1.0+a1+a2, M0d=s0d*s0d, M1d=(double)A1f*((double)h1*h1), M2d=(double)A2f*((double)h2*h2);
        double B1=M0d-2*M1d+2*M2d, B2=2*M1d-(4.0/3.0)*M0d-(2.0/3.0)*M2d;
        double W=0.5*(s0d+sqrt(B1));
        float b1=(float)(0.5*(s0d-sqrt(B1))), b0=(float)(0.5*(W+sqrt(W*W+B2))), b2=(float)(W-0.5*(W+sqrt(W*W+B2)));
        printf("  f0=%5.0f Q=%.1f g=%5.2f: dULP=(%+3d, %+3d, %+4d)\n",
            f0, Q, g, ulpd(b0, CASES[i].b0), ulpd(b1, CASES[i].b1), ulpd(b2, CASES[i].b2));
    }
    return 0;
}
