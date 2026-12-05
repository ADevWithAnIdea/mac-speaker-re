#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    FFTSetup setup = vDSP_create_fftsetup(4, kFFTRadix2);
    float a = 0.3f, b = 0.7f;
    float r[16] = {0}, im[16] = {0};
    r[3] = a; im[3] = b;
    DSPSplitComplex sc = {r, im};
    vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);

    float c1 = (float)cos(M_PI/8.0), s1 = (float)sin(M_PI/8.0);
    float t1 = (float)tan(M_PI/8.0), cot1 = (float)tan(3.0*M_PI/8.0);
    float s2 = (float)M_SQRT1_2;

    printf("r[3]=0.3f, im[3]=0.7f:\n");
    printf("  Z[1] act = (%08x, %08x) = (%.9g, %.9g)\n", f2u(r[1]), f2u(im[1]), r[1], im[1]);
    printf("    s1*fma(cot1,b,a) = (%08x, %08x)\n", f2u(s1*fmaf(cot1,b,a)), f2u(s1*fmaf(-cot1,a,b)));
    printf("    c1*fma(t1,a,b)   = (%08x, %08x)\n", f2u(c1*fmaf(t1,a,b)), f2u(c1*fmaf(t1,b,-a)));
    // WAIT: WHAT ABOUT TWO-STAGE: FIRST W_8^1 = s2*(a+b, b-a), THEN W_16^1 = c1*fma(t1, ...)?!
    // Wait: (a+ib) * W_8^1 * W_16^1 = (a+ib) * W_16^2 * W_16^1 = (a+ib) * W_16^3!!
    {
        float u1 = s2*(a+b), v1 = s2*(b-a);
        float zr = c1*fmaf(t1, v1, u1), zi = c1*fmaf(-t1, u1, v1);
        printf("    W16^1(W8^1)      = (%08x, %08x)\n", f2u(zr), f2u(zi));
        // Or FIRST W_16^1, THEN W_8^1?!
        float p1 = c1*fmaf(t1, b, a), q1 = c1*fmaf(-t1, a, b);
        printf("    W8^1(W16^1)      = (%08x, %08x)\n", f2u(s2*(p1+q1)), f2u(s2*(q1-p1)));
        // Or WHAT ABOUT: c1*s2 * (fma(t1, b-a, a+b))?!
        // Wait: (a+ib)*(s1 - ic1): what about fmaf(s1, a, c1*b)?
        printf("    fma(s1,a,c1*b)   = (%08x, %08x)\n", f2u(fmaf(s1,a,c1*b)), f2u(fmaf(s1,b,-(c1*a))));
        printf("    fma(c1,b,s1*a)   = (%08x, %08x)\n", f2u(fmaf(c1,b,s1*a)), f2u(fmaf(-c1,a,s1*b)));
        printf("    s1*a+c1*b (nf)   = (%08x, %08x)\n", f2u(s1*a+c1*b), f2u(s1*b-c1*a));
        // WAIT: WHAT ABOUT (a+ib) * W_16^(-1) * (-i)? No, that's c1*fma(t1,a,b).
        // WAIT: WHAT ABOUT (b - i*a) * W_16^(-1)?
        //   (b - ia)*(c1 + is1) = (c1*b + s1*a) + i*(s1*b - c1*a)
        //   = c1*(b + t1*a) + i*c1*(t1*b - a) -> SAME as c1*fma(t1,a,b)!
        // WAIT: WHY DID c1*fma(t1,a,b) FAIL?! Check what values they actually are!
    }
    printf("  Z[3] act = (%08x, %08x) = (%.9g, %.9g)\n", f2u(r[3]), f2u(im[3]), r[3], im[3]);
    printf("    -c1*fma(t1,b,a)  = (%08x, %08x)\n", f2u(-c1*fmaf(t1,b,a)), f2u(-c1*fmaf(-t1,a,b)));
    printf("    s1*fma(-cot,a,-b)= (%08x, %08x)\n", f2u(s1*fmaf(-cot1,a,-b)), f2u(s1*fmaf(-cot1,b,a)));
    // Check W_16^3 * W_8^3 (for Z[3], W_16^9 = W_16^3 * W_16^6 = W_16^3 * W_8^3):
    {
        float u1 = s2*(b-a), v1 = -s2*(a+b);
        float zr = s1*fmaf(cot1, v1, u1), zi = s1*fmaf(-cot1, u1, v1);
        printf("    W16^3(W8^3)      = (%08x, %08x)\n", f2u(zr), f2u(zi));
        float p1 = s1*fmaf(cot1, b, a), q1 = s1*fmaf(-cot1, a, b);
        printf("    W8^3(W16^3)      = (%08x, %08x)\n", f2u(s2*(q1-p1)), f2u(-s2*(p1+q1)));
    }
    // Check Z[2] for r[3]=0.3f, im[3]=0.7f too! (W_16^6 = (-s2, -s2))
    printf("  Z[2] act = (%08x, %08x)\n", f2u(r[2]), f2u(im[2]));
    printf("    s2*(b-a),-s2(a+b)= (%08x, %08x)\n", f2u(s2*(b-a)), f2u(-s2*(a+b)));
    printf("    -s2*(a-b),-s2... = (%08x, %08x)\n", f2u((-s2)*(a-b)), f2u((-s2)*(a+b)));

    // ALSO test r[3]=1.0f, im[3]=0.0f vs r[3]=0.0f, im[3]=1.0f at Z[1], Z[2], Z[3]
    // AND check r[3]=a, im[3]=0 for a = 0.3f!
    {
        float r2[16]={0}, i2[16]={0}; r2[3] = 0.3f;
        DSPSplitComplex sc2 = {r2, i2};
        vDSP_fft_zip(setup, &sc2, 1, 4, kFFTDirection_Forward);
        printf("\nr[3]=0.3f, im[3]=0:\n");
        printf("  Z[1]=(%08x,%08x) | 0.3*s1=%08x -0.3*c1=%08x\n",
               f2u(r2[1]), f2u(i2[1]), f2u(0.3f*s1), f2u(-0.3f*c1));
        printf("  Z[3]=(%08x,%08x) | -0.3*c1=%08x 0.3*s1=%08x | s1*(-cot*0.3)=%08x\n",
               f2u(r2[3]), f2u(i2[3]), f2u(-0.3f*c1), f2u(0.3f*s1), f2u(s1*(-cot1*0.3f)));
    }

    vDSP_destroy_fftsetup(setup);
    return 0;
}
