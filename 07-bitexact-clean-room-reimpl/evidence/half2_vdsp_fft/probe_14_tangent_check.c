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

    // 1. Check r[2] = a, im[2] = 0 -> Z[2]! Why did a=0.3f give im=-0.30000004 (be99999b)?!
    printf("=== Check r[2]=a, im[2]=0 -> Z[2] ===\n");
    float vals[] = {1.0f, 0.3f, 0.7f, 0.1f, 0.2f, 0.5f, 0.9f};
    for (int i = 0; i < 7; i++) {
        float r[16] = {0}, im[16] = {0};
        r[2] = vals[i];
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
        printf("  a=%.9g (%08x) -> Z[2]=(%08x, %08x) (neg a = %08x)\n",
               vals[i], f2u(vals[i]), f2u(r[2]), f2u(im[2]), f2u(-vals[i]));
    }

    // 2. Test tangent-factored complex multiply on Z[1] and Z[3] (1000 trials)!
    float c1 = (float)cos(M_PI / 8.0);
    float s1 = (float)sin(M_PI / 8.0);
    float t1_d = (float)tan(M_PI / 8.0);      // (float)(sqrt(2)-1)
    float t1_f = s1 / c1;
    float cot_d = (float)(1.0 / tan(M_PI / 8.0)); // (float)(sqrt(2)+1)
    float cot_f = c1 / s1;
    printf("\nConstants:\n");
    printf("  c1=%08x s1=%08x t1_d=%08x t1_f=%08x cot_d=%08x cot_f=%08x\n",
           f2u(c1), f2u(s1), f2u(t1_d), f2u(t1_f), f2u(cot_d), f2u(cot_f));
    printf("  s1*cot_d=%08x s1*cot_f=%08x c1*t1_d=%08x c1*t1_f=%08x\n",
           f2u(s1*cot_d), f2u(s1*cot_f), f2u(c1*t1_d), f2u(c1*t1_f));

    // Also test a=0.3f, b=0.7f at r[1], im[1] for Z[1] and Z[3]:
    {
        float a = 0.3f, b = 0.7f;
        float r[16] = {0}, im[16] = {0};
        r[1] = a; im[1] = b;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
        printf("\na=0.3f, b=0.7f:\n");
        printf("  Z[1] act = (%08x, %08x)\n", f2u(r[1]), f2u(im[1]));
        printf("    c1*fma(t1_d,b,a) = (%08x, %08x)\n", f2u(c1*fmaf(t1_d,b,a)), f2u(c1*fmaf(-t1_d,a,b)));
        printf("    c1*(a+t1_d*b)    = (%08x, %08x)\n", f2u(c1*(a+t1_d*b)), f2u(c1*(b-t1_d*a)));
        printf("    c1*fma(t1_f,b,a) = (%08x, %08x)\n", f2u(c1*fmaf(t1_f,b,a)), f2u(c1*fmaf(-t1_f,a,b)));
        printf("  Z[3] act = (%08x, %08x)\n", f2u(r[3]), f2u(im[3]));
        printf("    s1*fma(cot_d,b,a)= (%08x, %08x)\n", f2u(s1*fmaf(cot_d,b,a)), f2u(s1*fmaf(-cot_d,a,b)));
        printf("    s1*(a+cot_d*b)   = (%08x, %08x)\n", f2u(s1*(a+cot_d*b)), f2u(s1*(b-cot_d*a)));
        printf("    c1*fma(t1_d,a,b) = (%08x, %08x)\n", f2u(c1*fmaf(t1_d,a,b)), f2u(c1*fmaf(t1_d,b,-a)));
        printf("    s1*fma(cot_f,b,a)= (%08x, %08x)\n", f2u(s1*fmaf(cot_f,b,a)), f2u(s1*fmaf(-cot_f,a,b)));
        // What about 2-stage: first multiply by W_16^1 = (c1, -s1), then multiply by W_8^1 = (s2, -s2)??
        float s2 = (float)M_SQRT1_2;
        float u1r = c1*fmaf(t1_d, b, a), u1i = c1*fmaf(-t1_d, a, b);
        printf("    W8*W16(fma)      = (%08x, %08x)\n", f2u(s2*(u1r+u1i)), f2u(s2*(u1i-u1r)));
    }

    // Check 1000 trials for Z[1] and Z[3] with tangent/cotangent formulas!
    uint32_t rng = 0x77778888u;
    int d1_fma = 0, d1_nf = 0, d1_fmaf = 0;
    int d3_cot_fma = 0, d3_cot_nf = 0, d3_c1_fma = 0, d3_cotf_fma = 0;
    for (int t = 0; t < 1000; t++) {
        rng = rng * 1664525u + 1013904223u; float a = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        float r[16] = {0}, im[16] = {0};
        r[1] = a; im[1] = b;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);

        if (f2u(r[1]) != f2u(c1*fmaf(t1_d,b,a)) || f2u(im[1]) != f2u(c1*fmaf(-t1_d,a,b))) d1_fma++;
        if (f2u(r[1]) != f2u(c1*(a+t1_d*b)) || f2u(im[1]) != f2u(c1*(b-t1_d*a))) d1_nf++;
        if (f2u(r[1]) != f2u(c1*fmaf(t1_f,b,a)) || f2u(im[1]) != f2u(c1*fmaf(-t1_f,a,b))) d1_fmaf++;

        if (f2u(r[3]) != f2u(s1*fmaf(cot_d,b,a)) || f2u(im[3]) != f2u(s1*fmaf(-cot_d,a,b))) d3_cot_fma++;
        if (f2u(r[3]) != f2u(s1*(a+cot_d*b)) || f2u(im[3]) != f2u(s1*(b-cot_d*a))) d3_cot_nf++;
        if (f2u(r[3]) != f2u(c1*fmaf(t1_d,a,b)) || f2u(im[3]) != f2u(c1*fmaf(t1_d,b,-a))) d3_c1_fma++;
        if (f2u(r[3]) != f2u(s1*fmaf(cot_f,b,a)) || f2u(im[3]) != f2u(s1*fmaf(-cot_f,a,b))) d3_cotf_fma++;
    }
    printf("\n1000 trials:\n");
    printf("  Z[1]: c1*fma(t1_d)=%d c1*nf(t1_d)=%d c1*fma(t1_f)=%d\n", d1_fma, d1_nf, d1_fmaf);
    printf("  Z[3]: s1*fma(cot_d)=%d s1*nf(cot_d)=%d c1*fma(t1_d,a,b)=%d s1*fma(cot_f)=%d\n",
           d3_cot_fma, d3_cot_nf, d3_c1_fma, d3_cotf_fma);

    // ALSO check r[1] = 1, im[1] = 0 vs r[1] = 0, im[1] = 1 across ALL 16 bins!
    // And check r[1]=1, r[3]=0 vs r[1]=0.3, r[2]=0... Wait: what about 3-mul Gauss complex multiply?!
    // Gauss: k1 = a*(c+s), k2 = b*(s-c), k3 = c*(a-b) -> re = k3 + k2? No:
    //   c*a + s*b = (a+b)*c + b*(s-c) = a*(c-s) + s*(a+b)
    //   c*b - s*a = (b-a)*c + a*(c-s) = ...
    // Let's test Gauss 3-mul too!
    int d1_g1 = 0, d1_g2 = 0;
    float cs_p = c1 + s1, cs_m = c1 - s1;
    for (int t = 0; t < 1000; t++) {
        rng = rng * 1664525u + 1013904223u; float a = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        float r[16] = {0}, im[16] = {0};
        r[1] = a; im[1] = b;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);

        // Gauss 1: k1 = c*(a+b), k2 = a*(s-c), k3 = b*(c+s) -> re = k1 - ... wait:
        // (a + ib)(c - is) = (ac + bs) + i(bc - as)
        // t = c*(a+b); re = t + (s-c)*b; im = t - (c+s)*a;  Wait: t - (c+s)*a = cb - sa, t + (s-c)*b = ca + sb!
        float g1r = fmaf(s1 - c1, b, c1*(a + b));
        float g1i = fmaf(-(c1 + s1), a, c1*(a + b));
        if (f2u(r[1]) != f2u(g1r) || f2u(im[1]) != f2u(g1i)) d1_g1++;
        float g2r = c1*(a+b) + (s1-c1)*b;
        float g2i = c1*(a+b) - (c1+s1)*a;
        if (f2u(r[1]) != f2u(g2r) || f2u(im[1]) != f2u(g2i)) d1_g2++;
        (void)cs_p; (void)cs_m;
    }
    printf("  Z[1] Gauss: fma=%d nf=%d\n", d1_g1, d1_g2);

    vDSP_destroy_fftsetup(setup);
    return 0;
}
