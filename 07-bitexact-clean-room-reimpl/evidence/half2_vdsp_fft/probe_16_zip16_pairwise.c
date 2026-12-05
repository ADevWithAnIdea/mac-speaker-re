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
    float c1 = (float)cos(M_PI / 8.0), t1 = (float)tan(M_PI / 8.0);
    float s1 = (float)sin(M_PI / 8.0), cot1 = (float)tan(3.0 * M_PI / 8.0);
    float s2 = (float)M_SQRT1_2;
    float c_pi2 = (float)cos(M_PI / 2.0), t_pi2 = (float)tan(M_PI / 2.0);
    uint32_t rng = 0x11119999u;

    // 1. Test ONLY r[3]=a, im[3]=b -> Z[1], Z[2], Z[3]!
    int d3_z1_tan = 0, d3_z1_conj = 0, d3_z3_tan = 0, d3_z3_conj = 0;
    for (int t = 0; t < 1000; t++) {
        rng = rng * 1664525u + 1013904223u; float a = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        float r[16] = {0}, im[16] = {0};
        r[3] = a; im[3] = b;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);

        // Z[1] = (a+ib)*W_16^3:
        //   Option A: s1 * fmaf(cot1, b, a), s1 * fmaf(-cot1, a, b)
        //   Option B: c1 * fmaf(t1, a, b), c1 * fmaf(t1, b, -a)   [= -i * (a+ib) * conj(W_16^1) = (b - ia)*c1*(1 + i*t1)!]
        if (f2u(r[1]) != f2u(s1*fmaf(cot1, b, a)) || f2u(im[1]) != f2u(s1*fmaf(-cot1, a, b))) d3_z1_tan++;
        if (f2u(r[1]) != f2u(c1*fmaf(t1, a, b)) || f2u(im[1]) != f2u(c1*fmaf(t1, b, -a))) d3_z1_conj++;

        // Z[3] = (a+ib)*W_16^9 = (-c1 + i*s1)*(a+ib) = (-c1*a - s1*b) + i*(-c1*b + s1*a)
        //   Option A: -c1 * fmaf(t1, b, a), -c1 * fmaf(-t1, a, b)
        //   Option B: s1 * fmaf(-cot1, a, -b), s1 * fmaf(-cot1, b, a)  [= +i * (a+ib) * conj(W_16^3)]
        if (f2u(r[3]) != f2u((-c1)*fmaf(t1, b, a)) || f2u(im[3]) != f2u((-c1)*fmaf(-t1, a, b))) d3_z3_tan++;
        if (f2u(r[3]) != f2u(s1*fmaf(-cot1, a, -b)) || f2u(im[3]) != f2u(s1*fmaf(-cot1, b, a))) d3_z3_conj++;
    }
    printf("1. Isolated r[3]=a, im[3]=b (1000 trials):\n");
    printf("   Z[1]: s1*cot=%d  c1*conj(W1)=%d\n", d3_z1_tan, d3_z1_conj);
    printf("   Z[3]: -c1*t1=%d  s1*conj(W3)=%d\n", d3_z3_tan, d3_z3_conj);

    // 2. Test ONLY r[0],i[0] + r[2],i[2] -> Z[1], Z[2], Z[3] (checks FMA fusion of c2 with a0!)
    int d02_z1_sep = 0, d02_z1_fma = 0, d02_z2_sep = 0, d02_z2_fma = 0;
    for (int t = 0; t < 1000; t++) {
        rng = rng * 1664525u + 1013904223u; float a0 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b0 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float a2 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b2 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        float r[16] = {0}, im[16] = {0};
        r[0] = a0; im[0] = b0; r[2] = a2; im[2] = b2;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);

        // Z[1]: a0 + S2*(a2+b2), b0 + S2*(b2-a2)
        float u2r = a2 + b2, u2i = b2 - a2;
        if (f2u(r[1]) != f2u(a0 + s2*u2r) || f2u(im[1]) != f2u(b0 + s2*u2i)) d02_z1_sep++;
        if (f2u(r[1]) != f2u(fmaf(s2, u2r, a0)) || f2u(im[1]) != f2u(fmaf(s2, u2i, b0))) d02_z1_fma++;

        // Z[2]: a0 + c_pi2 * fmaf(t_pi2, b2, a2)
        float v2r = fmaf(t_pi2, b2, a2), v2i = fmaf(-t_pi2, a2, b2);
        if (f2u(r[2]) != f2u(a0 + c_pi2*v2r) || f2u(im[2]) != f2u(b0 + c_pi2*v2i)) d02_z2_sep++;
        if (f2u(r[2]) != f2u(fmaf(c_pi2, v2r, a0)) || f2u(im[2]) != f2u(fmaf(c_pi2, v2i, b0))) d02_z2_fma++;
    }
    printf("2. Pair (0, 2) (1000 trials):\n");
    printf("   Z[1]: sep=%d fma=%d\n", d02_z1_sep, d02_z1_fma);
    printf("   Z[2]: sep=%d fma=%d\n", d02_z2_sep, d02_z2_fma);

    // 3. Test ONLY r[1],i[1] + r[3],i[3] -> Z[1], Z[5], Z[9], Z[13] AND Z[3], Z[7], Z[11], Z[15]!
    int d13_z1_sep = 0, d13_z1_fact = 0, d13_z3_sep = 0, d13_z3_fact = 0;
    for (int t = 0; t < 1000; t++) {
        rng = rng * 1664525u + 1013904223u; float a1 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b1 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float a3 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b3 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        float r[16] = {0}, im[16] = {0};
        r[1] = a1; im[1] = b1; r[3] = a3; im[3] = b3;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);

        // For Z[1]: u1 = (a1+t1*b1, b1-t1*a1), u3 = (t1*a3+b3, t1*b3-a3)
        float u1r = fmaf(t1, b1, a1), u1i = fmaf(-t1, a1, b1);
        float u3r = fmaf(t1, a3, b3), u3i = fmaf(t1, b3, -a3);
        // Sep: c1*u1 + c1*u3; Fact: c1*(u1 + u3)
        if (f2u(r[1]) != f2u(c1*u1r + c1*u3r) || f2u(im[1]) != f2u(c1*u1i + c1*u3i)) d13_z1_sep++;
        if (f2u(r[1]) != f2u(c1*(u1r + u3r)) || f2u(im[1]) != f2u(c1*(u1i + u3i))) d13_z1_fact++;
        // Also check Z[3]: v1 = (a1+cot*b1, b1-cot*a1), v3 = (-cot*a3-b3, a3-cot*b3)
        float v1r = fmaf(cot1, b1, a1), v1i = fmaf(-cot1, a1, b1);
        float v3r = fmaf(-cot1, a3, -b3), v3i = fmaf(-cot1, b3, a3);
        if (f2u(r[3]) != f2u(s1*v1r + s1*v3r) || f2u(im[3]) != f2u(s1*v1i + s1*v3i)) d13_z3_sep++;
        if (f2u(r[3]) != f2u(s1*(v1r + v3r)) || f2u(im[3]) != f2u(s1*(v1i + v3i))) d13_z3_fact++;
    }
    printf("3. Pair (1, 3) (1000 trials):\n");
    printf("   Z[1]: sep=%d fact(c1*(u1+u3))=%d\n", d13_z1_sep, d13_z1_fact);
    printf("   Z[3]: sep=%d fact(s1*(v1+v3))=%d\n", d13_z3_sep, d13_z3_fact);

    // 4. Test ONLY r[0],i[0] + r[1],i[1] -> Z[1]! (checks FMA fusion of c1 with a0!)
    int d01_z1_sep = 0, d01_z1_fma = 0;
    for (int t = 0; t < 1000; t++) {
        rng = rng * 1664525u + 1013904223u; float a0 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b0 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float a1 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b1 = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        float r[16] = {0}, im[16] = {0};
        r[0] = a0; im[0] = b0; r[1] = a1; im[1] = b1;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);

        float u1r = fmaf(t1, b1, a1), u1i = fmaf(-t1, a1, b1);
        if (f2u(r[1]) != f2u(a0 + c1*u1r) || f2u(im[1]) != f2u(b0 + c1*u1i)) d01_z1_sep++;
        if (f2u(r[1]) != f2u(fmaf(c1, u1r, a0)) || f2u(im[1]) != f2u(fmaf(c1, u1i, b0))) d01_z1_fma++;
    }
    printf("4. Pair (0, 1) (1000 trials):\n");
    printf("   Z[1]: sep=%d fma(c1,u1,a0)=%d\n", d01_z1_sep, d01_z1_fma);

    vDSP_destroy_fftsetup(setup);
    return 0;
}
