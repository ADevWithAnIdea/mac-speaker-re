#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void probe_cmul(void) {
    FFTSetup setup = vDSP_create_fftsetup(4, kFFTRadix2);
    // Test 1: ONLY in_r[1]=a, in_i[1]=b (all other 15 inputs = 0)!
    // Then Z[1] = (a+ib)*W_16^1, Z[2] = (a+ib)*W_16^2, Z[3] = (a+ib)*W_16^3!
    float c1 = (float)cos(2*M_PI*1/16), s1 = (float)sin(2*M_PI*1/16);
    float s2 = (float)cos(2*M_PI*2/16);
    float c3 = (float)cos(2*M_PI*3/16), s3 = (float)sin(2*M_PI*3/16);
    // Also test s3_f = 0x3f6c835f!
    uint32_t u_f = 0x3f6c835fu; float s3_f; memcpy(&s3_f, &u_f, 4);

    // Wait: WHAT IF Z[1], Z[2], Z[3] are computed by:
    //   (a) non-fma: c*a + s*b, c*b - s*a
    //   (b) fma1:    fmaf(c, a, s*b), fmaf(c, b, -(s*a))
    //   (c) fma2:    fmaf(s, b, c*a), fmaf(-s, a, c*b)
    //   (d) 3-mul:   k1 = c*(a+b), k2 = a*(s-c), k3 = b*(c+s) ...
    //   (e) factored for k=2: s2*(a+b), s2*(b-a)
    //   (f) double-precision? (No, single-precision NEON/ARM64!)
    //   (g) Wait: what if `r[1]=a, i[1]=b` in Z[3] uses W_16^3 = (s1, -c1) WITH s3_f = 0x3f6c835f?!
    //       WHY was r[1]=1 at Z[3] = (3ec3ef15, bf6c835f)??
    //       WAIT A SECOND! Check tangent formula:
    //         t = tan(pi/8) = sqrt(2) - 1 = 0.41421356237309504880!
    //         c1 = cos(pi/8), s1 = sin(pi/8) = c1 * t!
    //         Wait: what is c1 * (1 + t)? No, what is 1 / cos(pi/8)?
    //         Let's check ALL formulas on 1000 random (a, b) pairs for Z[1], Z[2], Z[3]!
    uint32_t rng = 0x77778888u;
    int d1[5] = {0}, d2[5] = {0}, d3[5] = {0};
    for (int t = 0; t < 1000; t++) {
        rng = rng * 1664525u + 1013904223u; float a = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        float r[16] = {0}, im[16] = {0};
        r[1] = a; im[1] = b;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);

        // Check Z[1]
        float z1r[5] = {
            c1*a + s1*b,
            fmaf(c1, a, s1*b),
            fmaf(s1, b, c1*a),
            c1*(a + (s1/c1)*b),
            fmaf(c1, a, fmaf(s1, b, 0.0f))
        };
        float z1i[5] = {
            c1*b - s1*a,
            fmaf(c1, b, -(s1*a)),
            fmaf(-s1, a, c1*b),
            c1*(b - (s1/c1)*a),
            -(fmaf(s1, a, -(c1*b)))
        };
        for (int m = 0; m < 5; m++) {
            if (f2u(r[1]) != f2u(z1r[m]) || f2u(im[1]) != f2u(z1i[m])) d1[m]++;
        }

        // Check Z[2]
        float z2r[5] = {
            s2*a + s2*b,
            fmaf(s2, a, s2*b),
            s2*(a + b),
            (s2*a) + (s2*b),
            s2*(a + b)
        };
        float z2i[5] = {
            s2*b - s2*a,
            fmaf(s2, b, -(s2*a)),
            s2*(b - a),
            -(s2*a - s2*b),
            -(s2*(a - b))
        };
        for (int m = 0; m < 5; m++) {
            if (f2u(r[2]) != f2u(z2r[m]) || f2u(im[2]) != f2u(z2i[m])) d2[m]++;
        }

        // Check Z[3] with c3, s3_f
        float z3r[5] = {
            c3*a + s3_f*b,
            fmaf(c3, a, s3_f*b),
            fmaf(s3_f, b, c3*a),
            c3*a + s3*b,
            fmaf(s3, b, c3*a)
        };
        float z3i[5] = {
            c3*b - s3_f*a,
            fmaf(c3, b, -(s3_f*a)),
            fmaf(-s3_f, a, c3*b),
            c3*b - s3*a,
            fmaf(-s3, a, c3*b)
        };
        for (int m = 0; m < 5; m++) {
            if (f2u(r[3]) != f2u(z3r[m]) || f2u(im[3]) != f2u(z3i[m])) d3[m]++;
        }
    }
    printf("Isolated (a+ib)*W_16^k at r[1]=a, im[1]=b (1000 trials):\n");
    printf("  Z[1] (nf, fma1, fma2, tan, fma1b): %d %d %d %d %d\n", d1[0], d1[1], d1[2], d1[3], d1[4]);
    printf("  Z[2] (nf, fma1, fact, alt, fact2): %d %d %d %d %d\n", d2[0], d2[1], d2[2], d2[3], d2[4]);
    printf("  Z[3] (nf_f, fma1_f, fma2_f, nf, fma2): %d %d %d %d %d\n", d3[0], d3[1], d3[2], d3[3], d3[4]);

    // Print first 3 raw (a, b) -> Z[1], Z[2], Z[3] and compare!
    printf("\nSample raw values for a=0.3f, b=0.7f at r[1], im[1]:\n");
    {
        float a = 0.3f, b = 0.7f;
        float r[16] = {0}, im[16] = {0};
        r[1] = a; im[1] = b;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
        printf("  Z[1] act=(%08x, %08x) | nf=(%08x,%08x) fma1=(%08x,%08x) fma2=(%08x,%08x)\n",
               f2u(r[1]), f2u(im[1]),
               f2u(c1*a+s1*b), f2u(c1*b-s1*a),
               f2u(fmaf(c1,a,s1*b)), f2u(fmaf(c1,b,-(s1*a))),
               f2u(fmaf(s1,b,c1*a)), f2u(fmaf(-s1,a,c1*b)));
        printf("  Z[2] act=(%08x, %08x) | nf=(%08x,%08x) fma1=(%08x,%08x) fact=(%08x,%08x)\n",
               f2u(r[2]), f2u(im[2]),
               f2u(s2*a+s2*b), f2u(s2*b-s2*a),
               f2u(fmaf(s2,a,s2*b)), f2u(fmaf(s2,b,-(s2*a))),
               f2u(s2*(a+b)), f2u(s2*(b-a)));
        printf("  Z[3] act=(%08x, %08x) | nf_f=(%08x,%08x) fma1_f=(%08x,%08x) fma2_f=(%08x,%08x)\n",
               f2u(r[3]), f2u(im[3]),
               f2u(c3*a+s3_f*b), f2u(c3*b-s3_f*a),
               f2u(fmaf(c3,a,s3_f*b)), f2u(fmaf(c3,b,-(s3_f*a))),
               f2u(fmaf(s3_f,b,c3*a)), f2u(fmaf(-s3_f,a,c3*b)));
    }

    // ALSO check r[2]=a, im[2]=b -> Z[1], Z[2], Z[3]!
    printf("\nIsolated (a+ib) at r[2]=a, im[2]=b -> Z[1], Z[2], Z[3]:\n");
    {
        float a = 0.3f, b = 0.7f;
        float r[16] = {0}, im[16] = {0};
        r[2] = a; im[2] = b;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
        printf("  Z[1] act=(%08x, %08x) | nf=(%08x,%08x) fma1=(%08x,%08x) fact=(%08x,%08x)\n",
               f2u(r[1]), f2u(im[1]),
               f2u(s2*a+s2*b), f2u(s2*b-s2*a),
               f2u(fmaf(s2,a,s2*b)), f2u(fmaf(s2,b,-(s2*a))),
               f2u(s2*(a+b)), f2u(s2*(b-a)));
        printf("  Z[2] act=(%08x, %08x) | pure(-i)=(%08x,%08x)\n",
               f2u(r[2]), f2u(im[2]), f2u(b), f2u(-a));
    }

    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    probe_cmul();
    return 0;
}
