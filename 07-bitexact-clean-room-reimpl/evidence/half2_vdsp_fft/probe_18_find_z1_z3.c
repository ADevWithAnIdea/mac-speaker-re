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
    float c1 = (float)cos(M_PI/8.0), s1 = (float)sin(M_PI/8.0);
    float t1 = (float)tan(M_PI/8.0), cot1 = (float)tan(3.0*M_PI/8.0);
    float c9 = (float)cos(9.0*M_PI/8.0), t9 = (float)tan(9.0*M_PI/8.0);
    float c3 = (float)cos(3.0*M_PI/8.0), t3 = (float)tan(3.0*M_PI/8.0);
    // Also check cosf/tanf!
    float c3_f = cosf((float)(3.0*M_PI/8.0)), t3_f = tanf((float)(3.0*M_PI/8.0));
    float c9_f = cosf((float)(9.0*M_PI/8.0)), t9_f = tanf((float)(9.0*M_PI/8.0));
    float s3_f = sinf((float)(3.0*M_PI/8.0));
    float c1_f = cosf((float)(M_PI/8.0)), s1_f = sinf((float)(M_PI/8.0));

    printf("c3=%08x t3=%08x | c3_f=%08x t3_f=%08x | c9=%08x t9=%08x | c9_f=%08x t9_f=%08x\n",
           f2u(c3), f2u(t3), f2u(c3_f), f2u(t3_f), f2u(c9), f2u(t9), f2u(c9_f), f2u(t9_f));
    printf("c1=%08x s1=%08x | c1_f=%08x s1_f=%08x s3_f=%08x\n",
           f2u(c1), f2u(s1), f2u(c1_f), f2u(s1_f), f2u(s3_f));

    // Check c9 * (0.3f * -t9) and c1 * (t1 * 0.3f) etc.:
    float a = 0.3f;
    printf("0.3f tests:\n");
    printf("  c1*(t1*0.3)    = %08x\n", f2u(c1*(t1*a)));
    printf("  c3*(-t3*0.3)   = %08x\n", f2u(c3*(-t3*a)));
    printf("  c3_f*(-t3_f*0.3)=%08x\n", f2u(c3_f*(-t3_f*a)));
    printf("  c9*(-t9*0.3)   = %08x\n", f2u(c9*(-t9*a)));
    printf("  c9_f*(-t9_f*0.3)=%08x\n", f2u(c9_f*(-t9_f*a)));
    printf("  -c9*0.3        = %08x\n", f2u(-c9*a));
    printf("  -s3_f*0.3      = %08x\n", f2u(-s3_f*a));
    // WAIT: WHAT IS sin(3*pi/8) / cos(3*pi/8)? Check c1_f / s1_f etc.!
    // Check ALL 1-bit neighborhoods around c3, t3, c9, t9 on Z[1] and Z[3] for r[3]=a, im[3]=b!
    uint32_t rng = 0x11119999u;
    // Test: what is Z[1] when r[3]=a, im[3]=0? Compare r[1]/a and im[1]/a across 10 inputs!
    printf("\nCheck r[3]=a, im[3]=0 -> Z[1] and Z[3]:\n");
    for (int k = 0; k < 6; k++) {
        rng = rng * 1664525u + 1013904223u;
        float x = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        float r[16]={0}, im[16]={0}; r[3] = x;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
        printf("  x=%08x: Z1=(%08x,%08x) [c3*x=%08x, c3*(-t3*x)=%08x, -c1*x=%08x] | Z3=(%08x,%08x) [c9*x=%08x, c9*(-t9*x)=%08x]\n",
               f2u(x), f2u(r[1]), f2u(im[1]), f2u(c3*x), f2u(c3*(-t3*x)), f2u(-c1*x),
               f2u(r[3]), f2u(im[3]), f2u(c9*x), f2u(c9*(-t9*x)));
    }

    // ALSO check r[3]=a, im[3]=b -> Z[1], Z[3] with:
    //   c_cand * fmaf(t_cand, b, a)   AND   s_cand * fmaf(cot_cand, a, b) !!
    // WAIT A SECOND!!
    // For (a+ib)*(c - is):
    //   Factor out c: c * (a + (s/c)*b) + i * c * (b - (s/c)*a)
    //   Factor out s: s * ((c/s)*a + b) + i * s * ((c/s)*b - a)   <-- WHEN |s| > |c| (i.e. theta in (pi/4, 3pi/4)!!),
    //   WAIT A SECOND!! STOP EVERYTHING!!
    //   WHEN |s| > |c|, |s/c| = |tan(theta)| > 1 (BAD NUMERICS / OVERFLOW AT pi/2!!),
    //   WHEREAS |c/s| = |cot(theta)| < 1!!
    //   TEST FACTORING OUT `s` (USING `cot = c/s`!) FOR theta = 3*pi/8 (Z[1] for r[3], Z[3] for r[1])!!
    //   Wait: if you factor out `s` for W_16^3 = (s1, -c1), then s = c1 (`0x3f6c835e`), c/s = t1 (`0x3ed413cd`)!
    //   We ALREADY tested `c1 * fmaf(t1, a, b)` and got 857/1000!
    //   WHAT ABOUT THE OTHER SIGN / ORDER:
    //     For W_16^3: (s1*a + c1*b) + i*(s1*b - c1*a)
    //     What about `(-c1) * fmaf(-t1, a, -b)`? Same!
    //     What about TWO-STEP: (a + ib) * W_16^1 * W_16^2 = ...?
    //   WAIT: CHECK WHAT `c3 * (-t3 * x)` GAVE IN THE PRINT ABOVE!
    //   AND ALSO TEST `r[1]=a, im[1]=b` -> `Z[1], Z[3], Z[5], Z[7], Z[9], Z[11], Z[13], Z[15]`!
    //   AND TEST `r[3]=a, im[3]=b` -> `Z[1], Z[3], Z[5], Z[7], Z[9], Z[11], Z[13], Z[15]`!
    // Let's test if Z[1] for r[3] matches c3*fma(t3_cand, b, a) for ANY t3_cand near cot1 (within +-4 ULPs)
    // and c3_cand near c3 (within +-4 ULPs)!
    printf("\nGrid search (c, t) +-4 ULPs for r[3] -> Z[1] and Z[3]:\n");
    for (int dc = -3; dc <= 3; dc++) {
        for (int dt = -3; dt <= 3; dt++) {
            uint32_t uc = f2u(c3) + dc, ut = f2u(t3) + dt;
            float cc, tt; memcpy(&cc, &uc, 4); memcpy(&tt, &ut, 4);
            int d1 = 0, d3 = 0;
            uint32_t r2 = 0x11119999u;
            for (int k = 0; k < 200; k++) {
                r2 = r2 * 1664525u + 1013904223u; float x = (float)(int32_t)r2 * (1.0f / 2147483648.0f);
                r2 = r2 * 1664525u + 1013904223u; float y = (float)(int32_t)r2 * (1.0f / 2147483648.0f);
                float rr[16]={0}, ii[16]={0}; rr[3] = x; ii[3] = y;
                DSPSplitComplex sc = {rr, ii};
                vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
                if (f2u(rr[1]) != f2u(cc*fmaf(tt, y, x)) || f2u(ii[1]) != f2u(cc*fmaf(-tt, x, y))) d1++;
                if (f2u(rr[3]) != f2u(cc*fmaf(-tt, x, -y)) || f2u(ii[3]) != f2u(cc*fmaf(-tt, y, x))) d3++;
            }
            if (d1 < 50) printf("  Z[1] dc=%+d dt=%+d (c=%08x, t=%08x): diffs=%d/200\n", dc, dt, uc, ut, d1);
            if (d3 < 50) printf("  Z[3] dc=%+d dt=%+d (c=%08x, t=%08x): diffs=%d/200\n", dc, dt, uc, ut, d3);
        }
    }
    // Also grid search around (-c1, t1) for Z[3] and (c1, t1) for Z[1]!
    for (int dc = -3; dc <= 3; dc++) {
        for (int dt = -3; dt <= 3; dt++) {
            uint32_t uc = f2u(c1) + dc, ut = f2u(t1) + dt;
            float cc, tt; memcpy(&cc, &uc, 4); memcpy(&tt, &ut, 4);
            int d1 = 0, d3 = 0;
            uint32_t r2 = 0x11119999u;
            for (int k = 0; k < 200; k++) {
                r2 = r2 * 1664525u + 1013904223u; float x = (float)(int32_t)r2 * (1.0f / 2147483648.0f);
                r2 = r2 * 1664525u + 1013904223u; float y = (float)(int32_t)r2 * (1.0f / 2147483648.0f);
                float rr[16]={0}, ii[16]={0}; rr[3] = x; ii[3] = y;
                DSPSplitComplex sc = {rr, ii};
                vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
                if (f2u(rr[1]) != f2u(cc*fmaf(tt, x, y)) || f2u(ii[1]) != f2u(cc*fmaf(tt, y, -x))) d1++;
                if (f2u(rr[3]) != f2u((-cc)*fmaf(tt, y, x)) || f2u(ii[3]) != f2u((-cc)*fmaf(-tt, x, y))) d3++;
            }
            if (d1 < 50) printf("  Z[1](c1,t1) dc=%+d dt=%+d (c=%08x, t=%08x): diffs=%d/200\n", dc, dt, uc, ut, d1);
            if (d3 < 50) printf("  Z[3](-c1,t1) dc=%+d dt=%+d (c=%08x, t=%08x): diffs=%d/200\n", dc, dt, uc, ut, d3);
        }
    }

    vDSP_destroy_fftsetup(setup);
    return 0;
}
