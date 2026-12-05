#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void probe_zip16_details(void) {
    FFTSetup setup = vDSP_create_fftsetup(4, kFFTRadix2);

    printf("=== 1. M=16 ALL impulses r[k]=1 -> check exact hex at bins 1, 2, 3, 5, 7 ===\n");
    for (int k = 0; k < 16; k++) {
        float r[16] = {0}, im[16] = {0};
        r[k] = 1.0f;
        DSPSplitComplex c = {r, im};
        vDSP_fft_zip(setup, &c, 1, 4, kFFTDirection_Forward);
        printf("r[%2d]=1: [1]=(%08x,%08x) [2]=(%08x,%08x) [3]=(%08x,%08x) [5]=(%08x,%08x)\n",
               k, f2u(r[1]), f2u(im[1]), f2u(r[2]), f2u(im[2]), f2u(r[3]), f2u(im[3]), f2u(r[5]), f2u(im[5]));
    }

    printf("\n=== 2. M=16 which bins match DIT Radix-2 / Radix-4 / Split-Radix / DIF? ===\n");
    // Check bin-by-bin diffs on 100 trials for DIT-R2, DIT-R4, DIT-SR, and ALSO DIF-R2, DIF-R4, DIF-SR!
    // First, let's check Z[0], Z[4], Z[8], Z[12] (no twiddles at all!)
    // Put +2, -2, eps on Z[4] and Z[2] and Z[1]!
    float eps = 0x1p-24f;
    printf("Z[4] cancellation tree (x[a]=2, x[b]=+-2 so they cancel in Z[4], x[c]=eps):\n");
    // In Z[4], weights are W_16^(4*n) = (-i)^n: 0:+1, 1:-i, 2:-1, 3:+i, 4:+1, 5:-i, 6:-1, 7:+i, ...
    // So indices with same mod 4 have SAME weight; mod 4 differing by 2 have OPPOSITE weight!
    for (int b = 1; b < 16; b++) {
        if ((b % 2) != 0) continue; // real weight (+1 if b%4==0, -1 if b%4==2)
        float sign = ((b % 4) == 0) ? -2.0f : 2.0f;
        int surv = 0;
        for (int c = 2; c < 16; c += 2) {
            if (c == b) continue;
            float r[16] = {0}, im[16] = {0};
            r[0] = 2.0f; r[b] = sign; r[c] = eps;
            DSPSplitComplex sc = {r, im};
            vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
            if (r[4] != 0.0f) surv++;
        }
        printf("  Z[4] pair (0, %2d): %d/6 even survivors\n", b, surv);
    }

    // Now test DIT vs DIF on Z[1] directly!
    // In Z[1], weight of x[n] is W_16^n.
    // Check pair (0, 8): W_16^0 = +1, W_16^8 = -1. Put r[0]=2, r[8]=+2 -> in Z[1], 2*1 + 2*(-1) = 0!
    // Put r[c]=eps for c in {4, 12} (weight -i, +i -> imag part) and c in {1,2,3,...}!
    // Wait: test ALL pairs (a, b) with b = a + 8 (opposite in Z[1]) and (a, b) with b = a + 4 (90 deg in Z[1], so r[a]=2, im[b]=-2 cancels!):
    printf("\nZ[1] exact cancellation test (DIT vs DIF vs Radix-4 vs Split-Radix):\n");
    // Test A: r[1] = 2.0f, im[5] = -2.0f (weights W^1 and -i*W^5 = -i*(-i*W^1) = -W^1 -> CANCEL!)
    //   Add r[9] = 0, r[13] = 0, and put eps at r[0] = eps (Z[1].re should be +eps if r[1] & im[5] cancel BEFORE twiddle W^1, or might lose eps if W^1 applied BEFORE combining 1 & 5!)
    //   Wait: in DIT-R4 (4-pt on 1,5,9,13), (1,9) first, (5,13) first, then (1-9) - i*(5-13) = 2 - i*(-2i) = 0 BEFORE W^1!
    //   In DIT-R2 (8-pt on 1,3,5,7,9,11,13,15), (1,9) first, (5,13) first, then 4-pt on (1,5,9,13) gives 0 BEFORE W^1!
    //   In DIF-R4 (4-pt on (0,4,8,12), (1,5,9,13), ...): (1,9) first, (5,13) first, then (1-9)-i*(5-13)=0 BEFORE W^1!
    //   Wait: ALL of them cancel (1,5) before W^1!
    // What DISTINGUISHES DIT vs DIF?
    //   In DIT: (1, 5, 9, 13) are combined BEFORE (3, 7, 11, 15)!
    //   Specifically, in Z[1]:
    //     In DIT-R2 (8-pt odd on 1,3,5,7,9,11,13,15):
    //       4-pt(1,5,9,13) gives u, 4-pt(3,7,11,15) gives v, then odd_8[1] = u + W_8^1 * v, THEN Z[1] = even_8[1] + W_16^1 * odd_8[1]!
    //       Notice that W_16^3 = W_16^1 * W_8^1 IS COMPUTED AS TWO MULTIPLIES (first W_8^1, then W_16^1)!!
    //       CHECK r[3]=1 -> Z[1] = W_16^3!!
    //       WAIT A SECOND!! Look at r[3]=1 -> Z[1] = W_16^3 in our impulse dump!
    //     In DIT-R4 (4-pt on each mod 4):
    //       Z[1] = f0[1] + W_16^1*f1[1] + W_16^2*f2[1] + W_16^3*f3[1]!
    //       Here W_16^3 is ONE multiply by W_16^3, AND f0[1] & f2[1] combine FIRST, f1[1] & f3[1] combine FIRST!
    //     In DIF-R2:
    //       Stage 1 multiplies (x[n]-x[n+8]) by W_16^n -> x[0]-x[8] by 1, x[1]-x[9] by W_16^1, x[2]-x[10] by W_16^2, ...!
    //       Then 8-pt FFT on those! So Z[1] combines (0,4) -> wait, (0,8) & (4,12) first, then (2,10) & (6,14) with W_8^2, etc.
    //     In DIF-R4:
    //       Stage 1 does radix-4 on (n, n+4, n+8, n+12) for n=0,1,2,3, THEN multiplies by W_16^(n*k) -> then 4-pt FFT!
    //
    // TEST: Check which pairs among {0, 1, 2, 3} (representing the 4 mod-4 cosets in Z[1]!) cancel FIRST!
    // Wait: in Z[1], set r[0]=2, im[2]=0... easier:
    //   Coset 0 (x[0]): weight 1
    //   Coset 2 (x[2]): weight W_16^2 = (s2, -s2). If we put x[2] = (-2*s2, -2*s2) -> x[2]*W_16^2 = (-2, 0), cancels x[0]=2!
    //   Coset 1 (x[1]): weight W_16^1 = (c1, -s1).
    //   Coset 3 (x[3]): weight W_16^3 = (s1, -c1).
    // Even simpler: put x[0] = (2, 0), x[2] = (-2*s2, -2*s2) (so they cancel in Z[1]!), AND x[1] = (eps, 0)!
    //   If coset 0 and coset 2 combine BEFORE coset 1 (DIT-R2, DIT-R4, DIT-SR, DIF-R2), eps SURVIVES!
    //   Now test: put x[1] = (2*c1, 2*s1) [-> x[1]*W^1 = (2, 0)] and x[3] = (-2*s1, -2*c1) [-> x[3]*W^3 = (-2, 0)], and x[0] = (eps, 0)!
    //   Wait: in DIT-R2, DIT-R4, DIT-SR: cosets 1 & 3 combine BEFORE coset 0!
    //   Now test: put x[0] = (2, 0) and x[1] = (-2*c1, -2*s1) [-> cancels x[0]!] and x[2] = (eps, 0) or x[3] = (eps, 0)!
    {
        float s2 = 0.70710676908493041992f;
        float c1 = 0.92387950420379638672f;
        float s1 = 0.38268342614173889160f;
        // Put coset 0 = +2, coset 2 = -2 (after W^2), eps at coset 1:
        float r[16] = {0}, im[16] = {0};
        r[0] = 2.0f; r[2] = -2.0f*s2; im[2] = -2.0f*s2; r[1] = eps;
        DSPSplitComplex sc = {r, im};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
        printf("  cancel(0,2) + eps@1 -> Z[1]=(%.9g, %.9g)\n", r[1], im[1]);

        memset(r, 0, 64); memset(im, 0, 64);
        r[1] = 2.0f*c1; im[1] = 2.0f*s1; r[3] = -2.0f*s1; im[3] = -2.0f*c1; r[0] = eps;
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
        printf("  cancel(1,3) + eps@0 -> Z[1]=(%.9g, %.9g)\n", r[1], im[1]);

        memset(r, 0, 64); memset(im, 0, 64);
        r[0] = 2.0f; r[1] = -2.0f*c1; im[1] = -2.0f*s1; r[2] = eps;
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
        printf("  cancel(0,1) + eps@2 -> Z[1]=(%.9g, %.9g)\n", r[1], im[1]);

        memset(r, 0, 64); memset(im, 0, 64);
        r[0] = 2.0f; r[1] = -2.0f*c1; im[1] = -2.0f*s1; r[3] = eps;
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);
        printf("  cancel(0,1) + eps@3 -> Z[1]=(%.9g, %.9g)\n", r[1], im[1]);
    }

    // ALSO check bin-by-bin diffs on M=16 for DIT-R4 vs DIF-R4 vs DIF-R2!
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    probe_zip16_details();
    return 0;
}
