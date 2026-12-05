#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t dbits(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

int main(void) {
    // 1. Probe Yy1[0..3] for a2 = 0 and a1 = -(1 + 2^-27), -(0.5 + 2^-27), -(1.5 + 2^-27), -(0.75 + 2^-27)
    double a1s[] = {
        -(1.0 + ldexp(1.0, -27)),
        -(0.5 + ldexp(1.0, -27)),
        -(0.75 + ldexp(1.0, -27)),
        -(1.25 + ldexp(1.0, -27)),
        -(1.5 + ldexp(1.0, -27)),
        -0.3718293847123456
    };
    for (int i = 0; i < 6; i++) {
        double a1 = a1s[i];
        double m1 = -a1;
        double cc[5] = { 1.0, 0.0, 0.0, a1, 0.0 };
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cc, 1);
        double Xz[4] = {0}, D[4] = {0, 0, 0, 1.0}, Y[4] = {0};
        vDSP_biquadD(st, D, Xz, 1, Y, 1, 4);
        vDSP_biquad_DestroySetupD(st);
        double p2 = m1 * m1;
        double p3 = p2 * m1;
        double p4_a = p3 * m1;
        double p4_b = p2 * p2;
        printf("a1=%.17g:\n", a1);
        printf("  Y[0]=0x%016llx  m1 =0x%016llx (diff=%lld)\n", (unsigned long long)dbits(Y[0]), (unsigned long long)dbits(m1), (long long)(dbits(Y[0])-dbits(m1)));
        printf("  Y[1]=0x%016llx  p2 =0x%016llx (diff=%lld)\n", (unsigned long long)dbits(Y[1]), (unsigned long long)dbits(p2), (long long)(dbits(Y[1])-dbits(p2)));
        printf("  Y[2]=0x%016llx  p3 =0x%016llx (diff=%lld)\n", (unsigned long long)dbits(Y[2]), (unsigned long long)dbits(p3), (long long)(dbits(Y[2])-dbits(p3)));
        printf("  Y[3]=0x%016llx  p4a=0x%016llx (diff=%lld) p4b=0x%016llx (diff=%lld)\n",
               (unsigned long long)dbits(Y[3]),
               (unsigned long long)dbits(p4_a), (long long)(dbits(Y[3])-dbits(p4_a)),
               (unsigned long long)dbits(p4_b), (long long)(dbits(Y[3])-dbits(p4_b)));
    }

    // 2. Test whether Y[2] and Y[3] depend on y[0] and y[1] via intermediate values!
    // Use a1 = -1.0, a2 = 0.0, and FMA probe between ALL pairs of {y[-2], y[-1], x[0], x[1], x[2], x[3]}!
    // Wait: if we vary a1 and a2 slightly (e.g. a1 = -fa, x[0] = fb), we can detect EXACTLY which multiplications are FMA'd onto which accumulators!
    printf("\n=== Probe Y[0..3] with ONLY x[0] and x[1] vs y[-1] ===\n");
    // Check if Y[2] with y[-1] = y1 is ALWAYS equal to Yy1[2] * y1 (for random a1, a2, y1)!
    {
        uint64_t rng = 0x123456789ULL;
        int lin_mism[4] = {0};
        for (int t = 0; t < 100; t++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double a1 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -52);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double a2 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double y1 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            double cc[5] = {1, 0, 0, a1, a2};
            vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cc, 1);
            double Xz[4] = {0};
            double D1[4] = {0, 0, 0, 1.0}, Y1[4] = {0};
            double Dy[4] = {0, 0, 0, y1},  Yy[4] = {0};
            vDSP_biquadD(st, D1, Xz, 1, Y1, 1, 4);
            vDSP_biquadD(st, Dy, Xz, 1, Yy, 1, 4);
            vDSP_biquad_DestroySetupD(st);
            for (int k = 0; k < 4; k++) {
                if (dbits(Yy[k]) != dbits(Y1[k] * y1)) lin_mism[k]++;
            }
        }
        printf("Yy[k] != Y1[k] * y1 (out of 100): k=0:%d k=1:%d k=2:%d k=3:%d\n",
               lin_mism[0], lin_mism[1], lin_mism[2], lin_mism[3]);
    }

    // 3. Check 2-step recurrence: does Y[2] = Y_from_y0_y1 when x[0..3]=0?
    // Set x = 0, y[-2] = 0, y[-1] = 1 -> gives Y[0], Y[1], Y[2], Y[3].
    // Now run a SECOND N=4 call starting with D = {0, 0, Y[0], Y[1]} and check if its Y'[0], Y'[1] == Y[2], Y[3]!!
    printf("\n=== Check if (Y[2], Y[3]) == next-step from (Y[0], Y[1])! ===\n");
    {
        uint64_t rng = 0x5555555555ULL;
        int rec_mism[2] = {0};
        for (int t = 0; t < 100; t++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double a1 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -52);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double a2 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            double cc[5] = {1, 0, 0, a1, a2};
            vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cc, 1);
            double Xz[4] = {0};
            double D1[4] = {0, 0, 0.3, -0.7}, Y1[4] = {0};
            vDSP_biquadD(st, D1, Xz, 1, Y1, 1, 4);
            double D2[4] = {0, 0, Y1[0], Y1[1]}, Y2[4] = {0};
            vDSP_biquadD(st, D2, Xz, 1, Y2, 1, 4);
            vDSP_biquad_DestroySetupD(st);
            if (dbits(Y1[2]) != dbits(Y2[0])) rec_mism[0]++;
            if (dbits(Y1[3]) != dbits(Y2[1])) rec_mism[1]++;
        }
        printf("Y[2..3] != next(Y[0..1]) (out of 100): Y[2]:%d Y[3]:%d\n", rec_mism[0], rec_mism[1]);
    }

    return 0;
}
