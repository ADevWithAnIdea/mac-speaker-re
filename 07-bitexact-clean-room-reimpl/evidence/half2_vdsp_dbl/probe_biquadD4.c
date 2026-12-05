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
    // 1. Check Pure FIR (a1=a2=0) N=4: test all 3 orders of non-FMA mul+add AND all FMA orders!
    uint64_t rng = 0x1122334455667788ULL;
    int m_01_2 = 0, m_02_1 = 0, m_12_0 = 0;
    for (int t = 0; t < 200; t++) {
        double c[5], X[4], D[4], Y[4];
        for (int k = 0; k < 3; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            c[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        c[3] = 0.0; c[4] = 0.0;
        for (int k = 0; k < 4; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            X[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            D[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        double xhist[6] = {D[0], D[1], X[0], X[1], X[2], X[3]};
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        vDSP_biquadD(st, D, X, 1, Y, 1, 4);
        vDSP_biquad_DestroySetupD(st);
        for (int k = 0; k < 4; k++) {
            double t0 = c[0] * xhist[k + 2];
            double t1 = c[1] * xhist[k + 1];
            double t2 = c[2] * xhist[k + 0];
            if (dbits(Y[k]) != dbits((t0 + t1) + t2)) m_01_2++;
            if (dbits(Y[k]) != dbits((t0 + t2) + t1)) m_02_1++;
            if (dbits(Y[k]) != dbits((t1 + t2) + t0)) m_12_0++;
        }
    }
    printf("Pure FIR N=4 non-FMA mismatches (out of 800): (t0+t1)+t2=%d, (t0+t2)+t1=%d, (t1+t2)+t0=%d\n",
           m_01_2, m_02_1, m_12_0);

    // 2. Check Pure IIR lookahead vs sequential!
    // Set b0=1, b1=0, b2=0, a1 = -(1 + 2^-27), a2 = 0, X = [0,0,0,0], y[-1] = 1 + 2^-26, y[-2] = 0
    {
        double a1 = -(1.0 + ldexp(1.0, -27));
        double c[5] = { 1.0, 0.0, 0.0, a1, 0.0 };
        double X[4] = { 0, 0, 0, 0 };
        double y1_init = 1.0 + ldexp(1.0, -26);
        double D[4] = { 0, 0, 0, y1_init };
        double Y[4] = {0};
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        vDSP_biquadD(st, D, X, 1, Y, 1, 4);
        vDSP_biquad_DestroySetupD(st);

        double seq0 = (-a1) * y1_init;
        double seq1 = (-a1) * seq0;
        double seq2 = (-a1) * seq1;
        double seq3 = (-a1) * seq2;

        double p2 = (-a1) * (-a1);
        double p3 = p2 * (-a1);
        double p4 = p3 * (-a1);
        double la1 = p2 * y1_init;
        double la2 = p3 * y1_init;
        double la3 = p4 * y1_init;

        printf("\nPure IIR lookahead test:\n");
        printf("  Y[0]=0x%016llx seq0=0x%016llx\n", (unsigned long long)dbits(Y[0]), (unsigned long long)dbits(seq0));
        printf("  Y[1]=0x%016llx seq1=0x%016llx la1=0x%016llx\n", (unsigned long long)dbits(Y[1]), (unsigned long long)dbits(seq1), (unsigned long long)dbits(la1));
        printf("  Y[2]=0x%016llx seq2=0x%016llx la2=0x%016llx\n", (unsigned long long)dbits(Y[2]), (unsigned long long)dbits(seq2), (unsigned long long)dbits(la2));
        printf("  Y[3]=0x%016llx seq3=0x%016llx la3=0x%016llx\n", (unsigned long long)dbits(Y[3]), (unsigned long long)dbits(seq3), (unsigned long long)dbits(la3));
    }

    // 3. Check 3-term cancellation for Y[0] in N=4 across all 5 DF-I terms!
    printf("\nN=4 Y[0] 3-term cancellation (returns 1 iff (i,j) cancel before k):\n");
    const char *names[5] = {"b0*x0", "b1*x1", "b2*x2", "-a1*y1", "-a2*y2"};
    double L = ldexp(1.0, 60);
    for (int i = 0; i < 5; i++) {
        for (int j = i + 1; j < 5; j++) {
            printf("  (%s, %s) before: ", names[i], names[j]);
            for (int k = 0; k < 5; k++) {
                if (k == i || k == j) continue;
                double vals[5] = {0,0,0,0,0};
                vals[i] = L; vals[j] = -L; vals[k] = 1.0;
                double c[5] = {0}, D[4] = {0}, X[4] = {0}, Y[4] = {0};
                c[0] = (vals[0] != 0) ? 1.0 : 0.0; X[0] = vals[0];
                c[1] = (vals[1] != 0) ? 1.0 : 0.0; D[1] = vals[1];
                c[2] = (vals[2] != 0) ? 1.0 : 0.0; D[0] = vals[2];
                c[3] = (vals[3] != 0) ? -1.0 : 0.0; D[3] = vals[3];
                c[4] = (vals[4] != 0) ? -1.0 : 0.0; D[2] = vals[4];
                vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
                vDSP_biquadD(st, D, X, 1, Y, 1, 4);
                vDSP_biquad_DestroySetupD(st);
                if (Y[0] == 1.0) printf("%s ", names[k]);
            }
            printf("\n");
        }
    }

    // 4. Check FMA pairs for Y[0] in N=4 across all 5 DF-I terms!
    printf("\nN=4 Y[0] FMA pairs:\n");
    double fa = 1.0 + ldexp(1.0, -27);
    double fb = 1.0 + ldexp(1.0, -26);
    double tiny = ldexp(1.0, -55);
    uint64_t ref_fma = dbits(fma(fa, fb, tiny));
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            if (i == j) continue;
            double ca[5] = {0}, va[5] = {0};
            ca[i] = (i >= 3) ? -1.0 : 1.0; va[i] = tiny;
            ca[j] = (j >= 3) ? -fa  : fa;  va[j] = fb;
            double c[5] = {ca[0], ca[1], ca[2], ca[3], ca[4]};
            double D[4] = {va[2], va[1], va[4], va[3]};
            double X[4] = {va[0], 0, 0, 0};
            double Y[4] = {0};
            vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
            vDSP_biquadD(st, D, X, 1, Y, 1, 4);
            vDSP_biquad_DestroySetupD(st);
            if (dbits(Y[0]) == ref_fma) {
                printf("  FMA: (%s) -> (%s)\n", names[i], names[j]);
            }
        }
    }

    return 0;
}
