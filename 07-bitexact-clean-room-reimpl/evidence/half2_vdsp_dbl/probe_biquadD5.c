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
    // 1. Check N=6 == (N=4) + (N=2), and N=8 == (N=4) + (N=4), and N=12 == 3*(N=4)
    double c[5] = { 0.06745527388907189, 0.13491054777814378, 0.06745527388907189,
                   -1.1429805025399011, 0.41280159809618877 };
    vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
    double X[16], Y1[16], Y2[16];
    for (int i = 0; i < 16; i++) X[i] = sin((double)i * 1.234567 + 0.5);

    double D1[4] = {0.1, -0.2, 0.3, -0.4}, D2[4] = {0.1, -0.2, 0.3, -0.4};
    vDSP_biquadD(st, D1, X, 1, Y1, 1, 6);
    vDSP_biquadD(st, D2, X, 1, Y2, 1, 4);
    vDSP_biquadD(st, D2, X + 4, 1, Y2 + 4, 1, 2);
    int d6 = 0;
    for (int i = 0; i < 6; i++) if (dbits(Y1[i]) != dbits(Y2[i])) d6++;
    printf("N=6 vs (N=4 + N=2): diffs=%d\n", d6);

    // 2. Test whether Y[2], Y[3] in N=4 are computed from Y[0], Y[1] or directly from y[-2], y[-1]!
    // How? Recall Pure IIR test: a1 = -(1 + 2^-27), a2 = 0, X = 0, y[-1] = 1 + 2^-26, y[-2] = 0.
    // Let's also check what Y[0..3] are for y[-1] = 1.0 (exact power of 2!) -> reveals exact stored coeffs!
    {
        double a1 = -(1.0 + ldexp(1.0, -27));
        double a2 = 0.25 + ldexp(1.0, -30);
        double cc[5] = { 1.0, 0.0, 0.0, a1, a2 };
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cc, 1);
        double Xz[4] = {0, 0, 0, 0};

        // Impulse on y[-1] = 1
        double Dy1[4] = {0, 0, 0, 1.0}, Yy1[4] = {0};
        vDSP_biquadD(s, Dy1, Xz, 1, Yy1, 1, 4);

        // Impulse on y[-2] = 1
        double Dy2[4] = {0, 0, 1.0, 0}, Yy2[4] = {0};
        vDSP_biquadD(s, Dy2, Xz, 1, Yy2, 1, 4);

        // Impulse on x[0] = 1
        double X0[4] = {1.0, 0, 0, 0}, D0[4] = {0}, Yx0[4] = {0};
        vDSP_biquadD(s, D0, X0, 1, Yx0, 1, 4);

        // Impulse on x[1] = 1
        double X1[4] = {0, 1.0, 0, 0}, Yx1[4] = {0};
        memset(D0, 0, sizeof(D0));
        vDSP_biquadD(s, D0, X1, 1, Yx1, 1, 4);

        // Impulse on x[2] = 1
        double X2[4] = {0, 0, 1.0, 0}, Yx2[4] = {0};
        memset(D0, 0, sizeof(D0));
        vDSP_biquadD(s, D0, X2, 1, Yx2, 1, 4);

        // Compare Yy1 with exact powers / recurrences
        double m1 = -a1, m2 = -a2;
        double c1_0 = m1;
        double c1_1_fma = fma(m1, m1, m2);
        double c1_1_mul = m1 * m1 + m2;
        double c1_2_seq = fma(m1, c1_1_fma, m2 * m1);
        double c1_2_seq2 = m1 * c1_1_fma + m2 * m1;

        printf("\nImpulse on y[-1] = 1 (a1=-(1+2^-27), a2=0.25+2^-30):\n");
        printf("  Yy1[0] = 0x%016llx (m1=0x%016llx)\n", (unsigned long long)dbits(Yy1[0]), (unsigned long long)dbits(c1_0));
        printf("  Yy1[1] = 0x%016llx (fma=0x%016llx, mul=0x%016llx)\n",
               (unsigned long long)dbits(Yy1[1]), (unsigned long long)dbits(c1_1_fma), (unsigned long long)dbits(c1_1_mul));
        printf("  Yy1[2] = 0x%016llx (seq_fma=0x%016llx, seq_mul=0x%016llx)\n",
               (unsigned long long)dbits(Yy1[2]), (unsigned long long)dbits(c1_2_seq), (unsigned long long)dbits(c1_2_seq2));
        printf("  Yy1[3] = 0x%016llx\n", (unsigned long long)dbits(Yy1[3]));

        printf("Impulse on y[-2] = 1:\n");
        for (int k = 0; k < 4; k++) printf("  Yy2[%d] = 0x%016llx (%.17g)\n", k, (unsigned long long)dbits(Yy2[k]), Yy2[k]);

        printf("Impulse on x[0] = 1:\n");
        for (int k = 0; k < 4; k++) printf("  Yx0[%d] = 0x%016llx (%.17g)\n", k, (unsigned long long)dbits(Yx0[k]), Yx0[k]);

        printf("Impulse on x[1] = 1:\n");
        for (int k = 0; k < 4; k++) printf("  Yx1[%d] = 0x%016llx (%.17g)\n", k, (unsigned long long)dbits(Yx1[k]), Yx1[k]);

        printf("Impulse on x[2] = 1:\n");
        for (int k = 0; k < 4; k++) printf("  Yx2[%d] = 0x%016llx (%.17g)\n", k, (unsigned long long)dbits(Yx2[k]), Yx2[k]);

        // Also test a2 = 0 with y[-1] = 1.0 vs y[-1] = 1 + 2^-26!
        double cc0[5] = { 1.0, 0.0, 0.0, a1, 0.0 };
        vDSP_biquad_SetupD s0 = vDSP_biquad_CreateSetupD(cc0, 1);
        double Da[4] = {0, 0, 0, 1.0}, Ya[4] = {0};
        vDSP_biquadD(s0, Da, Xz, 1, Ya, 1, 4);
        printf("\na2=0, y[-1]=1.0:\n");
        for (int k = 0; k < 4; k++) printf("  Ya[%d] = 0x%016llx\n", k, (unsigned long long)dbits(Ya[k]));
        double Db[4] = {0, 0, 0, 1.0 + ldexp(1.0, -26)}, Yb[4] = {0};
        vDSP_biquadD(s0, Db, Xz, 1, Yb, 1, 4);
        printf("a2=0, y[-1]=1+2^-26:\n");
        for (int k = 0; k < 4; k++) {
            double p = Ya[k] * (1.0 + ldexp(1.0, -26));
            printf("  Yb[%d] = 0x%016llx (Ya[%d]*y1 = 0x%016llx)\n",
                   k, (unsigned long long)dbits(Yb[k]), k, (unsigned long long)dbits(p));
        }

        vDSP_biquad_DestroySetupD(s);
        vDSP_biquad_DestroySetupD(s0);
    }

    // 3. Test 2-input cancellation on Y[1], Y[2], Y[3] with pure IIR (b0=1, b1=b2=0)!
    // Inputs: x[0], x[1], x[2], x[3], y[-2], y[-1].
    // With a1 = -1.0, a2 = -1.0 (or a1 = -1, a2 = 0):
    // For a1 = -1, a2 = 0:
    //   y[0] = x[0] + y[-1]
    //   y[1] = x[1] + x[0] + y[-1]
    //   y[2] = x[2] + x[1] + x[0] + y[-1]
    //   y[3] = x[3] + x[2] + x[1] + x[0] + y[-1]
    // All coefficients are +1.0! So 3-term cancellation among {y[-1], x[0], x[1], x[2], x[3]}
    // reveals the EXACT tree for Y[1], Y[2], Y[3]!!
    printf("\n=== Pure IIR (b0=1, a1=-1, a2=0) 3-term cancellation for Y[1], Y[2], Y[3] ===\n");
    {
        double cc[5] = { 1.0, 0.0, 0.0, -1.0, 0.0 };
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cc, 1);
        double L = ldexp(1.0, 60);
        const char *tn[5] = {"y[-1]", "x[0]", "x[1]", "x[2]", "x[3]"};
        for (int outk = 1; outk <= 3; outk++) {
            int nterms = outk + 2; // y[-1], x[0]..x[outk]
            printf("Y[%d] (terms 0..%d):\n", outk, nterms - 1);
            for (int i = 0; i < nterms; i++) {
                for (int j = i + 1; j < nterms; j++) {
                    printf("  (%s, %s) before: ", tn[i], tn[j]);
                    for (int k = 0; k < nterms; k++) {
                        if (k == i || k == j) continue;
                        double v[5] = {0};
                        v[i] = L; v[j] = -L; v[k] = 1.0;
                        double D[4] = {0, 0, 0, v[0]};
                        double X[4] = {v[1], v[2], v[3], v[4]};
                        double Y[4] = {0};
                        vDSP_biquadD(s, D, X, 1, Y, 1, 4);
                        if (Y[outk] == 1.0) printf("%s ", tn[k]);
                    }
                    printf("\n");
                }
            }
        }
        vDSP_biquad_DestroySetupD(s);
    }

    vDSP_biquad_DestroySetupD(st);
    return 0;
}
