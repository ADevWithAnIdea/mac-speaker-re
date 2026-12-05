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

static int64_t ulp_diff(double a, double b) {
    return (int64_t)dbits(a) - (int64_t)dbits(b);
}

int main(void) {
    // 1. Inspect Delay layout for M=1 and M=2 with simple coefficients and inputs
    printf("=== Delay layout probe (M=1) ===\n");
    {
        double coeffs[5] = { 0.5, 0.25, 0.125, -0.75, 0.25 };
        vDSP_biquad_SetupD setup = vDSP_biquad_CreateSetupD(coeffs, 1);
        double X[8] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
        double Y[8] = {0};
        double D[4] = {0, 0, 0, 0};
        for (int n = 1; n <= 4; n++) {
            memset(D, 0, sizeof(D));
            memset(Y, 0, sizeof(Y));
            vDSP_biquadD(setup, D, X, 1, Y, 1, (vDSP_Length)n);
            printf("N=%d: Y[%d]=%.12g | D = [%.12g, %.12g, %.12g, %.12g]\n",
                   n, n-1, Y[n-1], D[0], D[1], D[2], D[3]);
        }
        vDSP_biquad_DestroySetupD(setup);
    }

    printf("\n=== Delay layout probe (M=2) ===\n");
    {
        double coeffs[10] = {
            0.5, 0.25, 0.125, -0.75, 0.25,
            0.3, 0.2,  0.1,   -0.5,  0.125
        };
        vDSP_biquad_SetupD setup = vDSP_biquad_CreateSetupD(coeffs, 2);
        double X[8] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
        double Y[8] = {0};
        double D[6] = {0};
        vDSP_biquadD(setup, D, X, 1, Y, 1, 3);
        printf("N=3: Y=[%.10g, %.10g, %.10g]\n", Y[0], Y[1], Y[2]);
        printf("     D=[%.10g, %.10g, %.10g, %.10g, %.10g, %.10g]\n",
               D[0], D[1], D[2], D[3], D[4], D[5]);
        vDSP_biquad_DestroySetupD(setup);
    }

    // 2. Shift-invariance / block-size dependence probe for M = 1, 2, 3, 4, 5, 6
    printf("\n=== Chunking / Shift-invariance probe ===\n");
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    double X[128];
    for (int i = 0; i < 128; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        X[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
    }

    for (int M = 1; M <= 6; M++) {
        double coeffs[30];
        for (int s = 0; s < M; s++) {
            // Stable realistic biquad coeffs with irrational-looking mantissas
            double b0 = 0.06745527388907189 + s * 0.013;
            double b1 = 0.13491054777814378 - s * 0.007;
            double b2 = 0.06745527388907189 + s * 0.005;
            double a1 = -1.1429805025399011 + s * 0.05;
            double a2 = 0.41280159809618877 - s * 0.02;
            coeffs[5*s + 0] = b0;
            coeffs[5*s + 1] = b1;
            coeffs[5*s + 2] = b2;
            coeffs[5*s + 3] = a1;
            coeffs[5*s + 4] = a2;
        }
        vDSP_biquad_SetupD setup = vDSP_biquad_CreateSetupD(coeffs, (vDSP_Length)M);

        double Yfull[128], Dfull[14];
        memset(Dfull, 0, sizeof(Dfull));
        vDSP_biquadD(setup, Dfull, X, 1, Yfull, 1, 128);

        int chunks[] = {1, 2, 3, 4, 8, 16, 32};
        printf("M=%d: ", M);
        for (int ci = 0; ci < 7; ci++) {
            int ch = chunks[ci];
            double Ych[128], Dch[14];
            memset(Dch, 0, sizeof(Dch));
            for (int off = 0; off < 128; off += ch) {
                int len = (off + ch <= 128) ? ch : (128 - off);
                vDSP_biquadD(setup, Dch, X + off, 1, Ych + off, 1, (vDSP_Length)len);
            }
            int diffs = 0;
            int64_t maxu = 0;
            int first_diff = -1;
            for (int i = 0; i < 128; i++) {
                if (dbits(Yfull[i]) != dbits(Ych[i])) {
                    if (first_diff < 0) first_diff = i;
                    diffs++;
                    int64_t u = llabs(ulp_diff(Yfull[i], Ych[i]));
                    if (u > maxu) maxu = u;
                }
            }
            int ddiffs = 0;
            for (int i = 0; i < 2*M + 2; i++) {
                if (dbits(Dfull[i]) != dbits(Dch[i])) ddiffs++;
            }
            printf("ch=%d(d=%d,f=%d,u=%lld,Dd=%d) ", ch, diffs, first_diff, (long long)maxu, ddiffs);
        }
        printf("\n");

        // Also test non-unit stride vs ch=1
        double Xstr[256], Ystr[256], Dstr[14];
        memset(Dstr, 0, sizeof(Dstr));
        for (int i = 0; i < 128; i++) Xstr[2*i] = X[i];
        vDSP_biquadD(setup, Dstr, Xstr, 2, Ystr, 2, 128);
        int sdiffs = 0;
        for (int i = 0; i < 128; i++) {
            if (dbits(Yfull[i]) != dbits(Ystr[2*i])) sdiffs++;
        }
        printf("     strided(IX=2,IY=2) vs full: diffs=%d\n", sdiffs);

        vDSP_biquad_DestroySetupD(setup);
    }

    return 0;
}
