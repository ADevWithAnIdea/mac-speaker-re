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

static double scalar_step(const double c[5], double x0, double x1, double x2, double y1, double y2) {
    double y = c[1] * x1;
    y = fma(c[0], x0, y);
    y = fma(c[2], x2, y);
    y = fma(-c[3], y1, y);
    y = fma(-c[4], y2, y);
    return y;
}

int main(void) {
    // 1. Test our scalar_step formula on N=1,2,3 across 1000 random trials!
    uint64_t rng = 0xabcdef0123456789ULL;
    int scalar_mism = 0;
    for (int t = 0; t < 1000; t++) {
        double c[5], X[4], Dref[4], Dgot[4], Yref[4], Ygot[4];
        for (int k = 0; k < 5; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            c[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        for (int k = 0; k < 4; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            X[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            Dref[k] = Dgot[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        int N = (t % 3) + 1;
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        vDSP_biquadD(st, Dref, X, 1, Yref, 1, (vDSP_Length)N);
        vDSP_biquad_DestroySetupD(st);
        for (int i = 0; i < N; i++) {
            double y = scalar_step(c, X[i], Dgot[1], Dgot[0], Dgot[3], Dgot[2]);
            Ygot[i] = y;
            Dgot[0] = Dgot[1]; Dgot[1] = X[i];
            Dgot[2] = Dgot[3]; Dgot[3] = y;
        }
        for (int i = 0; i < N; i++) if (dbits(Yref[i]) != dbits(Ygot[i])) scalar_mism++;
        for (int i = 0; i < 4; i++) if (dbits(Dref[i]) != dbits(Dgot[i])) scalar_mism++;
    }
    printf("Scalar N=1..3 mismatches across 1000 random trials: %d\n", scalar_mism);

    // 2. For N=4, check across 100 random trials which of Y[0], Y[1], Y[2], Y[3] differ from scalar!
    int diff_cnt[4] = {0, 0, 0, 0};
    for (int t = 0; t < 100; t++) {
        double c[5], X[4], Dref[4], Dgot[4], Yref[4], Ygot[4];
        for (int k = 0; k < 5; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            c[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        for (int k = 0; k < 4; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            X[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            Dref[k] = Dgot[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        vDSP_biquadD(st, Dref, X, 1, Yref, 1, 4);
        vDSP_biquad_DestroySetupD(st);
        for (int i = 0; i < 4; i++) {
            double y = scalar_step(c, X[i], Dgot[1], Dgot[0], Dgot[3], Dgot[2]);
            Ygot[i] = y;
            Dgot[0] = Dgot[1]; Dgot[1] = X[i];
            Dgot[2] = Dgot[3]; Dgot[3] = y;
            if (dbits(Yref[i]) != dbits(Ygot[i])) diff_cnt[i]++;
        }
    }
    printf("N=4 diff counts vs scalar (100 trials): Y[0]=%d Y[1]=%d Y[2]=%d Y[3]=%d\n",
           diff_cnt[0], diff_cnt[1], diff_cnt[2], diff_cnt[3]);

    // 3. Test with a1 = 0, a2 = 0 (pure FIR!) for N=4 to separate FIR vs IIR!
    int fir_diff[4] = {0, 0, 0, 0};
    for (int t = 0; t < 100; t++) {
        double c[5], X[4], Dref[4], Dgot[4], Yref[4], Ygot[4];
        for (int k = 0; k < 3; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            c[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        c[3] = 0.0; c[4] = 0.0;
        for (int k = 0; k < 4; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            X[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            Dref[k] = Dgot[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        vDSP_biquadD(st, Dref, X, 1, Yref, 1, 4);
        vDSP_biquad_DestroySetupD(st);
        for (int i = 0; i < 4; i++) {
            double y = scalar_step(c, X[i], Dgot[1], Dgot[0], Dgot[3], Dgot[2]);
            Ygot[i] = y;
            Dgot[0] = Dgot[1]; Dgot[1] = X[i];
            Dgot[2] = Dgot[3]; Dgot[3] = y;
            if (dbits(Yref[i]) != dbits(Ygot[i])) fir_diff[i]++;
        }
    }
    printf("N=4 pure FIR (a1=a2=0) diff counts vs scalar: Y[0]=%d Y[1]=%d Y[2]=%d Y[3]=%d\n",
           fir_diff[0], fir_diff[1], fir_diff[2], fir_diff[3]);

    // 4. Test pure IIR (b0=1, b1=0, b2=0) with zero X and non-zero y2, y1!
    // Check if Y[0..3] match scalar or use lookahead powers of (-a1, -a2)!
    {
        double c[5] = { 1.0, 0.0, 0.0, -1.1429805025399011, 0.41280159809618877 };
        double X[4] = { 0.1234567890123456, -0.2345678901234567, 0.3456789012345678, -0.4567890123456789 };
        double Dref[4] = { 0, 0, 0.7777777777777777, -0.3333333333333333 };
        double Dgot[4]; memcpy(Dgot, Dref, sizeof(Dref));
        double Yref[4], Ygot[4];
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        vDSP_biquadD(st, Dref, X, 1, Yref, 1, 4);
        vDSP_biquad_DestroySetupD(st);
        for (int i = 0; i < 4; i++) {
            double y = scalar_step(c, X[i], Dgot[1], Dgot[0], Dgot[3], Dgot[2]);
            Ygot[i] = y;
            Dgot[0] = Dgot[1]; Dgot[1] = X[i];
            Dgot[2] = Dgot[3]; Dgot[3] = y;
            printf("Pure IIR i=%d: ref=0x%016llx scalar=0x%016llx ulp=%lld\n",
                   i, (unsigned long long)dbits(Yref[i]), (unsigned long long)dbits(Ygot[i]),
                   (long long)((int64_t)dbits(Yref[i]) - (int64_t)dbits(Ygot[i])));
        }
    }

    // 5. Probe pure FIR (a1=a2=0) FMA/cancellation order for Y[0], Y[1], Y[2], Y[3]!
    printf("\nPure FIR N=4 FMA pairs for each output k=0..3 (terms: 0=b0*x[k], 1=b1*x[k-1], 2=b2*x[k-2]):\n");
    double fa = 1.0 + ldexp(1.0, -27);
    double fb = 1.0 + ldexp(1.0, -26);
    double tiny = ldexp(1.0, -55);
    uint64_t ref_fma = dbits(fma(fa, fb, tiny));
    for (int k = 0; k < 4; k++) {
        printf("  Y[%d]: ", k);
        for (int t1 = 0; t1 < 3; t1++) {
            for (int t2 = 0; t2 < 3; t2++) {
                if (t1 == t2) continue;
                double c[5] = {0, 0, 0, 0, 0};
                double X[6] = {0, 0, 0, 0, 0, 0}; // X[0]=x[-2], X[1]=x[-1], X[2+k]=x[k]
                c[t1] = 1.0; X[2 + k - t1] = tiny;
                c[t2] = fa;  X[2 + k - t2] = fb;
                double D[4] = {X[0], X[1], 0, 0};
                double Y[4] = {0};
                vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
                vDSP_biquadD(st, D, X + 2, 1, Y, 1, 4);
                vDSP_biquad_DestroySetupD(st);
                if (dbits(Y[k]) == ref_fma) printf("(b%d->b%d) ", t1, t2);
            }
        }
        printf("\n");
    }

    return 0;
}
