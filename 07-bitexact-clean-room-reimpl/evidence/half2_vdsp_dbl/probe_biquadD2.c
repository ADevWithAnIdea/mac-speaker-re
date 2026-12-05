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

// Probe scalar N=1 exact order of terms in:
// y = b0*x0 + b1*x1 + b2*x2 - a1*y1 - a2*y2
// Using cancellation probes & FMA probes!
static void probe_scalar_df1(void) {
    printf("=== Scalar N=1 DF-I Order & FMA Probe ===\n");
    // 5 terms: t0 = b0*x0, t1 = b1*x1, t2 = b2*x2, t3 = -a1*y1, t4 = -a2*y2
    // Wait: check if a1, a2 are negated in setup or subtracted via fnms / fma(-a1, ...).
    // Test 1: 3-term cancellation among the 5 terms!
    // Put +L on term i, -L on term j, +1 on term k, 0 on others.
    // Result is 1.0 iff (i,j) cancel before k is added, OR (i,k) doesn't swamp k?
    // Wait: if L = 2^60, L + 1 == L, so:
    //   (+L + -L) + 1 = 1.0
    //   (+L + 1) + -L = 0.0
    const char *names[5] = {"b0*x0", "b1*x1", "b2*x2", "-a1*y1", "-a2*y2"};
    double L = ldexp(1.0, 60);

    printf("3-term cancellation (returns 1 iff (i,j) cancel before k enters):\n");
    for (int i = 0; i < 5; i++) {
        for (int j = i + 1; j < 5; j++) {
            int ok_for_k[5] = {0};
            for (int k = 0; k < 5; k++) {
                if (k == i || k == j) continue;
                double c[5] = {0, 0, 0, 0, 0};
                double D[4] = {0, 0, 0, 0}; // x2, x1, y2, y1
                double x0 = 0.0;
                // Set magnitudes: coeffs = 1 (or -1 for a1,a2 to make -a*y = +val)
                double vals[5] = {0, 0, 0, 0, 0};
                vals[i] = L;
                vals[j] = -L;
                vals[k] = 1.0;
                // Map vals[0..4] to (b0*x0, b1*x1, b2*x2, -a1*y1, -a2*y2)
                c[0] = (vals[0] != 0) ? 1.0 : 0.0; x0   = vals[0];
                c[1] = (vals[1] != 0) ? 1.0 : 0.0; D[1] = vals[1];
                c[2] = (vals[2] != 0) ? 1.0 : 0.0; D[0] = vals[2];
                c[3] = (vals[3] != 0) ? -1.0 : 0.0; D[3] = vals[3];
                c[4] = (vals[4] != 0) ? -1.0 : 0.0; D[2] = vals[4];
                vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
                double y = 0.0;
                vDSP_biquadD(st, D, &x0, 1, &y, 1, 1);
                vDSP_biquad_DestroySetupD(st);
                ok_for_k[k] = (y == 1.0);
            }
            printf("  pair (%s, %s): cancels before k=", names[i], names[j]);
            for (int k = 0; k < 5; k++) if (k != i && k != j && ok_for_k[k]) printf("%s ", names[k]);
            printf("\n");
        }
    }

    // Test 2: FMA detection for each pair (i, j) where term j is FMA'd onto term i!
    // Use a = 1 + 2^-26, b = 1 + 2^-26 -> a*b = 1 + 2^-25 + 2^-52 (exact half-ulp of 1+2^-25 is 2^-53! Wait: ulp(1) = 2^-52, half-ulp = 2^-53).
    // Let a = 1 + 2^-27, b = 1 + 2^-26 -> a*b = 1 + 3*2^-27 + 2^-53 (exact half-ulp! tie-to-even -> rounds down to 1 + 3*2^-27).
    // If acc = 2^-55 (from term i):
    //   fma(a, b, acc) rounds UP (+1 ULP)
    //   (a * b) + acc stays (+0 ULP)
    printf("\nFMA pair detection (term i -> FMA(term j)):\n");
    double fa = 1.0 + ldexp(1.0, -27);
    double fb = 1.0 + ldexp(1.0, -26);
    double tiny = ldexp(1.0, -55);
    uint64_t ref_fma = dbits(fma(fa, fb, tiny));
    uint64_t ref_mul = dbits((fa * fb) + tiny);
    printf("ref_mul=0x%016llx ref_fma=0x%016llx\n", (unsigned long long)ref_mul, (unsigned long long)ref_fma);
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            if (i == j) continue;
            double c[5] = {0, 0, 0, 0, 0};
            double D[4] = {0, 0, 0, 0};
            double x0 = 0.0;
            // Set term i = tiny (coeff=1, val=tiny), term j = fa * fb (coeff=fa, val=fb)
            double ca[5] = {0,0,0,0,0}, va[5] = {0,0,0,0,0};
            ca[i] = (i >= 3) ? -1.0 : 1.0; va[i] = tiny;
            ca[j] = (j >= 3) ? -fa  : fa;  va[j] = fb;
            c[0] = ca[0]; x0   = va[0];
            c[1] = ca[1]; D[1] = va[1];
            c[2] = ca[2]; D[0] = va[2];
            c[3] = ca[3]; D[3] = va[3];
            c[4] = ca[4]; D[2] = va[4];
            vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
            double y = 0.0;
            vDSP_biquadD(st, D, &x0, 1, &y, 1, 1);
            vDSP_biquad_DestroySetupD(st);
            if (dbits(y) == ref_fma) {
                printf("  FMA: (%s) -> (%s)\n", names[i], names[j]);
            }
        }
    }
}

// Probe N=4 block: check if Y[0..3] depends on non-zero Delay, check impulse response,
// check if M=2 processes section-by-section or sample-by-sample, and check N=1..12!
static void probe_block4(void) {
    printf("\n=== N=4 Block Structure Probe ===\n");
    double coeffs[5] = { 0.06745527388907189, 0.13491054777814378, 0.06745527388907189,
                         -1.1429805025399011, 0.41280159809618877 };
    vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(coeffs, 1);

    uint64_t rng = 0x123456789abcdefULL;
    double X[16], D0[4];
    for (int i = 0; i < 16; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        X[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
    }
    for (int i = 0; i < 4; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        D0[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
    }

    // Compare N=1 repeated 4 times vs N=4 directly, WITH non-zero D0
    double Y1[4], Y4[4], D1[4], D4[4];
    memcpy(D1, D0, sizeof(D0));
    memcpy(D4, D0, sizeof(D0));
    for (int i = 0; i < 4; i++) {
        vDSP_biquadD(st, D1, X + i, 1, Y1 + i, 1, 1);
    }
    vDSP_biquadD(st, D4, X, 1, Y4, 1, 4);
    for (int i = 0; i < 4; i++) {
        printf("  i=%d: Y1=0x%016llx Y4=0x%016llx ulp=%lld\n",
               i, (unsigned long long)dbits(Y1[i]), (unsigned long long)dbits(Y4[i]),
               (long long)((int64_t)dbits(Y4[i]) - (int64_t)dbits(Y1[i])));
    }

    // Check which of N=1,2,3,4,5,6,7,8 differ from ch=1 at index 0,1,2,3
    printf("\nCheck N=1..8 vs ch=1 (with non-zero D0):\n");
    for (int N = 1; N <= 8; N++) {
        double Yn[8], Dn[4], Yc[8], Dc[4];
        memcpy(Dn, D0, sizeof(D0));
        memcpy(Dc, D0, sizeof(D0));
        vDSP_biquadD(st, Dn, X, 1, Yn, 1, (vDSP_Length)N);
        for (int i = 0; i < N; i++) vDSP_biquadD(st, Dc, X + i, 1, Yc + i, 1, 1);
        printf("  N=%d diffs at: ", N);
        for (int i = 0; i < N; i++) if (dbits(Yn[i]) != dbits(Yc[i])) printf("%d ", i);
        printf("\n");
    }

    // Check if M=2 is section-by-section (running M=1 sec0 then M=1 sec1 matches M=2!)
    printf("\nCheck M=2 == cascade of two M=1 calls (N=16, non-zero D):\n");
    double c2[10] = {
        0.06745527388907189, 0.13491054777814378, 0.06745527388907189, -1.1429805025399011, 0.41280159809618877,
        0.09123456789012345, 0.18246913578024690, 0.09123456789012345, -0.9876543210987654, 0.34567890123456789
    };
    vDSP_biquad_SetupD st2 = vDSP_biquad_CreateSetupD(c2, 2);
    vDSP_biquad_SetupD s0  = vDSP_biquad_CreateSetupD(c2, 1);
    vDSP_biquad_SetupD s1  = vDSP_biquad_CreateSetupD(c2 + 5, 1);
    double D2[6] = {0.11, -0.22, 0.33, -0.44, 0.55, -0.66};
    double Da[4] = {0.11, -0.22, 0.33, -0.44};
    double Db[4] = {0.33, -0.44, 0.55, -0.66};
    double Y2[16], Ymid[16], Ycas[16];
    vDSP_biquadD(st2, D2, X, 1, Y2, 1, 16);
    vDSP_biquadD(s0, Da, X, 1, Ymid, 1, 16);
    vDSP_biquadD(s1, Db, Ymid, 1, Ycas, 1, 16);
    int dcnt = 0;
    for (int i = 0; i < 16; i++) if (dbits(Y2[i]) != dbits(Ycas[i])) dcnt++;
    printf("  M=2 vs two M=1 diffs: %d\n", dcnt);

    // Check IX=1, IY=2 and IX=2, IY=1 vs ch=1
    double X2[32], Y2s[32], Ds[4];
    for (int i = 0; i < 16; i++) X2[2*i] = X[i];
    memcpy(Ds, D0, sizeof(D0));
    vDSP_biquadD(st, Ds, X, 1, Y2s, 2, 16);
    double Yc16[16], Dc16[4];
    memcpy(Dc16, D0, sizeof(D0));
    for (int i = 0; i < 16; i++) vDSP_biquadD(st, Dc16, X + i, 1, Yc16 + i, 1, 1);
    int d_iy2 = 0, d_ix2 = 0;
    for (int i = 0; i < 16; i++) if (dbits(Y2s[2*i]) != dbits(Yc16[i])) d_iy2++;
    memcpy(Ds, D0, sizeof(D0));
    vDSP_biquadD(st, Ds, X2, 2, Y2s, 1, 16);
    for (int i = 0; i < 16; i++) if (dbits(Y2s[i]) != dbits(Yc16[i])) d_ix2++;
    printf("  (IX=1,IY=2) vs scalar: %d diffs; (IX=2,IY=1) vs scalar: %d diffs\n", d_iy2, d_ix2);

    vDSP_biquad_DestroySetupD(st);
    vDSP_biquad_DestroySetupD(st2);
    vDSP_biquad_DestroySetupD(s0);
    vDSP_biquad_DestroySetupD(s1);
}

int main(void) {
    probe_scalar_df1();
    probe_block4();
    return 0;
}
