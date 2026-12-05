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
    uint64_t rng = 0x123456789abcdef0ULL;
    double A[512], F[256], C[256];
    for (int i = 0; i < 512; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        A[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
    }
    for (int i = 0; i < 256; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        F[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
    }

    int cstrides[][3] = {{-1,1,1}, {1,1,-1}, {2,1,1}, {1,2,1}, {1,1,2}, {2,-2,3}};
    for (int si = 0; si < 6; si++) {
        int IA = cstrides[si][0], IF = cstrides[si][1], IC = cstrides[si][2];
        const double *Ap = (IA > 0) ? A : (A + 400);
        const double *Fp = (IF > 0) ? F : (F + 200);
        double *Cp = (IC > 0) ? C : (C + 200);
        printf("Strides (%2d,%2d,%2d): P with dotprD diff = ", IA, IF, IC);
        for (int P = 1; P <= 35; P++) {
            vDSP_convD(Ap, IA, Fp, IF, Cp, IC, 12, (vDSP_Length)P);
            int d = 0;
            for (int n = 0; n < 12; n++) {
                double ref = 0;
                vDSP_dotprD(Ap + (ptrdiff_t)n * IA, IA, Fp, IF, &ref, (vDSP_Length)P);
                if (dbits(Cp[(ptrdiff_t)n * IC]) != dbits(ref)) d++;
            }
            if (d) printf("P=%d(%d) ", P, d);
        }
        printf("\n");
    }

    // Check what strided convD does for P=1, 2, 3, 4!
    printf("\nCheck P=2, 3 on strided (2,-2,3):\n");
    for (int P = 2; P <= 3; P++) {
        const double *Ap = A, *Fp = F + 200;
        double *Cp = C;
        vDSP_convD(Ap, 2, Fp, -2, Cp, 3, 12, (vDSP_Length)P);
        int m_p2_rev = 0, m_p3_fwd = 0, m_p3_rev = 0;
        for (int n = 0; n < 12; n++) {
            const double *a = Ap + (ptrdiff_t)n * 2;
            double got = Cp[(ptrdiff_t)n * 3];
            if (P == 2) {
                double c = fma(a[0], Fp[0], a[2] * Fp[-2]);
                if (dbits(got) != dbits(c)) m_p2_rev++;
            } else {
                double c1 = fma(a[4], Fp[-4], fma(a[2], Fp[-2], a[0] * Fp[0]));
                double c2 = fma(a[0], Fp[0], fma(a[2], Fp[-2], a[4] * Fp[-4]));
                if (dbits(got) != dbits(c1)) m_p3_fwd++;
                if (dbits(got) != dbits(c2)) m_p3_rev++;
            }
        }
        if (P == 2) printf("  P=2 rev(1->0) mism = %d\n", m_p2_rev);
        if (P == 3) printf("  P=3 fwd(0->1->2) mism = %d, rev(2->1->0) mism = %d\n", m_p3_fwd, m_p3_rev);
    }
    return 0;
}
