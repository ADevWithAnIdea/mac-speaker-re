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

    // 1. P=0 test
    {
        double A[8] = {1,2,3,4,5,6,7,8}, F[8] = {1,2,3,4,5,6,7,8}, C[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
        vDSP_convD(A, 1, F, 1, C, 1, 4, 0);
        printf("P=0: C = [0x%016llx, 0x%016llx, 0x%016llx, 0x%016llx]\n",
               (unsigned long long)dbits(C[0]), (unsigned long long)dbits(C[1]),
               (unsigned long long)dbits(C[2]), (unsigned long long)dbits(C[3]));
    }

    // 2. Alignment sensitivity test (N=19, P=17)
    printf("\n=== Alignment sensitivity test (N=19, P=17) ===\n");
    {
        double A[128], F[128], C0[64], C1[64];
        for (int i = 0; i < 128; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            A[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            F[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        vDSP_convD(A, 1, F, 1, C0, 1, 19, 17);
        int adiffs = 0;
        for (int oa = 0; oa < 4; oa++) {
            for (int of = 0; of < 4; of++) {
                for (int oc = 0; oc < 4; oc++) {
                    double Ab[128], Fb[128];
                    memcpy(Ab + oa, A, 64 * sizeof(double));
                    memcpy(Fb + of, F, 64 * sizeof(double));
                    memset(C1, 0, sizeof(C1));
                    vDSP_convD(Ab + oa, 1, Fb + of, 1, C1 + oc, 1, 19, 17);
                    for (int n = 0; n < 19; n++) {
                        if (dbits(C0[n]) != dbits(C1[oc + n])) {
                            if (adiffs < 5) printf("  ALIGN DIFF oa=%d of=%d oc=%d n=%d\n", oa, of, oc, n);
                            adiffs++;
                        }
                    }
                }
            }
        }
        printf("Total alignment diffs: %d\n", adiffs);
    }

    // 3. IF == -1 vs IF == +1 with reversed taps
    printf("\n=== IF=-1 vs reversed IF=+1 ===\n");
    {
        double A[256], F[64], Frev[64], C1[128], C2[128];
        for (int i = 0; i < 256; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            A[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        int diffs = 0;
        for (int P = 1; P <= 50; P++) {
            for (int k = 0; k < P; k++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                F[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
                Frev[P - 1 - k] = F[k];
            }
            for (int N = 1; N <= 35; N++) {
                vDSP_convD(A, 1, F, 1, C1, 1, (vDSP_Length)N, (vDSP_Length)P);
                vDSP_convD(A, 1, Frev + P - 1, -1, C2, 1, (vDSP_Length)N, (vDSP_Length)P);
                for (int n = 0; n < N; n++) if (dbits(C1[n]) != dbits(C2[n])) diffs++;
            }
        }
        printf("IF=-1 vs reversed IF=+1 diffs (P=1..50, N=1..35): %d\n", diffs);
    }

    // 4. Stride dispatch: check which (IA, IF, IC) match vDSP_dotprD!
    printf("\n=== Stride dispatch vs vDSP_dotprD (N=19, P=17) ===\n");
    {
        double A[512], F[256], C[256];
        for (int i = 0; i < 512; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            A[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        for (int i = 0; i < 256; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            F[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        int combos[][3] = {
            {1,1,1}, {1,-1,1}, {-1,1,1}, {-1,-1,1},
            {1,1,-1}, {1,-1,-1}, {2,1,1}, {1,2,1}, {1,1,2}, {2,-1,2}, {2,2,2}
        };
        for (int ci = 0; ci < 11; ci++) {
            int IA = combos[ci][0], IF = combos[ci][1], IC = combos[ci][2];
            const double *Ap = (IA > 0) ? A : (A + 400);
            const double *Fp = (IF > 0) ? F : (F + 200);
            double *Cp = (IC > 0) ? C : (C + 200);
            vDSP_convD(Ap, IA, Fp, IF, Cp, IC, 19, 17);
            int diffs = 0;
            for (int n = 0; n < 19; n++) {
                double d = 0;
                vDSP_dotprD(Ap + (ptrdiff_t)n * IA, IA, Fp, IF, &d, 17);
                if (dbits(Cp[(ptrdiff_t)n * IC]) != dbits(d)) diffs++;
            }
            printf("  (IA=%2d, IF=%2d, IC=%2d): diffs vs dotprD = %d / 19\n", IA, IF, IC, diffs);
        }
    }

    // 5. Output-blocking structure (IA=1, IF=1, IC=1):
    // Give periodic input A[k] = val[k] (wait: if we want IDENTICAL window for every n, use constant-or-per-n test?
    // No! To compare lane n1 vs lane n2 on the EXACT same window, just shift A by 1 and compare C[n] for n=0..N-1
    // against a reference call where that exact window is at lane 0 of N=1, N=2, N=4, N=8, N=16!)
    printf("\n=== Output blocking & lane equivalence (IA=1, IF=1, IC=1) ===\n");
    {
        double W[64], F[64];
        for (int i = 0; i < 64; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            W[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            F[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        int Ps[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 49};
        for (int pi = 0; pi < 13; pi++) {
            int P = Ps[pi];
            // For each N in {1..19}, evaluate lane n on exact window W[0..P-1] by placing W at A + n!
            printf("P=%2d:\n", P);
            int testNs[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17};
            // Collect unique signatures
            uint64_t sigs[32]; int nsigs = 0;
            for (int ni = 0; ni < 14; ni++) {
                int N = testNs[ni];
                printf("  N=%2d: ", N);
                for (int lane = 0; lane < N; lane++) {
                    double A[256] = {0}, C[64] = {0};
                    for (int k = 0; k < P; k++) A[lane + k] = W[k];
                    vDSP_convD(A, 1, F, 1, C, 1, (vDSP_Length)N, (vDSP_Length)P);
                    uint64_t b = dbits(C[lane]);
                    int id = -1;
                    for (int s = 0; s < nsigs; s++) if (sigs[s] == b) { id = s; break; }
                    if (id < 0) { id = nsigs; sigs[nsigs++] = b; }
                    printf("%c", 'A' + id);
                }
                printf("\n");
            }
        }
    }

    return 0;
}
