#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static uint32_t rng_state = 0x13579BDFu;
static float randf(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return ((float)(int32_t)rng_state) * (1.0f / 2147483648.0f);
}

int main(void) {
    float *A = aligned_alloc(64, 8192 * sizeof(float));
    float *F = aligned_alloc(64, 8192 * sizeof(float));
    float *Frev = aligned_alloc(64, 8192 * sizeof(float));
    float *C1 = aligned_alloc(64, 8192 * sizeof(float));
    float *C2 = aligned_alloc(64, 8192 * sizeof(float));

    printf("=== 1. Check IF=-1 vs reversed F with IF=+1 ===\n");
    for (int i = 0; i < 2048; i++) { A[i] = randf(); F[i] = randf(); }
    int Ps[] = {1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 17, 24, 32, 48, 49, 64, 128};
    int Ns[] = {1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 256, 512};
    int total_rev_diffs = 0;
    for (int pi = 0; pi < 17; pi++) {
        int P = Ps[pi];
        for (int p = 0; p < P; p++) Frev[p] = F[P - 1 - p];
        int p_diffs = 0;
        for (int ni = 0; ni < 15; ni++) {
            int N = Ns[ni];
            vDSP_conv(A, 1, F + P - 1, -1, C1, 1, N, P);
            vDSP_conv(A, 1, Frev, 1, C2, 1, N, P);
            for (int n = 0; n < N; n++) {
                if (f2u(C1[n]) != f2u(C2[n])) { p_diffs++; total_rev_diffs++; }
            }
        }
        if (p_diffs > 0) printf("  P=%3d: diffs between IF=-1 and Frev(IF=+1): %d\n", P, p_diffs);
    }
    printf("Total IF=-1 vs Frev(IF=+1) diffs: %d\n", total_rev_diffs);

    printf("\n=== 2. Check alignment dependence for P=24, N=64, IF=+1 ===\n");
    {
        int P = 24, N = 64;
        vDSP_conv(A, 1, F, 1, C1, 1, N, P);
        float *At = aligned_alloc(64, 4096 * sizeof(float));
        float *Ft = aligned_alloc(64, 4096 * sizeof(float));
        float *Ct = aligned_alloc(64, 4096 * sizeof(float));
        int adiffs = 0;
        for (int oa = 0; oa < 16; oa++) {
            for (int of = 0; of < 16; of += 4) {
                for (int oc = 0; oc < 16; oc += 4) {
                    memcpy(At + oa, A, (N + P) * sizeof(float));
                    memcpy(Ft + of, F, P * sizeof(float));
                    vDSP_conv(At + oa, 1, Ft + of, 1, Ct + oc, 1, N, P);
                    if (memcmp(C1, Ct + oc, N * sizeof(float)) != 0) adiffs++;
                }
            }
        }
        printf("Alignment diffs (P=24, N=64, IF=+1): %d\n", adiffs);
        free(At); free(Ft); free(Ct);
    }

    printf("\n=== 3. Check ALL n=0..15 for P=4, 8, 12, 16, 24 with N=16, IF=+1 ===\n");
    float pv = 1.0f + ldexpf(1.0f, -23);
    float qv = 1.0f + ldexpf(1.0f, -22);
    int probePs[] = {4, 5, 6, 8, 12, 16, 24};
    for (int pi = 0; pi < 7; pi++) {
        int P = probePs[pi];
        int N = 16;
        printf("\n--- N=%d, P=%d ---\n", N, P);
        // First check which n in 0..15 have distinct (p1 -> p2) adjacency matrices!
        for (int n = 0; n < N; n++) {
            // Print p=0 -> list, and check exact float bit value returned!
            printf("  n=%2d: p0->", n);
            for (int p2 = 1; p2 < P; p2++) {
                memset(A, 0, (N + P) * sizeof(float));
                memset(F, 0, P * sizeof(float));
                A[n + 0] = -1.0f; F[0] = qv;
                A[n + p2] = pv;   F[p2] = pv;
                vDSP_conv(A, 1, F, 1, C1, 1, N, P);
                if (C1[n] != 0.0f) {
                    printf(" %d", p2);
                    if (f2u(C1[n]) != f2u(ldexpf(1.0f, -46))) {
                        printf("(val=%08x!)", f2u(C1[n]));
                    }
                }
            }
            printf(" | p1->");
            for (int p2 = 0; p2 < P; p2++) {
                if (p2 == 1) continue;
                memset(A, 0, (N + P) * sizeof(float));
                memset(F, 0, P * sizeof(float));
                A[n + 1] = -1.0f; F[1] = qv;
                A[n + p2] = pv;   F[p2] = pv;
                vDSP_conv(A, 1, F, 1, C1, 1, N, P);
                if (C1[n] != 0.0f) printf(" %d", p2);
            }
            printf("\n");
        }
    }

    free(A); free(F); free(Frev); free(C1); free(C2);
    return 0;
}
