#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void dump_dag(int N, int P, int n, float *A, float *F, float *C) {
    float pv = 1.0f + ldexpf(1.0f, -23);
    float qv = 1.0f + ldexpf(1.0f, -22);
    static uint8_t adj[128][128];
    memset(adj, 0, sizeof(adj));
    for (int p1 = 0; p1 < P; p1++) {
        for (int p2 = 0; p2 < P; p2++) {
            if (p1 == p2) continue;
            memset(A, 0, (N + P) * sizeof(float));
            memset(F, 0, P * sizeof(float));
            A[n + p1] = -1.0f; F[p1] = qv;
            A[n + p2] = pv;    F[p2] = pv;
            vDSP_conv(A, 1, F, 1, C, 1, N, P);
            if (C[n] != 0.0f) adj[p1][p2] = 1;
        }
    }
    int indeg[128] = {0};
    for (int p1 = 0; p1 < P; p1++)
        for (int p2 = 0; p2 < P; p2++)
            if (adj[p1][p2]) indeg[p2]++;

    printf("N=%2d P=%2d n=%2d: roots=", N, P, n);
    for (int p = 0; p < P; p++) if (indeg[p] == 0) printf("%d ", p);
    printf("\n");
    for (int p1 = 0; p1 < P; p1++) {
        int has = 0;
        for (int p2 = 0; p2 < P; p2++) {
            if (!adj[p1][p2]) continue;
            int imm = 1;
            for (int p3 = 0; p3 < P; p3++)
                if (adj[p1][p3] && adj[p3][p2]) { imm = 0; break; }
            if (imm) {
                if (!has) { printf("    %2d ->", p1); has = 1; }
                printf(" %d", p2);
            }
        }
        if (has) printf("\n");
    }
}

int main(void) {
    float *A = aligned_alloc(64, 32768 * sizeof(float));
    float *F = aligned_alloc(64, 8192 * sizeof(float));
    float *C = aligned_alloc(64, 32768 * sizeof(float));

    printf("=== 1. N=4 DAG for P=6, 7, 10, 11, 13, 14, 15, 32, 33 ===\n");
    int Ps[] = {6, 7, 10, 11, 13, 14, 15, 32, 33};
    for (int i = 0; i < 9; i++) {
        dump_dag(4, Ps[i], 0, A, F, C);
    }

    printf("\n=== 2. Check N=4 reduction order for P=5, 6, 7, 10, 11 ===\n");
    // For P=6: if 4->v[0], 5->v[1] vs 0->4->5, we'll see directly in DAG above!
    // Also check if N=8 has its own kernel or is just 2 x (N=4)
    srand(123);
    for (int i = 0; i < 4096; i++) { A[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f; F[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f; }
    int n8_diffs = 0;
    for (int P = 1; P <= 64; P++) {
        float c8[8], c4a[4], c4b[4];
        vDSP_conv(A, 1, F, 1, c8, 1, 8, P);
        vDSP_conv(A, 1, F, 1, c4a, 1, 4, P);
        vDSP_conv(A + 4, 1, F, 1, c4b, 1, 4, P);
        if (memcmp(c8, c4a, 16) != 0 || memcmp(c8 + 4, c4b, 16) != 0) {
            printf("  N=8 != 2x(N=4) at P=%d\n", P);
            n8_diffs++;
        }
    }
    printf("N=8 vs 2x(N=4) diffs (P=1..64): %d\n", n8_diffs);

    int n12_diffs = 0;
    for (int P = 1; P <= 64; P++) {
        float c12[12], c4[4];
        vDSP_conv(A, 1, F, 1, c12, 1, 12, P);
        for (int b = 0; b < 3; b++) {
            vDSP_conv(A + 4 * b, 1, F, 1, c4, 1, 4, P);
            if (memcmp(c12 + 4 * b, c4, 16) != 0) n12_diffs++;
        }
    }
    printf("N=12 vs 3x(N=4) diffs (P=1..64): %d\n", n12_diffs);

    int n15_diffs = 0;
    for (int P = 1; P <= 64; P++) {
        float c15[15], c4[4], c1;
        vDSP_conv(A, 1, F, 1, c15, 1, 15, P);
        for (int b = 0; b < 3; b++) {
            vDSP_conv(A + 4 * b, 1, F, 1, c4, 1, 4, P);
            if (memcmp(c15 + 4 * b, c4, 16) != 0) n15_diffs++;
        }
        for (int k = 12; k < 15; k++) {
            vDSP_conv(A + k, 1, F, 1, &c1, 1, 1, P);
            if (memcmp(c15 + k, &c1, 4) != 0) n15_diffs++;
        }
    }
    printf("N=15 vs 3x(N=4)+3x(N=1) diffs (P=1..64): %d\n", n15_diffs);

    free(A); free(F); free(C);
    return 0;
}
