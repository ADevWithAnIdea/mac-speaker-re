#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void dump_chains(int N, int P, int n, float *A, float *F, float *C) {
    float pv = 1.0f + ldexpf(1.0f, -23);
    float qv = 1.0f + ldexpf(1.0f, -22);
    // Build adjacency matrix adj[p1][p2] = 1 iff p2 is FMA'd after p1 in same accumulator (or after reduction)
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
    // Print Hasse diagram (immediate edges: p1 -> p2 where no intermediate p3 has p1->p3 and p3->p2)
    // And also print roots (indegree 0)
    printf("  N=%d P=%d n=%d:\n", N, P, n);
    int indeg[128] = {0};
    for (int p1 = 0; p1 < P; p1++)
        for (int p2 = 0; p2 < P; p2++)
            if (adj[p1][p2]) indeg[p2]++;

    printf("    roots (indeg=0):");
    for (int p = 0; p < P; p++) if (indeg[p] == 0) printf(" %d", p);
    printf("\n");

    // Print immediate successors for each node
    for (int p1 = 0; p1 < P; p1++) {
        int has_succ = 0;
        for (int p2 = 0; p2 < P; p2++) {
            if (!adj[p1][p2]) continue;
            int is_imm = 1;
            for (int p3 = 0; p3 < P; p3++) {
                if (adj[p1][p3] && adj[p3][p2]) { is_imm = 0; break; }
            }
            if (is_imm) {
                if (!has_succ) { printf("    %2d ->", p1); has_succ = 1; }
                printf(" %d", p2);
            }
        }
        if (has_succ) printf("\n");
    }
}

int main(void) {
    float *A = aligned_alloc(64, 4096 * sizeof(float));
    float *F = aligned_alloc(64, 4096 * sizeof(float));
    float *C = aligned_alloc(64, 4096 * sizeof(float));

    // Check P = 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 24 at N = 16
    int Ps[] = {4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 24};
    for (int i = 0; i < 12; i++) {
        int P = Ps[i];
        dump_chains(16, P, 0, A, F, C);
        if (P >= 7) {
            dump_chains(16, P, 4, A, F, C);
        }
    }

    free(A); free(F); free(C);
    return 0;
}
