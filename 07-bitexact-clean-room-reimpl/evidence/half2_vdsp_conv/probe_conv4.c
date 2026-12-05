#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void dump_chains_compact(int N, int P, int n, float *A, float *F, float *C) {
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

    printf("N=%2d P=%2d n=%2d chains:\n", N, P, n);
    // Trace each chain starting from roots (indeg == 0)
    int visited[128] = {0};
    for (int r = 0; r < P; r++) {
        if (indeg[r] != 0) continue;
        printf("  chain[%d]: %d", r, r);
        visited[r] = 1;
        int cur = r;
        while (1) {
            int next = -1;
            int cnt = 0;
            for (int p2 = 0; p2 < P; p2++) {
                if (!adj[cur][p2]) continue;
                int is_imm = 1;
                for (int p3 = 0; p3 < P; p3++) {
                    if (adj[cur][p3] && adj[p3][p2]) { is_imm = 0; break; }
                }
                if (is_imm) { next = p2; cnt++; }
            }
            if (cnt == 1) {
                printf(" -> %d", next);
                visited[next] = 1;
                cur = next;
            } else if (cnt > 1) {
                printf(" -> (branch %d)", cnt);
                break;
            } else {
                break;
            }
        }
        printf("\n");
    }
    // Check if any reduction merges happened (any node with >1 immediate predecessor)
    for (int p2 = 0; p2 < P; p2++) {
        int preds[32], np = 0;
        for (int p1 = 0; p1 < P; p1++) {
            if (!adj[p1][p2]) continue;
            int is_imm = 1;
            for (int p3 = 0; p3 < P; p3++) {
                if (adj[p1][p3] && adj[p3][p2]) { is_imm = 0; break; }
            }
            if (is_imm && np < 32) preds[np++] = p1;
        }
        if (np > 1) {
            printf("  MERGE at %d from:", p2);
            for (int i = 0; i < np; i++) printf(" %d", preds[i]);
            printf("\n");
        }
    }
}

int main(void) {
    float *A = aligned_alloc(64, 4096 * sizeof(float));
    float *F = aligned_alloc(64, 4096 * sizeof(float));
    float *C = aligned_alloc(64, 4096 * sizeof(float));

    printf("=== 1. Chains for P=16, 20, 24, 32, 40, 48, 49, 64 at N=16 ===\n");
    int Ps[] = {16, 20, 24, 32, 40, 48, 49, 64};
    for (int i = 0; i < 8; i++) {
        dump_chains_compact(16, Ps[i], 0, A, F, C);
        dump_chains_compact(16, Ps[i], 4, A, F, C);
    }

    printf("\n=== 2. Check reduction order of the 3 chains (a0, a1, a2) for N=16, P=4, 8, 12, 16, 24, 48 ===\n");
    float M = 16777216.0f;
    float s = 0.25f;
    int redPs[] = {4, 5, 8, 12, 16, 24, 48, 49};
    for (int i = 0; i < 8; i++) {
        int P = redPs[i];
        int N = 16;
        // Roots are (0, 1, 3) for P=4..7, and (0, 1, 2) for P>=8!
        int r0 = 0, r1 = 1, r2 = (P < 8) ? 3 : 2;
        int roots[3] = {r0, r1, r2};
        for (int ni = 0; ni < 2; ni++) {
            int n = (ni == 0) ? 0 : 4;
            printf("P=%2d n=%d (roots %d,%d,%d): cancels-first pair =", P, n, r0, r1, r2);
            for (int a = 0; a < 3; a++) {
                for (int b = a + 1; b < 3; b++) {
                    int c = 3 - a - b;
                    memset(A, 0, (N + P) * sizeof(float));
                    memset(F, 0, P * sizeof(float));
                    A[n + roots[a]] = M;  F[roots[a]] = 1.0f;
                    A[n + roots[b]] = -M; F[roots[b]] = 1.0f;
                    A[n + roots[c]] = s;  F[roots[c]] = 1.0f;
                    vDSP_conv(A, 1, F, 1, C, 1, N, P);
                    if (C[n] == s) printf(" (%d,%d)", roots[a], roots[b]);
                }
            }
            printf("\n");
        }
    }

    free(A); free(F); free(C);
    return 0;
}
