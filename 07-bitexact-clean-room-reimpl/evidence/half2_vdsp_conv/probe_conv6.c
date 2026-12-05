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

static void dump_tail_dag(int N, int P, int n, float *A, float *F, float *C) {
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
    float *A = aligned_alloc(64, 16384 * sizeof(float));
    float *F = aligned_alloc(64, 8192 * sizeof(float));
    float *C = aligned_alloc(64, 16384 * sizeof(float));

    printf("=== 1. Check if N=1..15 depends on N (i.e. does C[0] depend on N in 1..15?) ===\n");
    srand(777);
    for (int i = 0; i < 4096; i++) { A[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f; F[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f; }
    for (int P = 1; P <= 48; P++) {
        float c0_N1;
        vDSP_conv(A, 1, F, 1, &c0_N1, 1, 1, P);
        int diffs = 0;
        for (int N = 2; N <= 15; N++) {
            vDSP_conv(A, 1, F, 1, C, 1, N, P);
            if (f2u(C[0]) != f2u(c0_N1)) diffs++;
        }
        if (diffs > 0) printf("  P=%2d: C[0] differs for some N in 2..15 (%d diffs)\n", P, diffs);
    }

    printf("\n=== 2. Dump DAG for N=1, P=4, 5, 7, 8, 9, 12, 15, 16, 32, 33 ===\n");
    int Ps[] = {4, 5, 7, 8, 9, 12, 15, 16, 32, 33};
    for (int i = 0; i < 10; i++) {
        dump_tail_dag(1, Ps[i], 0, A, F, C);
    }

    printf("\n=== 3. Check reduction order for N=1, P=4, 8, 12, 16, 32 ===\n");
    float M = 16777216.0f, s = 0.25f;
    for (int ni = 0; ni < 2; ni++) {
        int P = (ni == 0) ? 4 : 8;
        printf("N=1 P=%d pairs (a,b) that cancel before ALL other c:\n", P);
        for (int a = 0; a < P; a++) {
            for (int b = a + 1; b < P; b++) {
                int all_c = 1;
                for (int c = 0; c < P; c++) {
                    if (c == a || c == b) continue;
                    memset(A, 0, P * sizeof(float));
                    for (int k = 0; k < P; k++) F[k] = 1.0f;
                    A[a] = M; A[b] = -M; A[c] = s;
                    vDSP_conv(A, 1, F, 1, C, 1, 1, P);
                    if (C[0] != s) { all_c = 0; break; }
                }
                if (all_c) printf("  (%d, %d)", a, b);
            }
        }
        printf("\n");
    }

    printf("\n=== 4. Check N=1..15: does C[n] for N=15 match N=1 at A+n? ===\n");
    for (int P = 4; P <= 48; P += 4) {
        vDSP_conv(A, 1, F, 1, C, 1, 15, P);
        int diffs = 0;
        for (int n = 0; n < 15; n++) {
            float c1;
            vDSP_conv(A + n, 1, F, 1, &c1, 1, 1, P);
            if (f2u(C[n]) != f2u(c1)) diffs++;
        }
        if (diffs > 0) printf("  P=%2d: N=15 vs 15x(N=1) diffs = %d\n", P, diffs);
    }

    printf("\n=== 5. Check N=17..31 tail (n >= 16) vs N=1 at A+n ===\n");
    int tdiffs = 0;
    for (int P = 1; P <= 64; P++) {
        for (int N = 17; N <= 31; N++) {
            vDSP_conv(A, 1, F, 1, C, 1, N, P);
            for (int n = 16; n < N; n++) {
                float c1;
                vDSP_conv(A + n, 1, F, 1, &c1, 1, 1, P);
                if (f2u(C[n]) != f2u(c1)) tdiffs++;
            }
        }
    }
    printf("Total tail (N=17..31, P=1..64) diffs vs (N=1 at A+n): %d\n", tdiffs);

    free(A); free(F); free(C);
    return 0;
}
