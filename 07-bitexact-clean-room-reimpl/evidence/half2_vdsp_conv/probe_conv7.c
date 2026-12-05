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

    srand(999);
    for (int i = 0; i < 16384; i++) A[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    for (int i = 0; i < 4096; i++) F[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;

    printf("=== 1. Check which N in 1..15 match N=1, N=4, N=8, N=12 for P=12 and P=24 ===\n");
    for (int pi = 0; pi < 2; pi++) {
        int P = (pi == 0) ? 12 : 24;
        float c_ref[16][16];
        for (int N = 1; N <= 15; N++) {
            vDSP_conv(A, 1, F, 1, c_ref[N], 1, N, P);
        }
        printf("P=%d: C[0] groups by N=1..15:\n  ", P);
        for (int N = 1; N <= 15; N++) {
            // Find smallest M <= N with same C[0]
            int g = N;
            for (int M = 1; M < N; M++) {
                if (f2u(c_ref[M][0]) == f2u(c_ref[N][0])) { g = M; break; }
            }
            printf("N=%d->g%d ", N, g);
        }
        printf("\n");
        // For N=15, check each output n=0..14 against N=1, N=4, N=8 at A+n!
        printf("P=%d, N=15: each output n=0..14 matches (1=N1, 4=N4[n%%4], 8=N8[n%%8], .=other):\n  ", P);
        for (int n = 0; n < 15; n++) {
            float c1, c4[4], c8[8];
            vDSP_conv(A + n, 1, F, 1, &c1, 1, 1, P);
            vDSP_conv(A + (n & ~3), 1, F, 1, c4, 1, 4, P);
            vDSP_conv(A + (n & ~7), 1, F, 1, c8, 1, 8, P);
            char ch = '.';
            if (f2u(c_ref[15][n]) == f2u(c1)) ch = '1';
            else if (f2u(c_ref[15][n]) == f2u(c4[n & 3])) ch = '4';
            else if (f2u(c_ref[15][n]) == f2u(c8[n & 7])) ch = '8';
            printf("n%d:%c ", n, ch);
        }
        printf("\n");
    }

    printf("\n=== 2. Dump DAG for N=4 (n=0..3) at P=4, 5, 8, 9, 12, 16, 20, 24 ===\n");
    int Ps[] = {4, 5, 8, 9, 12, 16, 20, 24};
    for (int i = 0; i < 8; i++) {
        dump_dag(4, Ps[i], 0, A, F, C);
    }

    printf("\n=== 3. Check if N=4 outputs n=0,1,2,3 have identical DAG for P=12 ===\n");
    for (int n = 1; n < 4; n++) {
        dump_dag(4, 12, n, A, F, C);
    }

    printf("\n=== 4. Check N=4 reduction order for P=4, 8, 12, 16 ===\n");
    float M = 16777216.0f, s = 0.25f;
    int rPs[] = {4, 8, 12, 16};
    for (int i = 0; i < 4; i++) {
        int P = rPs[i];
        printf("N=4 P=%2d cancels-first pairs among roots (0..%d):", P, (P < 8 ? 3 : 7));
        int lim = (P < 8 ? 4 : 8);
        for (int a = 0; a < lim; a++) {
            for (int b = a + 1; b < lim; b++) {
                int all_c = 1;
                for (int c = 0; c < lim; c++) {
                    if (c == a || c == b) continue;
                    memset(A, 0, (4 + P) * sizeof(float));
                    for (int k = 0; k < P; k++) F[k] = 1.0f;
                    A[a] = M; A[b] = -M; A[c] = s;
                    vDSP_conv(A, 1, F, 1, C, 1, 4, P);
                    if (C[0] != s) { all_c = 0; break; }
                }
                if (all_c) printf(" (%d,%d)", a, b);
            }
        }
        printf("\n");
    }

    printf("\n=== 5. Check N=1 P=8 second-level reduction order (0+4 vs 1+5 vs 2+6 vs 3+7) ===\n");
    {
        int P = 8;
        for (int b = 1; b < 8; b++) {
            int cnt = 0;
            for (int c = 1; c < 8; c++) {
                if (c == b) continue;
                memset(A, 0, P * sizeof(float));
                for (int k = 0; k < P; k++) F[k] = 1.0f;
                A[0] = M; A[b] = -M; A[c] = s;
                vDSP_conv(A, 1, F, 1, C, 1, 1, P);
                if (C[0] == s) cnt++;
            }
            if (cnt > 0) printf("  N=1 P=8 pair (0,%d) cancels before %d/6 others\n", b, cnt);
        }
    }

    free(A); free(F); free(C);
    return 0;
}
