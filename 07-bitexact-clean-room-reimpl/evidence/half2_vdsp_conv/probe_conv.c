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

static uint32_t rng_state = 0xDEADBEEFu;
static float randf(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return ((float)(int32_t)rng_state) * (1.0f / 2147483648.0f);
}

int main(void) {
    float *A = aligned_alloc(64, 8192 * sizeof(float));
    float *F = aligned_alloc(64, 8192 * sizeof(float));
    float *C = aligned_alloc(64, 8192 * sizeof(float));

    // Quick check on dotpr (-1, -1) and (-1, 1)
    printf("=== Quick dotpr neg-stride check ===\n");
    for (int i = 0; i < 1024; i++) { A[i] = randf(); F[i] = randf(); }
    int d_mm = 0;
    for (int N = 1; N <= 128; N++) {
        float r1 = 0, r2 = 0;
        vDSP_dotpr(A + N - 1, -1, F + N - 1, -1, &r1, N);
        vDSP_dotpr(A, 1, F, 1, &r2, N);
        if (f2u(r1) != f2u(r2)) d_mm++;
    }
    printf("dotpr(-1,-1) vs reversed dotpr(+1,+1) diffs (N=1..128): %d\n", d_mm);

    printf("\n=== 1. Compare vDSP_conv vs sequential FMA (0..P-1), reverse FMA (P-1..0), and vDSP_dotpr ===\n");
    int Ps[] = {1, 2, 3, 4, 5, 7, 8, 12, 16, 24, 32, 48, 49, 64, 65, 96, 128};
    int Ns[] = {1, 4, 8, 15, 16, 17, 32, 64, 512};
    for (int fi = 0; fi < 2; fi++) {
        int IF = (fi == 0) ? 1 : -1;
        printf("\n--- IF = %+d ---\n", IF);
        printf("P\\N  |");
        for (int ni = 0; ni < 9; ni++) printf(" %4d", Ns[ni]);
        printf("\n");
        for (int pi = 0; pi < 17; pi++) {
            int P = Ps[pi];
            printf("P=%3d|", P);
            for (int ni = 0; ni < 9; ni++) {
                int N = Ns[ni];
                const float *Fptr = (IF == 1) ? F : (F + P - 1);
                vDSP_conv(A, 1, Fptr, IF, C, 1, N, P);
                int match_fwd = 1, match_rev = 1, match_dot = 1;
                for (int n = 0; n < N; n++) {
                    float sf = 0.0f, sr = 0.0f, sd = 0.0f;
                    for (int p = 0; p < P; p++) sf = fmaf(A[n + p], Fptr[p * IF], sf);
                    for (int p = P - 1; p >= 0; p--) sr = fmaf(A[n + p], Fptr[p * IF], sr);
                    vDSP_dotpr(A + n, 1, Fptr, IF, &sd, P);
                    if (f2u(C[n]) != f2u(sf)) match_fwd = 0;
                    if (f2u(C[n]) != f2u(sr)) match_rev = 0;
                    if (f2u(C[n]) != f2u(sd)) match_dot = 0;
                }
                char tag = '.';
                if (match_fwd) tag = 'F';
                else if (match_rev) tag = 'R';
                else if (match_dot) tag = 'D';
                printf("    %c", tag);
            }
            printf("\n");
        }
    }

    printf("\n=== 2. Inspect exact per-output ULP diff pattern vs fwd-FMA & dotpr for P=24, N=64, IF=+1/-1 ===\n");
    for (int fi = 0; fi < 2; fi++) {
        int IF = (fi == 0) ? 1 : -1;
        int P = 24, N = 64;
        const float *Fptr = (IF == 1) ? F : (F + P - 1);
        vDSP_conv(A, 1, Fptr, IF, C, 1, N, P);
        printf("P=%d N=%d IF=%+d match(F=fwd, R=rev, D=dot, .=other):\n  ", P, N, IF);
        for (int n = 0; n < N; n++) {
            float sf = 0.0f, sr = 0.0f, sd = 0.0f;
            for (int p = 0; p < P; p++) sf = fmaf(A[n + p], Fptr[p * IF], sf);
            for (int p = P - 1; p >= 0; p--) sr = fmaf(A[n + p], Fptr[p * IF], sr);
            vDSP_dotpr(A + n, 1, Fptr, IF, &sd, P);
            char ch = '.';
            if (f2u(C[n]) == f2u(sf)) ch = 'F';
            else if (f2u(C[n]) == f2u(sr)) ch = 'R';
            else if (f2u(C[n]) == f2u(sd)) ch = 'D';
            putchar(ch);
            if ((n + 1) % 16 == 0) putchar(' ');
        }
        printf("\n");
    }

    printf("\n=== 3. Per-output FMA tap-ordering probe for P=24, N=35, IF=+1 and IF=-1 ===\n");
    float pv = 1.0f + ldexpf(1.0f, -23);
    float qv = 1.0f + ldexpf(1.0f, -22);
    for (int fi = 0; fi < 2; fi++) {
        int IF = (fi == 0) ? 1 : -1;
        int P = 24, N = 35;
        printf("--- P=%d, N=%d, IF=%+d ---\n", P, N, IF);
        int test_ns[] = {0, 1, 3, 4, 8, 12, 15, 16, 31, 32, 33, 34};
        for (int ti = 0; ti < 12; ti++) {
            int n = test_ns[ti];
            printf("  n=%2d (p=0 ->):", n);
            for (int p2 = 1; p2 < P; p2++) {
                memset(A, 0, (N + P) * sizeof(float));
                memset(F, 0, P * sizeof(float));
                float *Fptr = (IF == 1) ? F : (F + P - 1);
                A[n + 0] = -1.0f;  Fptr[0 * IF] = qv;
                A[n + p2] = pv;    Fptr[p2 * IF] = pv;
                vDSP_conv(A, 1, Fptr, IF, C, 1, N, P);
                if (C[n] != 0.0f) printf(" %d", p2);
            }
            printf("  | (p=1 ->):");
            for (int p2 = 0; p2 < P; p2++) {
                if (p2 == 1) continue;
                memset(A, 0, (N + P) * sizeof(float));
                memset(F, 0, P * sizeof(float));
                float *Fptr = (IF == 1) ? F : (F + P - 1);
                A[n + 1] = -1.0f;  Fptr[1 * IF] = qv;
                A[n + p2] = pv;    Fptr[p2 * IF] = pv;
                vDSP_conv(A, 1, Fptr, IF, C, 1, N, P);
                if (C[n] != 0.0f) printf(" %d", p2);
            }
            printf("\n");
        }
    }

    free(A); free(F); free(C);
    return 0;
}
