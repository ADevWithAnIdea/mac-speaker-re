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

int main(void) {
    float *A = aligned_alloc(64, 16384 * sizeof(float));
    float *F = aligned_alloc(64, 16384 * sizeof(float));
    float *C = aligned_alloc(64, 16384 * sizeof(float));

    printf("=== 1. vDSP_dotpr negative-zero behavior (A[i]=-0.0f, B[i]=+0.0f) ===\n");
    for (int i = 0; i < 128; i++) { A[i] = -0.0f; F[i] = 0.0f; }
    for (int N = 0; N <= 40; N++) {
        float out = 1.0f;
        vDSP_dotpr(A, 1, F, 1, &out, N);
        printf("N=%2d:%s ", N, (f2u(out) == 0x80000000u) ? "-0" : "+0");
        if ((N + 1) % 8 == 0) printf("\n");
    }
    printf("\n");

    printf("\n=== 2. vDSP_conv negative-zero behavior (A[i]=-0.0f, F[i]=+0.0f) ===\n");
    int testNs[] = {1, 4, 16};
    for (int ni = 0; ni < 3; ni++) {
        int N = testNs[ni];
        printf("N=%2d: ", N);
        for (int P = 0; P <= 20; P++) {
            for (int i = 0; i < N; i++) C[i] = 1.0f;
            vDSP_conv(A, 1, F, 1, C, 1, N, P);
            printf("P%d:%s ", P, (f2u(C[0]) == 0x80000000u) ? "-0" : "+0");
        }
        printf("\n");
    }

    // Check which tap initializes with mul vs fma(0) in conv_block16 (P=4..16), block4, block1!
    printf("\n=== 3. vDSP_conv neg-zero per-accumulator check (only 1 tap has +0.0f, rest -0.0f) ===\n");
    // If acc starts with mul (not fma(+0.0f)), then ALL taps in that acc being -0.0f gives -0.0f.
    // Wait: (-0.0f) + (-0.0f) = -0.0f, while (-0.0f) + (+0.0f) = +0.0f!
    // So if ALL taps are (-0.0f * +0.0f = -0.0f), the final result is -0.0f IFF EVERY accumulator initialized with mul (not +0.0f)!
    // Check C[0..15] for P=4, 8, 12, 16:
    for (int pi = 0; pi < 5; pi++) {
        int Ps[] = {1, 2, 3, 4, 8};
        int P = Ps[pi];
        for (int i = 0; i < 64; i++) { A[i] = -0.0f; F[i] = 0.0f; }
        vDSP_conv(A, 1, F, 1, C, 1, 16, P);
        printf("N=16 P=%d: ", P);
        for (int n = 0; n < 16; n++) printf("%s", (f2u(C[n]) == 0x80000000u) ? "-" : "+");
        printf("\n");
    }

    printf("\n=== 4. Check vDSP_dotpr(-1, -1) vs (+1, +1) where those 2 diffs came from ===\n");
    srand(1234);
    for (int i = 0; i < 2048; i++) {
        A[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        F[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }
    for (int N = 1; N <= 128; N++) {
        float r1 = 0, r2 = 0;
        vDSP_dotpr(A + N - 1, -1, F + N - 1, -1, &r1, N);
        vDSP_dotpr(A, 1, F, 1, &r2, N);
        if (f2u(r1) != f2u(r2)) {
            printf("  dotpr(-1,-1) != dotpr(1,1) at N=%d: mm=%08x pp=%08x\n", N, f2u(r1), f2u(r2));
        }
    }

    printf("\n=== 5. Check vDSP_dotpr(-1, 1) DAG for N=4, 8, 12, 16, 32, 36, 40, 64 ===\n");
    float pv = 1.0f + ldexpf(1.0f, -23);
    float qv = 1.0f + ldexpf(1.0f, -22);
    int dNs[] = {4, 5, 7, 8, 12, 16, 32, 36, 40, 64};
    for (int ni = 0; ni < 10; ni++) {
        int N = dNs[ni];
        printf("dotpr(-1,1) N=%2d: i=0 ->", N);
        for (int j = 1; j < N; j++) {
            memset(A, 0, 256 * sizeof(float));
            memset(F, 0, 256 * sizeof(float));
            // logical index k reads A[(N-1-k)] and F[k]
            A[N - 1 - 0] = -1.0f; F[0] = qv;
            A[N - 1 - j] = pv;    F[j] = pv;
            float out = 0;
            vDSP_dotpr(A + N - 1, -1, F, 1, &out, N);
            if (out != 0.0f) printf(" %d", j);
        }
        printf(" | i=1 ->");
        for (int j = 0; j < N; j++) {
            if (j == 1) continue;
            memset(A, 0, 256 * sizeof(float));
            memset(F, 0, 256 * sizeof(float));
            A[N - 1 - 1] = -1.0f; F[1] = qv;
            A[N - 1 - j] = pv;    F[j] = pv;
            float out = 0;
            vDSP_dotpr(A + N - 1, -1, F, 1, &out, N);
            if (out != 0.0f) printf(" %d", j);
        }
        printf("\n");
    }

    printf("\n=== 6. Check vDSP_conv non-unit strides ===\n");
    int stride_cases[][3] = {
        {2, 1, 1}, {1, 2, 1}, {1, 1, 2}, {2, -1, 1}, {1, -2, 1}, {-1, 1, 1}, {1, 1, -1}, {-1, -1, -1}
    };
    for (int sc = 0; sc < 8; sc++) {
        int IA = stride_cases[sc][0], IF = stride_cases[sc][1], IC = stride_cases[sc][2];
        int N = 32, P = 24;
        float *Ap = A + 4096, *Fp = F + 4096, *Cp = C + 4096;
        vDSP_conv(Ap, IA, Fp, IF, Cp, IC, N, P);
        // Compare against packed unit-stride conv and against scalar FMA
        float A_pack[128], F_pack[64], C_unit[64];
        for (int i = 0; i < N + P; i++) A_pack[i] = Ap[i * IA];
        for (int p = 0; p < P; p++) F_pack[p] = Fp[p * IF];
        vDSP_conv(A_pack, 1, F_pack, 1, C_unit, 1, N, P);
        int diff_unit = 0, diff_scalar = 0;
        for (int n = 0; n < N; n++) {
            float got = Cp[n * IC];
            if (f2u(got) != f2u(C_unit[n])) diff_unit++;
            float sf = 0.0f;
            for (int p = 0; p < P; p++) sf = fmaf(Ap[(n + p) * IA], Fp[p * IF], sf);
            if (f2u(got) != f2u(sf)) diff_scalar++;
        }
        printf("conv(%+d,%+d,%+d) N=32 P=24: diff_vs_unit=%d, diff_vs_scalar=%d\n",
               IA, IF, IC, diff_unit, diff_scalar);
    }

    free(A); free(F); free(C);
    return 0;
}
