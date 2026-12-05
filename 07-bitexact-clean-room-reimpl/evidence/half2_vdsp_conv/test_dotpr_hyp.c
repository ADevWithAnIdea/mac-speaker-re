#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static float cr_dotpr_unit(const float *A, const float *B, size_t N) {
    if (N == 0) return 0.0f;
    if (N < 4) {
        float s = 0.0f;
        for (size_t i = 0; i < N; i++) {
            s = fmaf(A[i], B[i], s);
        }
        return s;
    }

    size_t i = 0;
    float v[4];
    if (N >= 8) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (N >= 32) {
            float v0[4], v1[4], v2[4], v3[4], v4[4], v5[4], v6[4], v7[4];
            for (int k = 0; k < 4; k++) {
                v0[k] = A[0 + k] * B[0 + k];
                v1[k] = A[4 + k] * B[4 + k];
                v2[k] = A[8 + k] * B[8 + k];
                v3[k] = A[12 + k] * B[12 + k];
                v4[k] = A[16 + k] * B[16 + k];
                v5[k] = A[20 + k] * B[20 + k];
                v6[k] = A[24 + k] * B[24 + k];
                v7[k] = A[28 + k] * B[28 + k];
            }
            i = 32;
            for (; i + 32 <= N; i += 32) {
                for (int k = 0; k < 4; k++) {
                    v0[k] = fmaf(A[i + 0 + k], B[i + 0 + k], v0[k]);
                    v1[k] = fmaf(A[i + 4 + k], B[i + 4 + k], v1[k]);
                    v2[k] = fmaf(A[i + 8 + k], B[i + 8 + k], v2[k]);
                    v3[k] = fmaf(A[i + 12 + k], B[i + 12 + k], v3[k]);
                    v4[k] = fmaf(A[i + 16 + k], B[i + 16 + k], v4[k]);
                    v5[k] = fmaf(A[i + 20 + k], B[i + 20 + k], v5[k]);
                    v6[k] = fmaf(A[i + 24 + k], B[i + 24 + k], v6[k]);
                    v7[k] = fmaf(A[i + 28 + k], B[i + 28 + k], v7[k]);
                }
            }
            for (int k = 0; k < 4; k++) {
                float t01 = v0[k] + v1[k];
                float t23 = v2[k] + v3[k];
                float t45 = v4[k] + v5[k];
                float t67 = v6[k] + v7[k];
                acc0[k] = t23 + t45;
                acc1[k] = t01 + t67;
            }
        }
        for (; i + 8 <= N; i += 8) {
            for (int k = 0; k < 4; k++) {
                acc0[k] = fmaf(A[i + k], B[i + k], acc0[k]);
                acc1[k] = fmaf(A[i + 4 + k], B[i + 4 + k], acc1[k]);
            }
        }
        for (int k = 0; k < 4; k++) {
            v[k] = acc0[k] + acc1[k];
        }
        if (i + 4 <= N) {
            for (int k = 0; k < 4; k++) {
                v[k] = fmaf(A[i + k], B[i + k], v[k]);
            }
            i += 4;
        }
    } else {
        for (int k = 0; k < 4; k++) {
            v[k] = A[k] * B[k];
        }
        i = 4;
    }

    float d0 = v[0] + v[1];
    float d1 = v[2] + v[3];
    if (i + 2 <= N) {
        d0 = fmaf(A[i], B[i], d0);
        d1 = fmaf(A[i + 1], B[i + 1], d1);
        i += 2;
    }
    float s = d0 + d1;
    if (i < N) {
        s = fmaf(A[i], B[i], s);
    }
    return s;
}

static uint32_t rng_state = 0x12345678u;
static float randf(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return ((float)(int32_t)rng_state) * (1.0f / 2147483648.0f);
}

int main(void) {
    const int MAXN = 4096;
    float *A = aligned_alloc(64, MAXN * sizeof(float));
    float *B = aligned_alloc(64, MAXN * sizeof(float));
    for (int i = 0; i < MAXN; i++) {
        A[i] = randf();
        B[i] = randf();
    }

    int fails = 0;
    for (int N = 0; N <= MAXN; N++) {
        float ref = -999.0f;
        vDSP_dotpr(A, 1, B, 1, &ref, (vDSP_Length)N);
        float got = cr_dotpr_unit(A, B, (size_t)N);
        if (f2u(ref) != f2u(got)) {
            if (fails < 20) {
                printf("FAIL N=%d: ref=%08x (%.9g) got=%08x (%.9g)\n",
                       N, f2u(ref), ref, f2u(got), got);
            }
            fails++;
        }
    }
    printf("Random test N=0..%d: fails=%d\n", MAXN, fails);

    // Negative zero test
    int nz_fails = 0;
    for (int N = 1; N <= 100; N++) {
        for (int i = 0; i < N; i++) { A[i] = -0.0f; B[i] = 0.0f; }
        float ref = 1.0f;
        vDSP_dotpr(A, 1, B, 1, &ref, (vDSP_Length)N);
        float got = cr_dotpr_unit(A, B, (size_t)N);
        if (f2u(ref) != f2u(got)) {
            if (nz_fails < 10) printf("NZ FAIL N=%d: ref=%08x got=%08x\n", N, f2u(ref), f2u(got));
            nz_fails++;
        }
    }
    printf("Neg-zero test N=1..100: fails=%d\n", nz_fails);

    // Also test non-unit strides!
    printf("\n=== Probing non-unit strides IA, IB ===\n");
    for (int stride = 2; stride <= 4; stride++) {
        int s_fails = 0;
        for (int N = 1; N <= 128; N++) {
            float ref = 0.0f;
            vDSP_dotpr(A, stride, B, 1, &ref, (vDSP_Length)N);
            // compare with packed
            float Ap[128];
            for (int k = 0; k < N; k++) Ap[k] = A[k * stride];
            float got = cr_dotpr_unit(Ap, B, (size_t)N);
            if (f2u(ref) != f2u(got)) s_fails++;
        }
        printf("IA=%d, IB=1 vs unit-stride model (N=1..128): diffs=%d\n", stride, s_fails);
    }
    // Check negative stride IA=-1, IB=1
    {
        int s_fails = 0;
        for (int N = 1; N <= 128; N++) {
            float ref = 0.0f;
            vDSP_dotpr(A + N - 1, -1, B, 1, &ref, (vDSP_Length)N);
            float Ap[128];
            for (int k = 0; k < N; k++) Ap[k] = A[N - 1 - k];
            float got = cr_dotpr_unit(Ap, B, (size_t)N);
            if (f2u(ref) != f2u(got)) s_fails++;
        }
        printf("IA=-1, IB=1 vs unit-stride model (N=1..128): diffs=%d\n", s_fails);
    }

    free(A);
    free(B);
    return 0;
}
