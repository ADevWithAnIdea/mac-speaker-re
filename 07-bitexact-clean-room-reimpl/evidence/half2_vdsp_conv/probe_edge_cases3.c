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

static uint32_t rng_state = 0x55AA33CCu;
static float randf(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return ((float)(int32_t)rng_state) * (1.0f / 2147483648.0f);
}

static float dotpr_opp_sign(const float *A, ptrdiff_t IA, const float *B, ptrdiff_t IB, size_t N) {
    if (N == 0) return 0.0f;
    if (N < 4) {
        float s = 0.0f;
        for (size_t i = 0; i < N; i++) {
            s = fmaf(A[(ptrdiff_t)i * IA], B[(ptrdiff_t)i * IB], s);
        }
        return s;
    }
    size_t i = 0;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (N >= 32) {
        float v0[4] = {0}, v1[4] = {0}, v2[4] = {0}, v3[4] = {0};
        float v4[4] = {0}, v5[4] = {0}, v6[4] = {0}, v7[4] = {0};
        for (; i + 32 <= N; i += 32) {
            for (int k = 0; k < 4; k++) {
                v0[k] = fmaf(A[(ptrdiff_t)(i + 0 + k) * IA], B[(ptrdiff_t)(i + 0 + k) * IB], v0[k]);
                v1[k] = fmaf(A[(ptrdiff_t)(i + 4 + k) * IA], B[(ptrdiff_t)(i + 4 + k) * IB], v1[k]);
                v2[k] = fmaf(A[(ptrdiff_t)(i + 8 + k) * IA], B[(ptrdiff_t)(i + 8 + k) * IB], v2[k]);
                v3[k] = fmaf(A[(ptrdiff_t)(i + 12 + k) * IA], B[(ptrdiff_t)(i + 12 + k) * IB], v3[k]);
                v4[k] = fmaf(A[(ptrdiff_t)(i + 16 + k) * IA], B[(ptrdiff_t)(i + 16 + k) * IB], v4[k]);
                v5[k] = fmaf(A[(ptrdiff_t)(i + 20 + k) * IA], B[(ptrdiff_t)(i + 20 + k) * IB], v5[k]);
                v6[k] = fmaf(A[(ptrdiff_t)(i + 24 + k) * IA], B[(ptrdiff_t)(i + 24 + k) * IB], v6[k]);
                v7[k] = fmaf(A[(ptrdiff_t)(i + 28 + k) * IA], B[(ptrdiff_t)(i + 28 + k) * IB], v7[k]);
            }
        }
        for (int k = 0; k < 4; k++) {
            float t01 = v0[k] + v1[k];
            float t23 = v2[k] + v3[k];
            float t45 = v4[k] + v5[k];
            float t67 = v6[k] + v7[k];
            v[k] = (t01 + t23) + (t45 + t67);
        }
    }
    for (; i + 4 <= N; i += 4) {
        for (int k = 0; k < 4; k++) {
            v[k] = fmaf(A[(ptrdiff_t)(i + k) * IA], B[(ptrdiff_t)(i + k) * IB], v[k]);
        }
    }
    float d0 = v[0] + v[1];
    float d1 = v[2] + v[3];
    if (i + 2 <= N) {
        d0 = fmaf(A[(ptrdiff_t)i * IA], B[(ptrdiff_t)i * IB], d0);
        d1 = fmaf(A[(ptrdiff_t)(i + 1) * IA], B[(ptrdiff_t)(i + 1) * IB], d1);
        i += 2;
    }
    float s = d0 + d1;
    if (i < N) {
        s = fmaf(A[(ptrdiff_t)i * IA], B[(ptrdiff_t)i * IB], s);
    }
    return s;
}

int main(void) {
    float *A = aligned_alloc(64, 16384 * sizeof(float));
    float *B = aligned_alloc(64, 16384 * sizeof(float));
    float *C = aligned_alloc(64, 16384 * sizeof(float));
    for (int i = 0; i < 16384; i++) { A[i] = randf(); B[i] = randf(); }

    int f1 = 0, f2 = 0;
    for (int N = 0; N <= 512; N++) {
        float r1 = 0, r2 = 0;
        vDSP_dotpr(A + 4096, -1, B + 4096, 1, &r1, (vDSP_Length)N);
        float g1 = dotpr_opp_sign(A + 4096, -1, B + 4096, 1, (size_t)N);
        if (f2u(r1) != f2u(g1)) {
            if (f1 < 10) printf("FAIL (-1,+1) N=%d: ref=%08x got=%08x\n", N, f2u(r1), f2u(g1));
            f1++;
        }
        vDSP_dotpr(A + 4096, 1, B + 4096, -1, &r2, (vDSP_Length)N);
        float g2 = dotpr_opp_sign(A + 4096, 1, B + 4096, -1, (size_t)N);
        if (f2u(r2) != f2u(g2)) {
            if (f2 < 10) printf("FAIL (+1,-1) N=%d: ref=%08x got=%08x\n", N, f2u(r2), f2u(g2));
            f2++;
        }
    }
    printf("dotpr(-1,+1) fails (N=0..512): %d\n", f1);
    printf("dotpr(+1,-1) fails (N=0..512): %d\n", f2);

    // Check strided conv across P=1..64 (including P=32..64!)
    int stride_cases[][3] = {
        {2, 1, 1}, {1, 2, 1}, {1, 1, 2}, {2, -1, 1}, {1, -2, 1},
        {-1, 1, 1}, {1, 1, -1}, {-1, -1, -1}, {3, 2, 4}
    };
    for (int sc = 0; sc < 9; sc++) {
        int IA = stride_cases[sc][0], IF = stride_cases[sc][1], IC = stride_cases[sc][2];
        int diffs = 0;
        for (int P = 1; P <= 64; P++) {
            int N = 35;
            float *Ap = A + 4096, *Fp = B + 4096, *Cp = C + 4096;
            vDSP_conv(Ap, IA, Fp, IF, Cp, IC, N, P);
            for (int n = 0; n < N; n++) {
                float sd = 0.0f;
                vDSP_dotpr(Ap + n * IA, IA, Fp, IF, &sd, P);
                if (f2u(Cp[n * IC]) != f2u(sd)) diffs++;
            }
        }
        printf("strided conv(%+d,%+d,%+d) vs dotpr across P=1..64, N=35: diffs=%d\n", IA, IF, IC, diffs);
    }

    free(A); free(B); free(C);
    return 0;
}
