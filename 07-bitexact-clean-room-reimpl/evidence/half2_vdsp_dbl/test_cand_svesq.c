#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t fbits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static void cand_svesq(const float *A, ptrdiff_t IA, float *C, size_t N) {
    if (N == 0) {
        *C = 0.0f;
        return;
    }
    if (IA == -1) {
        A = A - (ptrdiff_t)(N - 1);
        IA = 1;
    }
    if (IA != 1) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        size_t i = 0;
        while (i + 4 <= N) {
            float a0 = A[(ptrdiff_t)(i + 0) * IA];
            float a1 = A[(ptrdiff_t)(i + 1) * IA];
            float a2 = A[(ptrdiff_t)(i + 2) * IA];
            float a3 = A[(ptrdiff_t)(i + 3) * IA];
            v[0] = fmaf(a0, a0, v[0]);
            v[1] = fmaf(a1, a1, v[1]);
            v[2] = fmaf(a2, a2, v[2]);
            v[3] = fmaf(a3, a3, v[3]);
            i += 4;
        }
        float s = (v[0] + v[1]) + (v[2] + v[3]);
        while (i < N) {
            float a = A[(ptrdiff_t)i * IA];
            s = fmaf(a, a, s);
            i++;
        }
        *C = s;
        return;
    }

    float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    size_t i = 0;

    if (N >= 32) {
        float a[16];
        for (int k = 0; k < 16; k++) {
            a[k] = A[k] * A[k];
        }
        if (N >= 64) {
            float b[16];
            for (int k = 0; k < 16; k++) {
                b[k] = A[16 + k] * A[16 + k];
            }
            i = 32;
            while (N - i >= 64) {
                for (int k = 0; k < 16; k++) {
                    a[k] = fmaf(A[i + k], A[i + k], a[k]);
                    b[k] = fmaf(A[i + 16 + k], A[i + 16 + k], b[k]);
                }
                i += 32;
            }
            for (int k = 0; k < 16; k++) {
                a[k] = fmaf(A[i + k], A[i + k], a[k]);
            }
            for (int k = 0; k < 16; k++) {
                a[k] += b[k];
            }
            for (int k = 0; k < 16; k++) {
                a[k] = fmaf(A[i + 16 + k], A[i + 16 + k], a[k]);
            }
            i += 32;
        } else {
            for (int k = 0; k < 16; k++) {
                a[k] = fmaf(A[16 + k], A[16 + k], a[k]);
            }
            i = 32;
        }

        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = a[j] + a[8 + j];
            v1[j] = a[4 + j] + a[12 + j];
        }
        for (int j = 0; j < 4; j++) {
            v0[j] += v1[j];
        }
    } else if (N >= 16) {
        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] * A[j] + A[8 + j] * A[8 + j];
            v1[j] = A[4 + j] * A[4 + j] + A[12 + j] * A[12 + j];
        }
        for (int j = 0; j < 4; j++) {
            v0[j] += v1[j];
        }
        i = 16;
    } else if (N >= 8) {
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] * A[j] + A[4 + j] * A[4 + j];
        }
        i = 8;
    } else if (N >= 4) {
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] * A[j];
        }
        i = 4;
    }

    while (N - i >= 4) {
        for (int j = 0; j < 4; j++) {
            v0[j] = fmaf(A[i + j], A[i + j], v0[j]);
        }
        i += 4;
    }
    if (N - i >= 2) {
        v0[0] = fmaf(A[i], A[i], v0[0]);
        v0[1] = fmaf(A[i + 1], A[i + 1], v0[1]);
        i += 2;
    }
    if (i < N) {
        v0[0] = fmaf(A[i], A[i], v0[0]);
    }

    *C = (v0[0] + v0[1]) + (v0[2] + v0[3]);
}

int main(void) {
    uint64_t s = 0x123456789abcdef0ULL;
    float *A = malloc(4096 * sizeof(float));
    int mismatches = 0;
    int strides[] = {1, -1, 2, -2, 3, -3, 5};
    for (int si = 0; si < 7; si++) {
        int IA = strides[si];
        for (int N = 0; N <= 300; N++) {
            for (int trial = 0; trial < 5; trial++) {
                for (int k = 0; k < 2000; k++) {
                    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                    float val = (float)((int32_t)(s >> 32)) * 1e-8f;
                    A[k] = val;
                }
                const float *base = (IA > 0) ? (A + trial) : (A + 1900);
                float ref = 0, got = 0;
                vDSP_svesq(base, IA, &ref, (vDSP_Length)N);
                cand_svesq(base, IA, &got, (size_t)N);
                if (fbits(ref) != fbits(got)) {
                    if (mismatches < 25) {
                        printf("MISMATCH IA=%d N=%d trial=%d: ref=0x%08x (%g) got=0x%08x (%g) diff=%d\n",
                               IA, N, trial, fbits(ref), ref, fbits(got), got,
                               (int)(fbits(got) - fbits(ref)));
                    }
                    mismatches++;
                }
            }
        }
    }
    printf("Total mismatches (N=0..300, 7 strides, 5 trials): %d\n", mismatches);
    free(A);
    return 0;
}
