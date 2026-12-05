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
    uint64_t s = 0xfeedfacecafebeefULL;
    float *A = malloc(8192 * sizeof(float));
    int mism = 0;
    // Wide dynamic range (swamping + FMA sensitive) across N=0..2048
    for (int N = 0; N <= 2048; N++) {
        if (N > 300 && (N % 7 != 0) && (N < 1020 || N > 1030)) continue;
        for (int mode = 0; mode < 3; mode++) {
            for (int k = 0; k < N + 8; k++) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                if (mode == 0) {
                    A[k] = (float)((int32_t)(s >> 32)) * 1e-8f;
                } else if (mode == 1) {
                    // Wide exponent range
                    int exp = ((int)(s >> 56) & 31) - 16;
                    float mant = 1.0f + (float)((s >> 32) & 0x7FFFFF) * ldexpf(1.0f, -23);
                    A[k] = ldexpf(mant, exp);
                } else {
                    // Mix of -0.0f, +0.0f, tiny, and 1+2^-12
                    int r = (int)(s >> 60) & 3;
                    A[k] = (r == 0) ? -0.0f : (r == 1) ? ldexpf(1.0f, -13) : (r == 2) ? (1.0f + ldexpf(1.0f, -12)) : 100.0f;
                }
            }
            float ref = 0, got = 0;
            vDSP_svesq(A + (mode & 3), 1, &ref, (vDSP_Length)N);
            cand_svesq(A + (mode & 3), 1, &got, (size_t)N);
            if (fbits(ref) != fbits(got)) {
                if (mism < 20) printf("MISM N=%d mode=%d ref=0x%08x got=0x%08x\n", N, mode, fbits(ref), fbits(got));
                mism++;
            }
        }
    }
    // Check IA=0
    float x0 = 1.23456789f;
    for (int N = 0; N <= 40; N++) {
        float ref = 0, got = 0;
        vDSP_svesq(&x0, 0, &ref, (vDSP_Length)N);
        cand_svesq(&x0, 0, &got, (size_t)N);
        if (fbits(ref) != fbits(got)) {
            if (mism < 20) printf("MISM IA=0 N=%d ref=0x%08x got=0x%08x\n", N, fbits(ref), fbits(got));
            mism++;
        }
    }
    printf("Total stress mismatches: %d\n", mism);
    free(A);
    return 0;
}
