#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void cr_vDSP_sve(const float *A, vDSP_Stride IA, float *C, vDSP_Length N) {
    if (N == 0) { *C = 0.0f; return; }
    if (N == 1) { *C = A[0]; return; }
    if (N == 2) { *C = A[0] + A[IA]; return; }
    if (N == 3) { *C = (A[0] + A[2 * IA]) + A[IA]; return; }

    if (IA != 1) {
        // Test 4-lane accumulator for stride != 1
        float v[4] = { A[0], A[IA], A[2 * IA], A[3 * IA] };
        vDSP_Length i = 4;
        while (i + 4 <= N) {
            v[0] += A[(vDSP_Stride)(i + 0) * IA];
            v[1] += A[(vDSP_Stride)(i + 1) * IA];
            v[2] += A[(vDSP_Stride)(i + 2) * IA];
            v[3] += A[(vDSP_Stride)(i + 3) * IA];
            i += 4;
        }
        if (i + 2 <= N) {
            v[0] += A[(vDSP_Stride)(i + 0) * IA];
            v[1] += A[(vDSP_Stride)(i + 1) * IA];
            i += 2;
        }
        if (i < N) {
            v[0] += A[(vDSP_Stride)i * IA];
        }
        *C = (v[0] + v[1]) + (v[2] + v[3]);
        return;
    }

    float v0[4];
    vDSP_Length i = 0;

    if (N >= 32) {
        float a[16];
        for (int k = 0; k < 16; k++) a[k] = A[k] + A[16 + k];
        i = 32;
        if (N - i >= 64) {
            float b[16];
            for (int k = 0; k < 16; k++) {
                a[k] += A[i + k];
                b[k] = A[i + 16 + k];
            }
            i += 32;
            while (N - i >= 64) {
                for (int k = 0; k < 16; k++) {
                    a[k] += A[i + k];
                    b[k] += A[i + 16 + k];
                }
                i += 32;
            }
            for (int k = 0; k < 16; k++) a[k] += b[k];
        }
        while (N - i >= 16) {
            for (int k = 0; k < 16; k++) a[k] += A[i + k];
            i += 16;
        }
        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = a[j] + a[8 + j];
            v1[j] = a[4 + j] + a[12 + j];
        }
        if (N - i >= 8) {
            for (int j = 0; j < 4; j++) {
                v0[j] += A[i + j];
                v1[j] += A[i + 4 + j];
            }
            i += 8;
        }
        for (int j = 0; j < 4; j++) v0[j] += v1[j];
    } else if (N >= 16) {
        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] + A[8 + j];
            v1[j] = A[4 + j] + A[12 + j];
        }
        i = 16;
        if (N - i >= 8) {
            for (int j = 0; j < 4; j++) {
                v0[j] += A[i + j];
                v1[j] += A[i + 4 + j];
            }
            i += 8;
        }
        for (int j = 0; j < 4; j++) v0[j] += v1[j];
    } else if (N >= 8) {
        for (int j = 0; j < 4; j++) v0[j] = A[j] + A[4 + j];
        i = 8;
    } else {
        for (int j = 0; j < 4; j++) v0[j] = A[j];
        i = 4;
    }

    if (N - i >= 4) {
        for (int j = 0; j < 4; j++) v0[j] += A[i + j];
        i += 4;
    }
    if (N - i >= 2) {
        v0[0] += A[i];
        v0[1] += A[i + 1];
        i += 2;
    }
    if (i < N) {
        v0[0] += A[i];
    }
    *C = (v0[0] + v0[1]) + (v0[2] + v0[3]);
}

int main(void) {
    const size_t MAXN = 4096;
    float *buf = aligned_alloc(64, MAXN * sizeof(float));
    uint64_t rng = 0xdeadbeefcafebabeULL;
    for (size_t i = 0; i < MAXN; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        uint32_t u = (uint32_t)(rng >> 32);
        u = (u & 0x807fffffu) | ((120u + ((u >> 23) & 15u)) << 23);
        buf[i] = u2f(u);
    }

    printf("=== Test vDSP_sve stride=1 N=0..1024 ===\n");
    int diffs1 = 0;
    for (size_t N = 0; N <= 1024; N++) {
        float oa = 0, oc = 0;
        vDSP_sve(buf, 1, &oa, (vDSP_Length)N);
        cr_vDSP_sve(buf, 1, &oc, (vDSP_Length)N);
        if (f2u(oa) != f2u(oc)) {
            if (diffs1 < 30)
                printf("  DIFF st=1 N=%4zu: apple=%08x cr=%08x (ulp=%+d)\n",
                       N, f2u(oa), f2u(oc), (int)(f2u(oa) - f2u(oc)));
            diffs1++;
        }
    }
    printf("Total stride=1 diffs (N=0..1024): %d\n", diffs1);

    printf("\n=== Test vDSP_sve stride=2 N=0..512 ===\n");
    int diffs2 = 0;
    for (size_t N = 0; N <= 512; N++) {
        float oa = 0, oc = 0;
        vDSP_sve(buf, 2, &oa, (vDSP_Length)N);
        cr_vDSP_sve(buf, 2, &oc, (vDSP_Length)N);
        if (f2u(oa) != f2u(oc)) {
            if (diffs2 < 20)
                printf("  DIFF st=2 N=%4zu: apple=%08x cr=%08x (ulp=%+d)\n",
                       N, f2u(oa), f2u(oc), (int)(f2u(oa) - f2u(oc)));
            diffs2++;
        }
    }
    printf("Total stride=2 diffs (N=0..512): %d\n", diffs2);

    free(buf);
    return 0;
}
