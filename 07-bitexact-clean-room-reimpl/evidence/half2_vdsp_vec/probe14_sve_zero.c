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
        float v[4] = { A[0], A[IA], A[2 * IA], A[3 * IA] };
        vDSP_Length i = 4;
        while (i + 4 <= N) {
            v[0] += A[(vDSP_Stride)(i + 0) * IA];
            v[1] += A[(vDSP_Stride)(i + 1) * IA];
            v[2] += A[(vDSP_Stride)(i + 2) * IA];
            v[3] += A[(vDSP_Stride)(i + 3) * IA];
            i += 4;
        }
        float s = (v[0] + v[1]) + (v[2] + v[3]);
        while (i < N) {
            s += A[(vDSP_Stride)i * IA];
            i++;
        }
        *C = s;
        return;
    }

    float v0[4];
    vDSP_Length i = 0;

    if (N >= 32) {
        float a[16];
        for (int k = 0; k < 16; k++) a[k] = A[k] + A[16 + k];
        i = 32;
        if (N >= 128) {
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
        while (N - i >= 32) {
            for (int k = 0; k < 16; k++) a[k] += A[i + k];
            for (int k = 0; k < 16; k++) a[k] += A[i + 16 + k];
            i += 32;
        }
        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = a[j] + a[8 + j];
            v1[j] = a[4 + j] + a[12 + j];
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

    while (N - i >= 4) {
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

    printf("=== Test vDSP_sve stride=1 N=0..2048 ===\n");
    int diffs1 = 0;
    for (size_t N = 0; N <= 2048; N++) {
        float oa = 0, oc = 0;
        vDSP_sve(buf, 1, &oa, (vDSP_Length)N);
        cr_vDSP_sve(buf, 1, &oc, (vDSP_Length)N);
        if (f2u(oa) != f2u(oc)) {
            if (diffs1 < 20)
                printf("  DIFF st=1 N=%4zu: apple=%08x cr=%08x (ulp=%+d)\n",
                       N, f2u(oa), f2u(oc), (int)(f2u(oa) - f2u(oc)));
            diffs1++;
        }
    }
    printf("Total stride=1 diffs (N=0..2048): %d\n", diffs1);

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

    // Probe stride=2 N=10, 11, 13, 14, 15 with cancellation if diffs2 > 0
    if (diffs2 > 0) {
        const float M = 67108864.0f;
        float *tbuf = aligned_alloc(64, 256 * sizeof(float));
        for (int N = 8; N <= 15; N++) {
            printf("  st=2 N=%2d immediate pairs: ", N);
            for (int a = 0; a < N; a++) {
                for (int b = a + 1; b < N; b++) {
                    int sw = 0;
                    for (int c = 0; c < N; c++) {
                        if (c == a || c == b) continue;
                        memset(tbuf, 0, 256 * 4);
                        tbuf[a * 2] = M; tbuf[b * 2] = -M; tbuf[c * 2] = 1.0f;
                        float out = 0;
                        vDSP_sve(tbuf, 2, &out, (vDSP_Length)N);
                        if (out == 0.0f) { sw = 1; break; }
                    }
                    if (!sw) printf("(%d,%d) ", a, b);
                }
            }
            printf("\n");
        }
        // Also for N=10 st=2, check (0, t) swallowed sets
        printf("  st=2 N=10 (a,b) swallowed sets for a=0,1,2,3 b=8,9:\n");
        for (int a = 0; a < 4; a++) {
            for (int b = 8; b < 10; b++) {
                printf("    (%d,%d) swallows: {", a, b);
                for (int c = 0; c < 10; c++) {
                    if (c == a || c == b) continue;
                    memset(tbuf, 0, 256 * 4);
                    tbuf[a * 2] = M; tbuf[b * 2] = -M; tbuf[c * 2] = 1.0f;
                    float out = 0;
                    vDSP_sve(tbuf, 2, &out, 10);
                    if (out == 0.0f) printf("%d ", c);
                }
                printf("}\n");
            }
        }
        free(tbuf);
    }

    free(buf);
    return 0;
}
