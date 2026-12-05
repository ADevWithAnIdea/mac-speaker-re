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

static uint32_t rng_state = 0x98765432u;
static float randf(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return ((float)(int32_t)rng_state) * (1.0f / 2147483648.0f);
}

static inline float tap(const float *F, ptrdiff_t IF, size_t k) {
    return F[(ptrdiff_t)k * IF];
}

static void conv_block16(const float *A, const float *F, ptrdiff_t IF, float *C, size_t P) {
    for (int lane = 0; lane < 16; lane++) {
        int is_mid = (lane >= 4 && lane < 8);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        const float *a = A + lane;
        size_t k = 0;
        if (P >= 8) {
            if (!is_mid) {
                s0 = fmaf(a[0], tap(F, IF, 0), s0);
                s1 = fmaf(a[1], tap(F, IF, 1), s1);
                s2 = fmaf(a[2], tap(F, IF, 2), s2);
                s0 = fmaf(a[3], tap(F, IF, 3), s0);
                s1 = fmaf(a[4], tap(F, IF, 4), s1);
                s2 = fmaf(a[5], tap(F, IF, 5), s2);
                s0 = fmaf(a[6], tap(F, IF, 6), s0);
                s1 = fmaf(a[7], tap(F, IF, 7), s1);
            } else {
                s0 = fmaf(a[0], tap(F, IF, 0), s0);
                s1 = fmaf(a[1], tap(F, IF, 1), s1);
                s2 = fmaf(a[2], tap(F, IF, 2), s2);
                s0 = fmaf(a[4], tap(F, IF, 4), s0);
                s1 = fmaf(a[5], tap(F, IF, 5), s1);
                s2 = fmaf(a[6], tap(F, IF, 6), s2);
                s0 = fmaf(a[7], tap(F, IF, 7), s0);
                s1 = fmaf(a[3], tap(F, IF, 3), s1);
            }
            k = 8;
            while (k + 8 <= P) {
                if (!is_mid) {
                    s2 = fmaf(a[k + 0], tap(F, IF, k + 0), s2);
                    s0 = fmaf(a[k + 1], tap(F, IF, k + 1), s0);
                    s1 = fmaf(a[k + 2], tap(F, IF, k + 2), s1);
                    s2 = fmaf(a[k + 3], tap(F, IF, k + 3), s2);
                    s0 = fmaf(a[k + 4], tap(F, IF, k + 4), s0);
                    s1 = fmaf(a[k + 5], tap(F, IF, k + 5), s1);
                    s2 = fmaf(a[k + 6], tap(F, IF, k + 6), s2);
                    s0 = fmaf(a[k + 7], tap(F, IF, k + 7), s0);
                } else {
                    s2 = fmaf(a[k + 0], tap(F, IF, k + 0), s2);
                    s0 = fmaf(a[k + 1], tap(F, IF, k + 1), s0);
                    s1 = fmaf(a[k + 2], tap(F, IF, k + 2), s1);
                    s2 = fmaf(a[k + 4], tap(F, IF, k + 4), s2);
                    s0 = fmaf(a[k + 5], tap(F, IF, k + 5), s0);
                    s1 = fmaf(a[k + 6], tap(F, IF, k + 6), s1);
                    s2 = fmaf(a[k + 7], tap(F, IF, k + 7), s2);
                    s0 = fmaf(a[k + 3], tap(F, IF, k + 3), s0);
                }
                k += 8;
            }
        }
        if (k + 4 <= P) {
            s1 = fmaf(a[k + 0], tap(F, IF, k + 0), s1);
            s2 = fmaf(a[k + 1], tap(F, IF, k + 1), s2);
            s1 = fmaf(a[k + 2], tap(F, IF, k + 2), s1);
            s0 = fmaf(a[k + 3], tap(F, IF, k + 3), s0);
            k += 4;
        }
        while (k < P) {
            s0 = fmaf(a[k], tap(F, IF, k), s0);
            k++;
        }
        C[lane] = (s1 + s2) + s0;
    }
}

static void conv_block4(const float *A, const float *F, ptrdiff_t IF, float *C, size_t P) {
    for (int lane = 0; lane < 4; lane++) {
        const float *a = A + lane;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        size_t k = 0;
        if (P >= 8) {
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (; k + 8 <= P; k += 8) {
                for (int j = 0; j < 4; j++) {
                    acc0[j] = fmaf(a[k + j], tap(F, IF, k + j), acc0[j]);
                    acc1[j] = fmaf(a[k + 4 + j], tap(F, IF, k + 4 + j), acc1[j]);
                }
            }
            for (int j = 0; j < 4; j++) v[j] = acc0[j] + acc1[j];
        }
        if (k + 4 <= P) {
            for (int j = 0; j < 4; j++) {
                v[j] = fmaf(a[k + j], tap(F, IF, k + j), v[j]);
            }
            k += 4;
        }
        while (k < P) {
            v[0] = fmaf(a[k], tap(F, IF, k), v[0]);
            k++;
        }
        C[lane] = (v[0] + v[1]) + (v[2] + v[3]);
    }
}

static float conv_block1(const float *a, const float *F, ptrdiff_t IF, size_t P) {
    float s = 0.0f;
    size_t k = 0;
    if (P >= 8) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (; k + 8 <= P; k += 8) {
            for (int j = 0; j < 4; j++) {
                acc0[j] = fmaf(a[k + j], tap(F, IF, k + j), acc0[j]);
                acc1[j] = fmaf(a[k + 4 + j], tap(F, IF, k + 4 + j), acc1[j]);
            }
        }
        float v[4];
        for (int j = 0; j < 4; j++) v[j] = acc0[j] + acc1[j];
        s = (v[0] + v[1]) + (v[2] + v[3]);
    }
    while (k < P) {
        s = fmaf(a[k], tap(F, IF, k), s);
        k++;
    }
    return s;
}

static void cr_conv_hyp(const float *A, const float *F, ptrdiff_t IF, float *C, size_t N, size_t P) {
    if (N == 0) return;
    if (P == 0) {
        for (size_t n = 0; n < N; n++) C[n] = 0.0f;
        return;
    }
    if (P < 4) {
        for (size_t n = 0; n < N; n++) {
            float s = 0.0f;
            for (size_t k = 0; k < P; k++) s = fmaf(A[n + k], tap(F, IF, k), s);
            C[n] = s;
        }
        return;
    }
    size_t n = 0;
    for (; n + 16 <= N; n += 16) {
        conv_block16(A + n, F, IF, C + n, P);
    }
    for (; n + 4 <= N; n += 4) {
        conv_block4(A + n, F, IF, C + n, P);
    }
    for (; n < N; n++) {
        C[n] = conv_block1(A + n, F, IF, P);
    }
}

int main(void) {
    float *A = aligned_alloc(64, 16384 * sizeof(float));
    float *F = aligned_alloc(64, 4096 * sizeof(float));
    float *Cref = aligned_alloc(64, 16384 * sizeof(float));
    float *Cgot = aligned_alloc(64, 16384 * sizeof(float));

    for (int i = 0; i < 16384; i++) A[i] = randf();
    for (int i = 0; i < 4096; i++) F[i] = randf();

    printf("=== 1. Exhaustive N=1..100 x P=1..70 (IF=+1 and IF=-1) ===\n");
    int fails = 0;
    for (int fi = 0; fi < 2; fi++) {
        ptrdiff_t IF = (fi == 0) ? 1 : -1;
        for (int P = 1; P <= 70; P++) {
            const float *Fptr = (IF == 1) ? F : (F + P - 1);
            for (int N = 1; N <= 100; N++) {
                vDSP_conv(A, 1, Fptr, IF, Cref, 1, (vDSP_Length)N, (vDSP_Length)P);
                cr_conv_hyp(A, Fptr, IF, Cgot, (size_t)N, (size_t)P);
                if (memcmp(Cref, Cgot, (size_t)N * sizeof(float)) != 0) {
                    if (fails < 20) {
                        for (int n = 0; n < N; n++) {
                            if (f2u(Cref[n]) != f2u(Cgot[n])) {
                                printf("FAIL IF=%+ld P=%d N=%d n=%d: ref=%08x got=%08x\n",
                                       (long)IF, P, N, n, f2u(Cref[n]), f2u(Cgot[n]));
                                break;
                            }
                        }
                    }
                    fails++;
                }
            }
        }
    }
    printf("Total (IF x P x N) cases = %d, fails = %d\n", 2 * 70 * 100, fails);

    printf("\n=== 2. Check large P (64..2048) & large N (16..2048) to find FFT/other threshold ===\n");
    int bigPs[] = {64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048};
    int bigNs[] = {1, 4, 15, 16, 64, 256, 512, 1024, 2048};
    for (int pi = 0; pi < 11; pi++) {
        int P = bigPs[pi];
        printf("P=%4d:", P);
        for (int ni = 0; ni < 9; ni++) {
            int N = bigNs[ni];
            vDSP_conv(A, 1, F, 1, Cref, 1, (vDSP_Length)N, (vDSP_Length)P);
            cr_conv_hyp(A, F, 1, Cgot, (size_t)N, (size_t)P);
            int d = (memcmp(Cref, Cgot, (size_t)N * sizeof(float)) != 0);
            printf(" N%d:%s", N, d ? "DIFF" : "OK");
        }
        printf("\n");
    }

    printf("\n=== 3. Check negative zero (-0.0f) across P=1..48, N=1..35 ===\n");
    for (int i = 0; i < 200; i++) { A[i] = -0.0f; F[i] = 0.0f; }
    int nz_fails = 0;
    for (int P = 1; P <= 48; P++) {
        for (int N = 1; N <= 35; N++) {
            vDSP_conv(A, 1, F, 1, Cref, 1, (vDSP_Length)N, (vDSP_Length)P);
            cr_conv_hyp(A, F, 1, Cgot, (size_t)N, (size_t)P);
            if (memcmp(Cref, Cgot, (size_t)N * sizeof(float)) != 0) {
                if (nz_fails < 15) {
                    for (int n = 0; n < N; n++) {
                        if (f2u(Cref[n]) != f2u(Cgot[n])) {
                            printf("NZ FAIL P=%d N=%d n=%d: ref=%08x got=%08x\n",
                                   P, N, n, f2u(Cref[n]), f2u(Cgot[n]));
                            break;
                        }
                    }
                }
                nz_fails++;
            }
        }
    }
    printf("Neg-zero fails: %d\n", nz_fails);

    free(A); free(F); free(Cref); free(Cgot);
    return 0;
}
