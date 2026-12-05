/*
 * test_vdsp_conv.c — Comprehensive bit-exact (0 ULP / memcmp == 0) verification
 * of cr_vDSP_dotpr and cr_vDSP_conv against Apple Accelerate.framework.
 *
 * Build & run:
 *   clang -O2 -Wall -Wextra -Werror vdsp_conv.c test_vdsp_conv.c \
 *         -framework Accelerate -lm -o test_vdsp_conv && ./test_vdsp_conv
 */

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vdsp_conv.h"

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
static uint32_t rng_u32(void) {
    uint64_t x = rng_s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_s = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static float rand_uniform(void) {
    return ((float)(int32_t)rng_u32()) * (1.0f / 2147483648.0f);
}

static float rand_wide(void) {
    float mant = rand_uniform();
    int exp = (int)(rng_u32() % 41u) - 20; /* 2^-20 .. 2^+20 */
    return ldexpf(mant, exp);
}

static float rand_cancel(void) {
    uint32_t r = rng_u32() % 6u;
    if (r == 0) return  16777216.0f;
    if (r == 1) return -16777216.0f;
    if (r == 2) return  1.0f + ldexpf(1.0f, -23);
    if (r == 3) return -1.0f - ldexpf(1.0f, -22);
    return rand_uniform();
}

static void fill_buf(float *buf, size_t n, int mode) {
    for (size_t i = 0; i < n; i++) {
        if (mode == 0)      buf[i] = rand_uniform();
        else if (mode == 1) buf[i] = rand_wide();
        else if (mode == 2) buf[i] = rand_cancel();
        else                buf[i] = (i & 1) ? -0.0f : 0.0f;
    }
}

static long long total_cases = 0;
static long long total_samples = 0;
static long long total_fails = 0;

static void check_dotpr_case(const char *label,
                             const float *A, ptrdiff_t IA,
                             const float *B, ptrdiff_t IB,
                             size_t N) {
    float ref = -12345.0f, got = -12345.0f;
    vDSP_dotpr(A, (vDSP_Stride)IA, B, (vDSP_Stride)IB, &ref, (vDSP_Length)N);
    cr_vDSP_dotpr(A, IA, B, IB, &got, N);
    total_cases++;
    total_samples++;
    if (f2u(ref) != f2u(got)) {
        if (total_fails < 20) {
            printf("FAIL [dotpr:%s] N=%zu IA=%td IB=%td: ref=%08x (%.9g) got=%08x (%.9g)\n",
                   label, N, IA, IB, f2u(ref), ref, f2u(got), got);
        }
        total_fails++;
    }
}

static void check_conv_case(const char *label,
                            const float *A, ptrdiff_t IA,
                            const float *F, ptrdiff_t IF,
                            float *Cref, float *Cgot, ptrdiff_t IC,
                            size_t N, size_t P) {
    vDSP_conv(A, (vDSP_Stride)IA, F, (vDSP_Stride)IF, Cref, (vDSP_Stride)IC,
              (vDSP_Length)N, (vDSP_Length)P);
    cr_vDSP_conv(A, IA, F, IF, Cgot, IC, N, P);
    total_cases++;
    total_samples += (long long)N;
    for (size_t n = 0; n < N; n++) {
        float r = Cref[(ptrdiff_t)n * IC];
        float g = Cgot[(ptrdiff_t)n * IC];
        if (f2u(r) != f2u(g)) {
            if (total_fails < 20) {
                printf("FAIL [conv:%s] N=%zu P=%zu IA=%td IF=%td IC=%td n=%zu: ref=%08x got=%08x\n",
                       label, N, P, IA, IF, IC, n, f2u(r), f2u(g));
            }
            total_fails++;
            return;
        }
    }
}

int main(void) {
    const size_t BUF = 16384;
    float *A = aligned_alloc(64, BUF * sizeof(float));
    float *B = aligned_alloc(64, BUF * sizeof(float));
    float *Cref = aligned_alloc(64, BUF * sizeof(float));
    float *Cgot = aligned_alloc(64, BUF * sizeof(float));
    if (!A || !B || !Cref || !Cgot) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }

    long long c0, f0;

    /* --------------------------------------------------------------------- */
    /* 1. vDSP_dotpr: N = 0..1024 across 3 distributions + signed zeros      */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    for (int mode = 0; mode < 4; mode++) {
        fill_buf(A, 2048, mode);
        fill_buf(B, 2048, mode);
        for (size_t N = 0; N <= 1024; N++) {
            check_dotpr_case("unit_pos", A, 1, B, 1, N);
        }
    }
    printf("[1] dotpr unit-stride N=0..1024 (4 modes):    %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    /* --------------------------------------------------------------------- */
    /* 2. vDSP_dotpr: all stride classes for N = 0..512                      */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    fill_buf(A, BUF, 0);
    fill_buf(B, BUF, 0);
    const ptrdiff_t dot_strides[][2] = {
        {1, 1}, {-1, -1}, {-1, 1}, {1, -1}, {2, 1}, {1, 2}, {2, 2}, {3, -2}, {-3, 2}
    };
    for (size_t s = 0; s < sizeof(dot_strides) / sizeof(dot_strides[0]); s++) {
        ptrdiff_t IA = dot_strides[s][0], IB = dot_strides[s][1];
        for (size_t N = 0; N <= 512; N++) {
            check_dotpr_case("strided", A + 8192, IA, B + 8192, IB, N);
        }
    }
    printf("[2] dotpr all stride classes N=0..512:        %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    /* --------------------------------------------------------------------- */
    /* 3. vDSP_dotpr: alignment sweep (16x16 offsets, N=1..128)              */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    fill_buf(A, 512, 0);
    fill_buf(B, 512, 0);
    for (int oa = 0; oa < 16; oa++) {
        for (int ob = 0; ob < 16; ob++) {
            for (size_t N = 1; N <= 64; N++) {
                check_dotpr_case("align", A + oa, 1, B + ob, 1, N);
            }
        }
    }
    printf("[3] dotpr alignment sweep (16x16 x N=1..64):  %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    /* --------------------------------------------------------------------- */
    /* 4. vDSP_conv: exhaustive P=0..64 x N=0..128 (IF=+1 and IF=-1)         */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    fill_buf(A, 4096, 0);
    fill_buf(B, 4096, 0);
    for (int fi = 0; fi < 2; fi++) {
        ptrdiff_t IF = (fi == 0) ? 1 : -1;
        for (size_t P = 0; P <= 64; P++) {
            const float *Fptr = (IF == 1 || P == 0) ? B : (B + P - 1);
            for (size_t N = 0; N <= 128; N++) {
                check_conv_case("exhaustive", A, 1, Fptr, IF, Cref, Cgot, 1, N, P);
            }
        }
    }
    printf("[4] conv exhaustive P=0..64 x N=0..128 (±1):  %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    /* --------------------------------------------------------------------- */
    /* 5. vDSP_conv: Half-1 stage filters (P=12,24,48,49) x N=1..1024        */
    /*    across uniform, wide-exponent, and cancellation distributions      */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    const size_t stage_Ps[] = {12, 24, 48, 49};
    for (int mode = 0; mode < 3; mode++) {
        fill_buf(A, 4096, mode);
        fill_buf(B, 1024, mode);
        for (int fi = 0; fi < 2; fi++) {
            ptrdiff_t IF = (fi == 0) ? 1 : -1;
            for (size_t pi = 0; pi < 4; pi++) {
                size_t P = stage_Ps[pi];
                const float *Fptr = (IF == 1) ? B : (B + P - 1);
                for (size_t N = 1; N <= 1024; N++) {
                    check_conv_case("stage_P", A, 1, Fptr, IF, Cref, Cgot, 1, N, P);
                }
            }
        }
    }
    printf("[5] conv Half-1 Ps={12,24,48,49} N=1..1024:   %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    /* --------------------------------------------------------------------- */
    /* 6. vDSP_conv: large P & N stress (P up to 1024, N up to 2048)         */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    fill_buf(A, 8192, 0);
    fill_buf(B, 4096, 0);
    const size_t big_Ps[] = {65, 96, 127, 128, 129, 255, 256, 512, 1024};
    const size_t big_Ns[] = {1, 3, 4, 15, 16, 17, 63, 64, 256, 512, 1024, 2048};
    for (int fi = 0; fi < 2; fi++) {
        ptrdiff_t IF = (fi == 0) ? 1 : -1;
        for (size_t pi = 0; pi < sizeof(big_Ps) / sizeof(big_Ps[0]); pi++) {
            size_t P = big_Ps[pi];
            const float *Fptr = (IF == 1) ? B : (B + P - 1);
            for (size_t ni = 0; ni < sizeof(big_Ns) / sizeof(big_Ns[0]); ni++) {
                check_conv_case("large", A, 1, Fptr, IF, Cref, Cgot, 1, big_Ns[ni], P);
            }
        }
    }
    printf("[6] conv large P=65..1024 x N=1..2048 (±1):   %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    /* --------------------------------------------------------------------- */
    /* 7. vDSP_conv: buffer alignment sweep (A, F, C offsets)                */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    fill_buf(A, 2048, 0);
    fill_buf(B, 2048, 0);
    const size_t al_Ps[] = {1, 3, 4, 7, 8, 12, 24, 48, 49};
    const size_t al_Ns[] = {1, 4, 15, 16, 17, 35, 64};
    for (size_t pi = 0; pi < 9; pi++) {
        size_t P = al_Ps[pi];
        for (size_t ni = 0; ni < 7; ni++) {
            size_t N = al_Ns[ni];
            for (int oa = 0; oa < 16; oa += 3) {
                for (int of = 0; of < 16; of += 5) {
                    for (int oc = 0; oc < 16; oc += 5) {
                        check_conv_case("align+1", A + oa, 1, B + of, 1,
                                        Cref + oc, Cgot + oc, 1, N, P);
                        check_conv_case("align-1", A + oa, 1, B + of + P - 1, -1,
                                        Cref + oc, Cgot + oc, 1, N, P);
                    }
                }
            }
        }
    }
    printf("[7] conv alignment sweep (A/F/C offsets):     %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    /* --------------------------------------------------------------------- */
    /* 8. vDSP_conv: signed-zero (-0.0f) exhaustive P=0..48 x N=1..35        */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    for (size_t i = 0; i < 256; i++) { A[i] = -0.0f; B[i] = 0.0f; }
    for (int fi = 0; fi < 2; fi++) {
        ptrdiff_t IF = (fi == 0) ? 1 : -1;
        for (size_t P = 0; P <= 48; P++) {
            const float *Fptr = (IF == 1 || P == 0) ? B : (B + P - 1);
            for (size_t N = 1; N <= 35; N++) {
                check_conv_case("negzero", A, 1, Fptr, IF, Cref, Cgot, 1, N, P);
            }
        }
    }
    printf("[8] conv signed-zero P=0..48 x N=1..35 (±1):  %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    /* --------------------------------------------------------------------- */
    /* 9. vDSP_conv: non-unit strides across P=0..64, N=1..35                */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    fill_buf(A, BUF, 0);
    fill_buf(B, BUF, 0);
    const ptrdiff_t conv_strides[][3] = {
        {2, 1, 1}, {1, 2, 1}, {1, 1, 2}, {2, -1, 1}, {1, -2, 1},
        {-1, 1, 1}, {1, 1, -1}, {-1, -1, -1}, {3, 2, 4}
    };
    for (size_t s = 0; s < sizeof(conv_strides) / sizeof(conv_strides[0]); s++) {
        ptrdiff_t IA = conv_strides[s][0];
        ptrdiff_t IF = conv_strides[s][1];
        ptrdiff_t IC = conv_strides[s][2];
        for (size_t P = 0; P <= 64; P++) {
            check_conv_case("strided", A + 8192, IA, B + 8192, IF,
                            Cref + 8192, Cgot + 8192, IC, 35, P);
        }
    }
    printf("[9] conv non-unit strides (9x P=0..64 N=35):  %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    /* --------------------------------------------------------------------- */
    /* 10. vDSP_conv: in-place aliasing (C == A)                             */
    /* --------------------------------------------------------------------- */
    c0 = total_cases; f0 = total_fails;
    fill_buf(A, 2048, 0);
    fill_buf(B, 256, 0);
    for (size_t pi = 0; pi < 4; pi++) {
        size_t P = stage_Ps[pi];
        for (size_t N = 1; N <= 128; N++) {
            memcpy(Cref, A, (N + P) * sizeof(float));
            memcpy(Cgot, A, (N + P) * sizeof(float));
            vDSP_conv(Cref, 1, B + P - 1, -1, Cref, 1, (vDSP_Length)N, (vDSP_Length)P);
            cr_vDSP_conv(Cgot, 1, B + P - 1, -1, Cgot, 1, N, P);
            total_cases++;
            total_samples += (long long)N;
            if (memcmp(Cref, Cgot, N * sizeof(float)) != 0) {
                if (total_fails < 20) {
                    printf("FAIL [conv:inplace] N=%zu P=%zu\n", N, P);
                }
                total_fails++;
            }
        }
    }
    printf("[10] conv in-place (C==A) Ps={12,24,48,49}:   %lld cases, %lld fails\n",
           total_cases - c0, total_fails - f0);

    printf("\n=== SUMMARY ===\n");
    printf("Total cases:   %lld\n", total_cases);
    printf("Total outputs: %lld\n", total_samples);
    printf("Total fails:   %lld (0 ULP / memcmp == 0: %s)\n",
           total_fails, total_fails == 0 ? "PASS" : "FAIL");

    free(A);
    free(B);
    free(Cref);
    free(Cgot);
    return (total_fails == 0) ? 0 : 1;
}
