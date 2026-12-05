/*
 * test_vdsp_extra.c — Strict black-box verification of vdsp_extra.{h,c}
 * against Apple Accelerate (linked ONLY as black-box oracle).
 *
 * Build & run:
 *   clang -O3 -Wall -Wextra -fno-builtin -pthread test_vdsp_extra.c vdsp_extra.c \
 *         -framework Accelerate -lm -o test_vdsp_extra && ./test_vdsp_extra
 */

#pragma STDC FP_CONTRACT OFF

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vdsp_extra.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static inline uint32_t rng32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}
static inline double rng_u01(void) {
    return (double)rng32() / 4294967296.0;
}

/* =========================================================================
 * 1. Exhaustive 2^32 test of cr_vvlog2f_scalar & cr_vvlog10f_scalar
 * ========================================================================= */
typedef struct {
    uint64_t start, end;
    uint64_t d_log2, d_log10;
} ExhArg;

static void *vvlog_worker(void *arg) {
    ExhArg *a = (ExhArg *)arg;
    enum { CHUNK = 4096 };
    float in[CHUNK], o2[CHUNK], o10[CHUNK];
    uint64_t d2 = 0, d10 = 0;
    for (uint64_t base = a->start; base < a->end; base += CHUNK) {
        int n = (int)((base + CHUNK <= a->end) ? CHUNK : (a->end - base));
        for (int i = 0; i < n; i++) in[i] = u2f((uint32_t)(base + (uint64_t)i));
        vvlog2f(o2, in, &n);
        vvlog10f(o10, in, &n);
        for (int i = 0; i < n; i++) {
            if (f2u(cr_vvlog2f_scalar(in[i])) != f2u(o2[i])) d2++;
            if (f2u(cr_vvlog10f_scalar(in[i])) != f2u(o10[i])) d10++;
        }
    }
    a->d_log2 = d2;
    a->d_log10 = d10;
    return NULL;
}

static int test_vvlog_exhaustive(void) {
    const int NT = 8;
    pthread_t th[8];
    ExhArg args[8];
    uint64_t total = 1ULL << 32;
    uint64_t chunk = total / (uint64_t)NT;
    for (int i = 0; i < NT; i++) {
        args[i].start = (uint64_t)i * chunk;
        args[i].end   = (uint64_t)(i + 1) * chunk;
        pthread_create(&th[i], NULL, vvlog_worker, &args[i]);
    }
    uint64_t d2 = 0, d10 = 0;
    for (int i = 0; i < NT; i++) {
        pthread_join(th[i], NULL);
        d2 += args[i].d_log2;
        d10 += args[i].d_log10;
    }
    printf("[vvlog2f  2^32] diffs = %llu / 4,294,967,296 -> %s\n",
           (unsigned long long)d2, d2 == 0 ? "PASS" : "FAIL");
    printf("[vvlog10f 2^32] diffs = %llu / 4,294,967,296 -> %s\n",
           (unsigned long long)d10, d10 == 0 ? "PASS" : "FAIL");
    return (d2 == 0 && d10 == 0) ? 0 : 1;
}

/* =========================================================================
 * 2. Comprehensive test of cr_vDSP_vdbcon
 * ========================================================================= */
static int test_vdbcon(void) {
    const size_t Ns[] = { 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256, 513, 1024 };
    const int nNs = (int)(sizeof(Ns) / sizeof(Ns[0]));
    const float Bs[] = {
        1.0f, 0.73f, 3.1415927f, 1e-20f, 1e20f, 0.0f, -0.0f, -2.5f,
        u2f(0x00000001u), u2f(0x007fffffu), u2f(0x7f800000u), u2f(0x7fc00000u)
    };
    const int nBs = (int)(sizeof(Bs) / sizeof(Bs[0]));
    const unsigned int Fs[] = { 0u, 1u, 2u };

    float A_buf[1100], C_ref[1100], C_cr[1100];
    int total_cases = 0, failed = 0;

    /* Fill A_buf with rich mix: normals, subnormals, 0, -0, negatives, Inf, NaNs */
    for (int i = 0; i < 1100; i++) {
        if (i % 64 == 0)      A_buf[i] = 0.0f;
        else if (i % 64 == 1) A_buf[i] = -0.0f;
        else if (i % 64 == 2) A_buf[i] = -((float)(i + 1) * 0.1f);
        else if (i % 64 == 3) A_buf[i] = u2f(0x00000001u + (uint32_t)(i * 13));
        else if (i % 64 == 4) A_buf[i] = u2f(0x7f800000u);
        else if (i % 64 == 5) A_buf[i] = u2f(0xff800000u);
        else if (i % 64 == 6) A_buf[i] = u2f(0x7fc12345u);
        else if (i % 64 == 7) A_buf[i] = u2f(0x7fa12345u);
        else {
            uint32_t exp = (1u + (rng32() % 250u)) << 23;
            A_buf[i] = u2f(exp | (rng32() & 0x7fffffu));
        }
    }

    /* Unit stride: all N, all alignments (oa, oc), all F, various B */
    for (int ni = 0; ni < nNs; ni++) {
        size_t N = Ns[ni];
        for (int fi = 0; fi < 3; fi++) {
            for (int bi = 0; bi < nBs; bi++) {
                int oa = (ni + bi) & 3;
                int oc = (ni + fi) & 3;
                float B = Bs[bi];
                memset(C_ref, 0x5a, sizeof(C_ref));
                memset(C_cr,  0x5a, sizeof(C_cr));
                vDSP_vdbcon(A_buf + oa, 1, &B, C_ref + oc, 1, N, Fs[fi]);
                cr_vDSP_vdbcon(A_buf + oa, 1, &B, C_cr + oc, 1, N, Fs[fi]);
                total_cases++;
                if (memcmp(C_ref, C_cr, sizeof(C_ref)) != 0) {
                    failed++;
                    if (failed <= 5)
                        printf("FAIL vdbcon unit N=%zu F=%u B=%08x oa=%d oc=%d\n", N, Fs[fi], f2u(B), oa, oc);
                }
            }
        }
    }

    /* In-place unit stride */
    for (int ni = 0; ni < nNs; ni++) {
        size_t N = Ns[ni];
        float B = 0.5f;
        memcpy(C_ref, A_buf, sizeof(A_buf));
        memcpy(C_cr,  A_buf, sizeof(A_buf));
        vDSP_vdbcon(C_ref, 1, &B, C_ref, 1, N, 1);
        cr_vDSP_vdbcon(C_cr, 1, &B, C_cr, 1, N, 1);
        total_cases++;
        if (memcmp(C_ref, C_cr, sizeof(C_ref)) != 0) failed++;
    }

    /* Non-unit and negative strides */
    const ptrdiff_t strides[][2] = { {2, 1}, {1, 2}, {2, 3}, {-1, 1}, {1, -1}, {-1, -1}, {-2, 3} };
    for (int si = 0; si < 7; si++) {
        ptrdiff_t IA = strides[si][0], IC = strides[si][1];
        size_t N = 128;
        float B = 1.25f;
        for (unsigned int F = 0; F <= 1; F++) {
            memset(C_ref, 0x5a, sizeof(C_ref));
            memset(C_cr,  0x5a, sizeof(C_cr));
            const float *pA = (IA < 0) ? (A_buf + 500) : (A_buf + 8);
            float *pR = (IC < 0) ? (C_ref + 500) : (C_ref + 8);
            float *pM = (IC < 0) ? (C_cr  + 500) : (C_cr  + 8);
            vDSP_vdbcon(pA, IA, &B, pR, IC, N, F);
            cr_vDSP_vdbcon(pA, IA, &B, pM, IC, N, F);
            total_cases++;
            if (memcmp(C_ref, C_cr, sizeof(C_ref)) != 0) {
                failed++;
                if (failed <= 5)
                    printf("FAIL vdbcon stride IA=%td IC=%td F=%u\n", IA, IC, F);
            }
        }
    }

    printf("[vDSP_vdbcon  ] %d / %d PASS (failed = %d) -> %s\n",
           total_cases - failed, total_cases, failed, failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}

/* =========================================================================
 * 3. Comprehensive test of cr_vDSP_biquad
 * ========================================================================= */
static void make_stable_coeffs(double *coeffs, size_t M) {
    for (size_t m = 0; m < M; m++) {
        double r = 0.2 + 0.75 * rng_u01();
        double th = 0.1 + 3.0 * rng_u01();
        coeffs[m * 5 + 0] = (rng_u01() - 0.5) * 1.5;
        coeffs[m * 5 + 1] = (rng_u01() - 0.5) * 1.5;
        coeffs[m * 5 + 2] = (rng_u01() - 0.5) * 1.5;
        coeffs[m * 5 + 3] = -2.0 * r * cos(th);
        coeffs[m * 5 + 4] = r * r;
    }
}

static int test_biquad(void) {
    const size_t Ms[] = { 1, 2, 3, 4, 5, 8 };
    const size_t Ns[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 1023, 1024 };
    const int nMs = (int)(sizeof(Ms) / sizeof(Ms[0]));
    const int nNs = (int)(sizeof(Ns) / sizeof(Ns[0]));

    float X_buf[1200], Y_ref[1200], Y_cr[1200];
    int total_cases = 0, failed = 0;

    for (int i = 0; i < 1200; i++) X_buf[i] = (float)(rng_u01() * 2.0 - 1.0);

    for (int mi = 0; mi < nMs; mi++) {
        size_t M = Ms[mi];
        double coeffs[8 * 5];
        make_stable_coeffs(coeffs, M);
        vDSP_biquad_Setup ref_s = vDSP_biquad_CreateSetup(coeffs, M);
        cr_vDSP_biquad_Setup cr_s = cr_vDSP_biquad_CreateSetup(coeffs, M);
        size_t dlen = 2 * M + 2;
        float d_init[32], d_ref[32], d_cr[32];
        for (size_t k = 0; k < dlen; k++) d_init[k] = (float)(rng_u01() - 0.5);

        /* Unit-stride: all N, all (ox, oy) alignment pairs */
        for (int ni = 0; ni < nNs; ni++) {
            size_t N = Ns[ni];
            for (int oy = 0; oy < 4; oy++) {
                int ox = (ni + oy) & 3;
                memcpy(d_ref, d_init, dlen * sizeof(float));
                memcpy(d_cr,  d_init, dlen * sizeof(float));
                memset(Y_ref, 0x5a, sizeof(Y_ref));
                memset(Y_cr,  0x5a, sizeof(Y_cr));
                vDSP_biquad(ref_s, d_ref, X_buf + ox, 1, Y_ref + oy, 1, N);
                cr_vDSP_biquad(cr_s, d_cr, X_buf + ox, 1, Y_cr + oy, 1, N);
                total_cases++;
                if (memcmp(Y_ref, Y_cr, sizeof(Y_ref)) != 0 ||
                    memcmp(d_ref, d_cr, dlen * sizeof(float)) != 0) {
                    failed++;
                    if (failed <= 5)
                        printf("FAIL biquad unit M=%zu N=%zu ox=%d oy=%d\n", M, N, ox, oy);
                }
            }
        }

        /* In-place across all alignments oy=0..3 and several N */
        const size_t ipNs[] = { 1, 3, 4, 5, 7, 16, 65, 257 };
        for (int ni = 0; ni < 8; ni++) {
            size_t N = ipNs[ni];
            for (int oy = 0; oy < 4; oy++) {
                memcpy(d_ref, d_init, dlen * sizeof(float));
                memcpy(d_cr,  d_init, dlen * sizeof(float));
                memcpy(Y_ref, X_buf, sizeof(X_buf));
                memcpy(Y_cr,  X_buf, sizeof(X_buf));
                vDSP_biquad(ref_s, d_ref, Y_ref + oy, 1, Y_ref + oy, 1, N);
                cr_vDSP_biquad(cr_s, d_cr, Y_cr + oy, 1, Y_cr + oy, 1, N);
                total_cases++;
                if (memcmp(Y_ref, Y_cr, sizeof(Y_ref)) != 0 ||
                    memcmp(d_ref, d_cr, dlen * sizeof(float)) != 0) {
                    failed++;
                    if (failed <= 5)
                        printf("FAIL biquad in-place M=%zu N=%zu oy=%d\n", M, N, oy);
                }
            }
        }

        /* Non-unit and negative strides */
        const ptrdiff_t strides[][2] = { {2, 1}, {1, 2}, {3, 2}, {-1, 1}, {1, -1}, {-2, -3} };
        for (int si = 0; si < 6; si++) {
            ptrdiff_t IX = strides[si][0], IY = strides[si][1];
            size_t N = 97;
            memcpy(d_ref, d_init, dlen * sizeof(float));
            memcpy(d_cr,  d_init, dlen * sizeof(float));
            memset(Y_ref, 0x5a, sizeof(Y_ref));
            memset(Y_cr,  0x5a, sizeof(Y_cr));
            const float *pX = (IX < 0) ? (X_buf + 600) : (X_buf + 5);
            float *pR = (IY < 0) ? (Y_ref + 600) : (Y_ref + 5);
            float *pM = (IY < 0) ? (Y_cr  + 600) : (Y_cr  + 5);
            vDSP_biquad(ref_s, d_ref, pX, IX, pR, IY, N);
            cr_vDSP_biquad(cr_s, d_cr, pX, IX, pM, IY, N);
            total_cases++;
            if (memcmp(Y_ref, Y_cr, sizeof(Y_ref)) != 0 ||
                memcmp(d_ref, d_cr, dlen * sizeof(float)) != 0) {
                failed++;
                if (failed <= 5)
                    printf("FAIL biquad stride M=%zu IX=%td IY=%td\n", M, IX, IY);
            }
        }

        /* Multi-block streaming continuity (5 blocks with varying sizes and offsets) */
        memcpy(d_ref, d_init, dlen * sizeof(float));
        memcpy(d_cr,  d_init, dlen * sizeof(float));
        const size_t blks[5] = { 1, 7, 64, 3, 255 };
        size_t off = 1;
        for (int b = 0; b < 5; b++) {
            memset(Y_ref, 0x5a, sizeof(Y_ref));
            memset(Y_cr,  0x5a, sizeof(Y_cr));
            vDSP_biquad(ref_s, d_ref, X_buf + off, 1, Y_ref + (off & 3), 1, blks[b]);
            cr_vDSP_biquad(cr_s, d_cr, X_buf + off, 1, Y_cr + (off & 3), 1, blks[b]);
            total_cases++;
            if (memcmp(Y_ref, Y_cr, sizeof(Y_ref)) != 0 ||
                memcmp(d_ref, d_cr, dlen * sizeof(float)) != 0) {
                failed++;
            }
            off += blks[b];
        }

        vDSP_biquad_DestroySetup(ref_s);
        cr_vDSP_biquad_DestroySetup(cr_s);
    }

    printf("[vDSP_biquad  ] %d / %d PASS (failed = %d) -> %s\n",
           total_cases - failed, total_cases, failed, failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}

int main(void) {
    int fail = 0;
    fail |= test_vvlog_exhaustive();
    fail |= test_vdbcon();
    fail |= test_biquad();
    printf("\nOVERALL test_vdsp_extra: %s\n", fail == 0 ? "ALL PASS (0 ULP / memcmp == 0)" : "FAILED");
    return fail;
}
