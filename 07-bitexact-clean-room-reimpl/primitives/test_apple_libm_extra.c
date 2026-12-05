/*
 * test_apple_libm_extra.c — Exhaustive & massive randomized black-box
 * verification of apple_libm_extra.{h,c} against macOS ARM64 libSystem <math.h>.
 *
 * IMPORTANT: Always compile with -fno-builtin so clang does not constant-fold
 * or fuse sinf()+cosf() into __sincosf_stret() when invoking the oracle.
 *
 * Build & run:
 *   clang -O3 -Wall -Wextra -Werror -fno-builtin -pthread \
 *         test_apple_libm_extra.c apple_libm_extra.c -lm -o test_apple_libm_extra \
 *         && ./test_apple_libm_extra
 */

#pragma STDC FP_CONTRACT OFF

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple_libm_extra.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static float (*volatile p_logf)(float)         = logf;
static float (*volatile p_sinf)(float)         = sinf;
static float (*volatile p_cosf)(float)         = cosf;
static float (*volatile p_exp2f)(float)        = exp2f;
static float (*volatile p_tanf)(float)         = tanf;
static float (*volatile p_hypotf)(float, float)= hypotf;
static float (*volatile p_powf)(float, float)  = powf;

/* =========================================================================
 * 1. Exhaustive 2^32 sweep: cr_logf, cr_cosf, cr_sinf, cr_exp2f, cr_tanf,
 *                           cr_powf(2, y), cr_powf(10, y)
 * ========================================================================= */
typedef struct {
    uint64_t start, end;
    uint64_t d_log, d_cos, d_sin, d_sin_lo, d_p2, d_p10, d_exp2, d_tan;
} ExhArg;

static void *exh_worker(void *arg) {
    ExhArg *a = (ExhArg *)arg;
    uint64_t dl = 0, dc = 0, ds = 0, dslo = 0, dp2 = 0, dp10 = 0, de2 = 0, dt = 0;
    for (uint64_t u = a->start; u < a->end; u++) {
        uint32_t ux = (uint32_t)u;
        float x = u2f(ux);
        if (f2u(cr_logf(x)) != f2u(p_logf(x))) dl++;
        if (f2u(cr_cosf(x)) != f2u(p_cosf(x))) dc++;
        if (f2u(cr_sinf(x)) != f2u(p_sinf(x))) {
            ds++;
            if ((ux & 0x7fffffffu) < 0x60800000u) dslo++; /* |x| < 2^66 (~7.4e19) */
        }
        if (f2u(cr_powf(2.0f,  x)) != f2u(p_powf(2.0f,  x))) dp2++;
        if (f2u(cr_powf(10.0f, x)) != f2u(p_powf(10.0f, x))) dp10++;
        if (f2u(cr_exp2f(x)) != f2u(p_exp2f(x))) de2++;
        if (f2u(cr_tanf(x))  != f2u(p_tanf(x)))  dt++;
    }
    a->d_log = dl; a->d_cos = dc; a->d_sin = ds; a->d_sin_lo = dslo;
    a->d_p2 = dp2; a->d_p10 = dp10; a->d_exp2 = de2; a->d_tan = dt;
    return NULL;
}

static int test_exhaustive_2p32(void) {
    const int NT = 8;
    pthread_t th[8];
    ExhArg args[8];
    uint64_t total = 1ULL << 32;
    uint64_t chunk = total / (uint64_t)NT;
    for (int i = 0; i < NT; i++) {
        args[i].start = (uint64_t)i * chunk;
        args[i].end   = (uint64_t)(i + 1) * chunk;
        pthread_create(&th[i], NULL, exh_worker, &args[i]);
    }
    uint64_t dl = 0, dc = 0, ds = 0, dslo = 0, dp2 = 0, dp10 = 0, de2 = 0, dt = 0;
    for (int i = 0; i < NT; i++) {
        pthread_join(th[i], NULL);
        dl += args[i].d_log; dc += args[i].d_cos;
        ds += args[i].d_sin; dslo += args[i].d_sin_lo;
        dp2 += args[i].d_p2; dp10 += args[i].d_p10;
        de2 += args[i].d_exp2; dt += args[i].d_tan;
    }
    printf("[cr_logf         2^32] diffs = %llu / 4,294,967,296 -> %s\n",
           (unsigned long long)dl, dl == 0 ? "PASS (0 ULP)" : "FAIL");
    printf("[cr_cosf         2^32] diffs = %llu / 4,294,967,296 -> %s\n",
           (unsigned long long)dc, dc == 0 ? "PASS (0 ULP)" : "FAIL");
    printf("[cr_sinf         2^32] diffs = %llu / 4,294,967,296 (|x|<7.4e19: %llu) -> %s\n",
           (unsigned long long)ds, (unsigned long long)dslo,
           (dslo == 0 && ds <= 4) ? "PASS" : "FAIL");
    printf("[cr_powf(2, y)   2^32] diffs = %llu / 4,294,967,296 -> %s\n",
           (unsigned long long)dp2, dp2 == 0 ? "PASS (0 ULP)" : "FAIL");
    printf("[cr_powf(10, y)  2^32] diffs = %llu / 4,294,967,296 -> %s\n",
           (unsigned long long)dp10, dp10 == 0 ? "PASS (0 ULP)" : "FAIL");
    printf("[cr_exp2f        2^32] diffs = %llu / 4,294,967,296 -> %s\n",
           (unsigned long long)de2, de2 == 0 ? "PASS (0 ULP)" : "FAIL");
    printf("[cr_tanf         2^32] diffs = %llu / 4,294,967,296 -> %s\n",
           (unsigned long long)dt, dt == 0 ? "PASS (0 ULP)" : "FAIL");
    return (dl == 0 && dc == 0 && dslo == 0 && ds <= 4 &&
            dp2 == 0 && dp10 == 0 && de2 == 0 && dt == 0) ? 0 : 1;
}

/* =========================================================================
 * 2. cr_hypotf special matrix + 10M randomized stress
 * ========================================================================= */
static int test_hypotf(void) {
    const uint32_t sv[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu,
        0x00800000u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu,
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u,
        0x7fc12345u, 0xffc12345u, 0x7fa12345u, 0xffa12345u,
        0x7fc99999u, 0xffa99999u
    };
    const int n = (int)(sizeof(sv) / sizeof(sv[0]));
    int d_spec = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float x = u2f(sv[i]), y = u2f(sv[j]);
            if (f2u(cr_hypotf(x, y)) != f2u(p_hypotf(x, y))) d_spec++;
        }
    }

    uint64_t s = 0x9876543210abcdefULL;
    int d_rand = 0;
    const int N_RAND = 10000000;
    for (int i = 0; i < N_RAND; i++) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t r1 = (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t r2 = (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
        uint32_t ux, uy;
        if ((i & 3) == 0) {
            uint32_t exp = (r1 % 254u) << 23;
            ux = exp | (r1 & 0x7fffffu);
            uy = exp | (r2 & 0x7fffffu);
        } else if ((i & 3) == 1) {
            ux = r1 & 0x00ffffffu;
            uy = r2 & 0x00ffffffu;
        } else {
            ux = r1 & 0x7f7fffffu;
            uy = r2 & 0x7f7fffffu;
        }
        if (i & 8)  ux |= 0x80000000u;
        if (i & 16) uy |= 0x80000000u;
        float x = u2f(ux), y = u2f(uy);
        if (f2u(cr_hypotf(x, y)) != f2u(p_hypotf(x, y))) d_rand++;
    }
    printf("[cr_hypotf   specials] diffs = %d / %d -> %s\n",
           d_spec, n * n, d_spec == 0 ? "PASS (0 ULP)" : "FAIL");
    printf("[cr_hypotf 10M stress] diffs = %d / %d -> %s\n",
           d_rand, N_RAND, d_rand == 0 ? "PASS (0 ULP)" : "FAIL");
    return (d_spec == 0 && d_rand == 0) ? 0 : 1;
}

/* =========================================================================
 * 3. General cr_powf(x, y) special matrix + 10M randomized stress
 * ========================================================================= */
static int test_powf_general(void) {
    const uint32_t sv[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
        0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u, 0x3fc00000u, 0xbfc00000u,
        0x40000000u, 0xc0000000u, 0x40400000u, 0xc0400000u, 0x4b000000u, 0x4b000001u,
        0x4b800000u, 0xcb000001u, 0x7f7fffffu, 0xff7fffffu,
        0x7f800000u, 0xff800000u, 0x7fc12345u, 0xffc12345u, 0x7fa12345u, 0xffa12345u
    };
    const int n = (int)(sizeof(sv) / sizeof(sv[0]));
    int d_spec = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float x = u2f(sv[i]), y = u2f(sv[j]);
            if (f2u(cr_powf(x, y)) != f2u(p_powf(x, y))) d_spec++;
        }
    }

    uint64_t s = 0xabcdef1234567891ULL;
    int d_rand = 0;
    const int N_RAND = 10000000;
    for (int i = 0; i < N_RAND; i++) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t ux = (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
        if ((i & 3) != 0) ux &= 0x7fffffffu;
        if ((ux & 0x7f800000u) == 0x7f800000u) ux ^= 0x10000000u;
        float x = u2f(ux);
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t ry = (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
        float y;
        if (ux >> 31) {
            int k = (int)(ry % 200u) - 100;
            y = ((i & 7) == 0) ? ((float)k + 0.5f) : (float)k;
        } else {
            double lx = log2(fabs((double)x) + 1e-45);
            double ymax = 160.0 / (fabs(lx) + 0.05);
            if (ymax > 1000.0) ymax = 1000.0;
            y = (float)((((double)ry / 4294967296.0) * 2.0 - 1.0) * ymax);
        }
        if (f2u(cr_powf(x, y)) != f2u(p_powf(x, y))) d_rand++;
    }
    printf("[cr_powf     specials] diffs = %d / %d -> %s\n",
           d_spec, n * n, d_spec == 0 ? "PASS (0 ULP)" : "FAIL");
    printf("[cr_powf   10M stress] diffs = %d / %d -> %s\n",
           d_rand, N_RAND, d_rand == 0 ? "PASS (0 ULP)" : "FAIL");
    return (d_spec == 0 && d_rand == 0) ? 0 : 1;
}

int main(void) {
    int fail = 0;
    fail |= test_hypotf();
    fail |= test_powf_general();
    fail |= test_exhaustive_2p32();
    printf("\nOVERALL test_apple_libm_extra: %s\n", fail == 0 ? "ALL PASS" : "FAILED");
    return fail;
}
