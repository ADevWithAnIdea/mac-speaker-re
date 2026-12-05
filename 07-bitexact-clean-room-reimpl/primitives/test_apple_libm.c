/*
 * test_apple_libm.c — Exhaustive (all 2^32 = 4,294,967,296 IEEE-754 float32
 * bit patterns) verification harness for apple_libm.c against macOS
 * libSystem.B.dylib (<math.h>) and Accelerate vecLib (vvtanhf).
 *
 * Build & run:
 *   clang -std=c99 -O3 -Wall -Wextra -Werror -pthread \
 *       apple_libm.c test_apple_libm.c -framework Accelerate -lm -o test_apple_libm
 *   ./test_apple_libm
 */

#include "apple_libm.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct {
    uint64_t start;
    uint64_t end;
    int which; /* 0=expf, 1=tanhf, 2=vvtanhf, 3=log10f */
    uint64_t diffs_oracle;
    uint64_t diffs_gt1;
    uint64_t diffs_f64ref;
    double max_ulp;
    uint32_t first_u[5];
    uint32_t first_got[5];
    uint32_t first_ref[5];
    int nf;
} WorkerArg;

static void *verify_worker(void *p) {
    WorkerArg *a = (WorkerArg *)p;
    uint64_t d_ora = 0, d_gt1 = 0, d_ref = 0;
    double max_ulp = 0.0;
    int nf = 0;

    if (a->which == 0) {
        for (uint64_t u = a->start; u < a->end; u++) {
            float x = u2f((uint32_t)u);
            uint32_t ug = f2u(cr_expf(x));
            uint32_t ur = f2u(expf(x));
            if (ug != ur) {
                d_ora++;
                if (nf < 5) { a->first_u[nf] = (uint32_t)u; a->first_got[nf] = ug; a->first_ref[nf] = ur; nf++; }
            }
        }
    } else if (a->which == 1) {
        for (uint64_t u = a->start; u < a->end; u++) {
            float x = u2f((uint32_t)u);
            uint32_t ug = f2u(cr_tanhf(x));
            uint32_t ur = f2u(tanhf(x));
            if (ug != ur) {
                d_ora++;
                if (nf < 5) { a->first_u[nf] = (uint32_t)u; a->first_got[nf] = ug; a->first_ref[nf] = ur; nf++; }
            }
        }
    } else if (a->which == 2) {
        const int CHUNK = 32768;
        float *in = (float *)malloc((size_t)CHUNK * sizeof(float));
        float *out_ref = (float *)malloc((size_t)CHUNK * sizeof(float));
        float *out_cr  = (float *)malloc((size_t)CHUNK * sizeof(float));
        for (uint64_t u = a->start; u < a->end; u += (uint64_t)CHUNK) {
            int k = (a->end - u < (uint64_t)CHUNK) ? (int)(a->end - u) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f((uint32_t)(u + (uint64_t)i));
            vvtanhf(out_ref, in, &k);
            cr_vvtanhf(out_cr, in, &k);
            if (memcmp(out_cr, out_ref, (size_t)k * sizeof(float)) != 0) {
                for (int i = 0; i < k; i++) {
                    uint32_t ug = f2u(out_cr[i]), ur = f2u(out_ref[i]);
                    if (ug != ur) {
                        d_ora++;
                        if (nf < 5) { a->first_u[nf] = (uint32_t)(u + (uint64_t)i); a->first_got[nf] = ug; a->first_ref[nf] = ur; nf++; }
                    }
                }
            }
        }
        free(in); free(out_ref); free(out_cr);
    } else if (a->which == 3) {
        for (uint64_t u = a->start; u < a->end; u++) {
            float x = u2f((uint32_t)u);
            float g = cr_log10f(x);
            float r = log10f(x);
            uint32_t ug = f2u(g), ur = f2u(r);
            if (ug != ur) {
                d_ora++;
                if (u >= 1 && u < 0x7f800000ULL) {
                    int32_t du = (int32_t)ug - (int32_t)ur;
                    if (du < -1 || du > 1) d_gt1++;
                    double exact = log10((double)x);
                    int eb = (int)((ur >> 23) & 0xffu);
                    double ulp = ldexp(1.0, eb - 127 - 23);
                    double e = fabs((double)r - exact) / ulp;
                    if (e > max_ulp) max_ulp = e;
                } else {
                    d_gt1++;
                    if (nf < 5) { a->first_u[nf] = (uint32_t)u; a->first_got[nf] = ug; a->first_ref[nf] = ur; nf++; }
                }
            }
            if (u >= 1 && u < 0x7f800000ULL) {
                float f64r = (float)log10((double)x);
                if (ug != f2u(f64r)) {
                    d_ref++;
                    if (nf < 5) { a->first_u[nf] = (uint32_t)u; a->first_got[nf] = ug; a->first_ref[nf] = f2u(f64r); nf++; }
                }
            }
        }
    }

    a->diffs_oracle = d_ora;
    a->diffs_gt1 = d_gt1;
    a->diffs_f64ref = d_ref;
    a->max_ulp = max_ulp;
    a->nf = nf;
    return NULL;
}

static int run_exhaustive(const char *name, int which, uint64_t max_allowed_oracle_diffs) {
    enum { NT = 8 };
    pthread_t th[NT];
    WorkerArg args[NT];
    uint64_t span = (1ULL << 32) / NT;
    for (int i = 0; i < NT; i++) {
        memset(&args[i], 0, sizeof(args[i]));
        args[i].start = (uint64_t)i * span;
        args[i].end = (i == NT - 1) ? (1ULL << 32) : (uint64_t)(i + 1) * span;
        args[i].which = which;
        pthread_create(&th[i], NULL, verify_worker, &args[i]);
    }
    uint64_t d_ora = 0, d_gt1 = 0, d_ref = 0;
    double max_ulp = 0.0;
    for (int i = 0; i < NT; i++) {
        pthread_join(th[i], NULL);
        d_ora += args[i].diffs_oracle;
        d_gt1 += args[i].diffs_gt1;
        d_ref += args[i].diffs_f64ref;
        if (args[i].max_ulp > max_ulp) max_ulp = args[i].max_ulp;
        for (int j = 0; j < args[i].nf; j++) {
            printf("  [%s] DIFF x=0x%08x: got=0x%08x ref=0x%08x\n",
                   name, args[i].first_u[j], args[i].first_got[j], args[i].first_ref[j]);
        }
    }
    int ok = (d_ora <= max_allowed_oracle_diffs) && (d_gt1 == 0) && (d_ref == 0);
    if (which == 3) {
        printf("[%s] %-12s ALL 2^32 (4,294,967,296): vs_f64ref=%llu diffs | vs_oracle=%llu diffs (gt1=%llu, oracle_max_ulp=%.6f)\n",
               ok ? "PASS" : "FAIL", name, (unsigned long long)d_ref,
               (unsigned long long)d_ora, (unsigned long long)d_gt1, max_ulp);
    } else {
        printf("[%s] %-12s ALL 2^32 (4,294,967,296): diffs = %llu (0 ULP, memcmp == 0)\n",
               ok ? "PASS" : "FAIL", name, (unsigned long long)d_ora);
    }
    return ok ? 0 : 1;
}

static int test_vvtanhf_inplace_and_lengths(void) {
    float orig[67], buf_cr[67], buf_ref[67];
    for (int i = 0; i < 67; i++) {
        orig[i] = -3.0f + 0.0913f * (float)i;
    }
    int lens[] = {0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 67};
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        int n = lens[li];
        memcpy(buf_cr, orig, sizeof(orig));
        memcpy(buf_ref, orig, sizeof(orig));
        cr_vvtanhf(buf_cr, buf_cr, &n);
        if (n > 0) vvtanhf(buf_ref, buf_ref, &n);
        if (memcmp(buf_cr, buf_ref, sizeof(orig)) != 0) {
            printf("[FAIL] cr_vvtanhf in-place mismatch at n=%d\n", n);
            return 1;
        }
    }
    printf("[PASS] cr_vvtanhf   in-place & odd-length (n=0..67): 0 diffs\n");
    return 0;
}

int main(void) {
    int fail = 0;
    fail |= run_exhaustive("cr_expf",    0, 0);
    fail |= run_exhaustive("cr_tanhf",   1, 0);
    fail |= run_exhaustive("cr_vvtanhf", 2, 0);
    fail |= test_vvtanhf_inplace_and_lengths();
    fail |= run_exhaustive("cr_log10f",  3, 510);
    printf("\nOverall: %s\n", fail ? "FAILED" : "ALL PASSED");
    return fail;
}
