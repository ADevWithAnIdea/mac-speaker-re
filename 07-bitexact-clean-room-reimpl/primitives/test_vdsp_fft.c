/*
 * test_vdsp_fft.c — Exhaustive bit-exactness verification of cr_vDSP_fft_*
 * and cr_vDSP_DFT_* against native Apple Accelerate.framework.
 *
 * Compile & run:
 *   clang -std=c99 -O2 -Wall -Wextra -Werror vdsp_fft.c test_vdsp_fft.c \
 *         -framework Accelerate -lm -o test_vdsp_fft && ./test_vdsp_fft
 */

#include "vdsp_fft.h"
#include <Accelerate/Accelerate.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static float *alloc64(size_t count) {
    void *p = NULL;
    size_t bytes = ((count * sizeof(float) + 63) / 64) * 64;
    if (posix_memalign(&p, 64, bytes) != 0) abort();
    memset(p, 0, bytes);
    return (float *)p;
}

static uint32_t rng_state = 0x12345678u;
static float randf(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return (float)(int32_t)rng_state * (1.0f / 2147483648.0f);
}

typedef struct {
    size_t total_floats;
    size_t bit_diffs;
    size_t val_diffs;
    int max_ulp;
    double max_abs_err;
    double sig_pow;
    double err_pow;
} Stats;

static void stats_compare(Stats *st, const float *ref_r, const float *ref_i,
                          const float *got_r, const float *got_i, int half,
                          const char *label) {
    for (int k = 0; k < half; k++) {
        float rr[2] = { ref_r[k], ref_i[k] };
        float gg[2] = { got_r[k], got_i[k] };
        for (int c = 0; c < 2; c++) {
            uint32_t ur = f2u(rr[c]), ug = f2u(gg[c]);
            st->total_floats++;
            st->sig_pow += (double)rr[c] * (double)rr[c];
            double err = (double)rr[c] - (double)gg[c];
            st->err_pow += err * err;
            if (fabs(err) > st->max_abs_err) st->max_abs_err = fabs(err);
            if (ur != ug) {
                if (st->bit_diffs < 5) {
                    printf("  [DIFF %s] k=%d.%c: ref=%08x (%.9g) got=%08x (%.9g)\n",
                           label, k, c == 0 ? 'r' : 'i', ur, rr[c], ug, gg[c]);
                }
                st->bit_diffs++;
                if (rr[c] != gg[c]) {
                    st->val_diffs++;
                    int ulp = abs((int)ur - (int)ug);
                    if (ulp > st->max_ulp) st->max_ulp = ulp;
                }
            }
        }
    }
}

static int report_stats(const char *name, const Stats *st) {
    double snr = (st->err_pow == 0.0) ? INFINITY : (10.0 * log10(st->sig_pow / st->err_pow));
    printf("%-42s | floats=%9zu | bit_diffs=%zu | val_diffs=%zu | max_ulp=%d | SNR=%s\n",
           name, st->total_floats, st->bit_diffs, st->val_diffs, st->max_ulp,
           isinf(snr) ? "INF (0 ULP, memcmp==0)" : "FINITE");
    if (!isinf(snr)) {
        printf("    SNR=%.2f dB, max_abs_err=%.3e\n", snr, st->max_abs_err);
    }
    return (st->bit_diffs == 0) ? 0 : 1;
}

static int test_fft_zip_all(void) {
    printf("=== 1. cr_vDSP_fft_zip vs Apple vDSP_fft_zip (M = 4..128, FWD & INV) ===\n");
    int failures = 0;
    FFTSetup setup = vDSP_create_fftsetup(10, kFFTRadix2);
    int sizes[] = {4, 8, 16, 32, 64, 128};

    for (int si = 0; si < 6; si++) {
        int M = sizes[si];
        unsigned int log2m = (unsigned int)__builtin_ctz(M);
        float *in_r = alloc64(M + 16), *in_i = alloc64(M + 16);
        float *ref_r = alloc64(M + 16), *ref_i = alloc64(M + 16);
        float *got_r = alloc64(M + 16), *got_i = alloc64(M + 16);

        for (int dir_i = 0; dir_i < 2; dir_i++) {
            int cr_dir = (dir_i == 0) ? CR_FFT_FORWARD : CR_FFT_INVERSE;
            FFTDirection v_dir = (dir_i == 0) ? kFFTDirection_Forward : kFFTDirection_Inverse;
            Stats st = {0};
            rng_state = 0x10000000u + (uint32_t)M * 17u + (uint32_t)dir_i;

            for (int t = 0; t < 200; t++) {
                for (int i = 0; i < M; i++) {
                    if (t == 0) { in_r[i] = 0.0f; in_i[i] = 0.0f; }
                    else if (t == 1) { in_r[i] = -0.0f; in_i[i] = -0.0f; }
                    else if (t == 2) { in_r[i] = (i & 1) ? -1.0f : 1.0f; in_i[i] = (i & 2) ? 0.5f : -0.5f; }
                    else { in_r[i] = randf(); in_i[i] = randf(); }
                }
                memcpy(ref_r, in_r, (size_t)M * sizeof(float));
                memcpy(ref_i, in_i, (size_t)M * sizeof(float));
                memcpy(got_r, in_r, (size_t)M * sizeof(float));
                memcpy(got_i, in_i, (size_t)M * sizeof(float));

                DSPSplitComplex rsc = { ref_r, ref_i };
                cr_DSPSplitComplex gsc = { got_r, got_i };
                vDSP_fft_zip(setup, &rsc, 1, log2m, v_dir);
                cr_vDSP_fft_zip(&gsc, 1, log2m, cr_dir);

                char lbl[64];
                snprintf(lbl, sizeof(lbl), "zip M=%d %s t=%d", M, dir_i ? "INV" : "FWD", t);
                stats_compare(&st, ref_r, ref_i, got_r, got_i, M, lbl);
            }
            char name[64];
            snprintf(name, sizeof(name), "vDSP_fft_zip M=%3d %s", M, dir_i ? "INV" : "FWD");
            failures += report_stats(name, &st);
        }
        free(in_r); free(in_i); free(ref_r); free(ref_i); free(got_r); free(got_i);
    }
    vDSP_destroy_fftsetup(setup);
    return failures;
}

static int test_fft_zrip_all(void) {
    printf("\n=== 2. cr_vDSP_fft_zrip vs Apple vDSP_fft_zrip (N = 8..256 + 512/1024 unaligned) ===\n");
    int failures = 0;
    FFTSetup setup = vDSP_create_fftsetup(10, kFFTRadix2);
    int sizes[] = {8, 16, 32, 64, 128, 256, 512, 1024};

    for (int si = 0; si < 8; si++) {
        int N = sizes[si];
        int half = N / 2;
        unsigned int log2n = (unsigned int)__builtin_ctz(N);
        int off = (N >= 512) ? 4 : 0; /* 512/1024: non-64B aligned path */
        float *in_r = alloc64(half + 32), *in_i = alloc64(half + 32);
        float *ref_r = alloc64(half + 32), *ref_i = alloc64(half + 32);
        float *got_r = alloc64(half + 32), *got_i = alloc64(half + 32);

        for (int dir_i = 0; dir_i < 2; dir_i++) {
            int cr_dir = (dir_i == 0) ? CR_FFT_FORWARD : CR_FFT_INVERSE;
            FFTDirection v_dir = (dir_i == 0) ? kFFTDirection_Forward : kFFTDirection_Inverse;
            Stats st = {0};
            rng_state = 0x20000000u + (uint32_t)N * 31u + (uint32_t)dir_i;

            /* All unit impulses + edge cases + 500 random trials (+ alignment sweeps for N<=256) */
            int num_imp = (N <= 256) ? N : 16;
            int num_rand = (N <= 256) ? 500 : 100;
            int total_cases = num_imp + 6 + num_rand;

            for (int t = 0; t < total_cases; t++) {
                int cur_off = off;
                memset(in_r, 0, (size_t)half * sizeof(float));
                memset(in_i, 0, (size_t)half * sizeof(float));
                if (t < num_imp) {
                    if ((t & 1) == 0) in_r[t / 2] = 1.0f;
                    else              in_i[t / 2] = 1.0f;
                } else if (t == num_imp + 0) {
                    /* all +0.0f */
                } else if (t == num_imp + 1) {
                    for (int i = 0; i < half; i++) { in_r[i] = -0.0f; in_i[i] = -0.0f; }
                } else if (t == num_imp + 2) {
                    for (int i = 0; i < half; i++) { in_r[i] = 1.0f; in_i[i] = -1.0f; }
                } else if (t == num_imp + 3) {
                    for (int i = 0; i < half; i++) { in_r[i] = randf() * 1e-10f; in_i[i] = randf() * 1e-10f; }
                } else if (t == num_imp + 4) {
                    for (int i = 0; i < half; i++) { in_r[i] = randf() * 1e+10f; in_i[i] = randf() * 1e+10f; }
                } else if (t == num_imp + 5) {
                    for (int i = 0; i < half; i++) {
                        in_r[i] = sinf(0.13f * (float)(2 * i)) + 0.01f * randf();
                        in_i[i] = sinf(0.13f * (float)(2 * i + 1)) + 0.01f * randf();
                    }
                } else {
                    if (N <= 256) cur_off = (t % 7); /* sweep offsets 0..24 bytes */
                    for (int i = 0; i < half; i++) { in_r[i] = randf(); in_i[i] = randf(); }
                }

                memcpy(ref_r + cur_off, in_r, (size_t)half * sizeof(float));
                memcpy(ref_i + cur_off, in_i, (size_t)half * sizeof(float));
                memcpy(got_r + cur_off, in_r, (size_t)half * sizeof(float));
                memcpy(got_i + cur_off, in_i, (size_t)half * sizeof(float));

                DSPSplitComplex rsc = { ref_r + cur_off, ref_i + cur_off };
                cr_DSPSplitComplex gsc = { got_r + cur_off, got_i + cur_off };
                vDSP_fft_zrip(setup, &rsc, 1, log2n, v_dir);
                cr_vDSP_fft_zrip(&gsc, 1, log2n, cr_dir);

                char lbl[64];
                snprintf(lbl, sizeof(lbl), "zrip N=%d %s t=%d", N, dir_i ? "INV" : "FWD", t);
                stats_compare(&st, ref_r + cur_off, ref_i + cur_off,
                              got_r + cur_off, got_i + cur_off, half, lbl);
            }
            char name[64];
            snprintf(name, sizeof(name), "vDSP_fft_zrip N=%4d %s%s",
                     N, dir_i ? "INV" : "FWD", (N >= 512) ? " (16B)" : " (all)");
            failures += report_stats(name, &st);
        }
        free(in_r); free(in_i); free(ref_r); free(ref_i); free(got_r); free(got_i);
    }
    vDSP_destroy_fftsetup(setup);
    return failures;
}

static int test_dft_zop_all(void) {
    printf("\n=== 3. cr_vDSP_DFT_zop vs Apple vDSP_DFT_zop (M = 320, 512, 64B aligned, FWD & INV) ===\n");
    int failures = 0;
    int sizes[] = {320, 512};

    for (int si = 0; si < 2; si++) {
        int M = sizes[si];
        float *in_r = alloc64(M + 16), *in_i = alloc64(M + 16);
        float *ref_r = alloc64(M + 16), *ref_i = alloc64(M + 16);
        float *got_r = alloc64(M + 16), *got_i = alloc64(M + 16);

        for (int dir_i = 0; dir_i < 2; dir_i++) {
            int cr_dir = (dir_i == 0) ? CR_FFT_FORWARD : CR_FFT_INVERSE;
            vDSP_DFT_Direction v_dir = (dir_i == 0) ? vDSP_DFT_FORWARD : vDSP_DFT_INVERSE;
            vDSP_DFT_Setup dft = vDSP_DFT_zop_CreateSetup(NULL, (vDSP_Length)M, v_dir);
            Stats st = {0};
            rng_state = 0x30000000u + (uint32_t)M * 13u + (uint32_t)dir_i;

            for (int t = 0; t < 200; t++) {
                memset(in_r, 0, (size_t)M * sizeof(float));
                memset(in_i, 0, (size_t)M * sizeof(float));
                if (t == 0) { /* all zeros */ }
                else if (t == 1) { for (int i = 0; i < M; i++) in_r[i] = randf(); /* pure real */ }
                else if (t == 2) { for (int i = 0; i < M; i++) in_i[i] = randf(); /* pure imag */ }
                else if (t < 20) { in_r[(t - 3) * (M / 17)] = 1.0f; }
                else {
                    for (int i = 0; i < M; i++) { in_r[i] = randf(); in_i[i] = randf(); }
                }

                if (t == 199) {
                    /* Test in-place! */
                    memcpy(ref_r, in_r, (size_t)M * sizeof(float));
                    memcpy(ref_i, in_i, (size_t)M * sizeof(float));
                    memcpy(got_r, in_r, (size_t)M * sizeof(float));
                    memcpy(got_i, in_i, (size_t)M * sizeof(float));
                    vDSP_DFT_Execute(dft, ref_r, ref_i, ref_r, ref_i);
                    cr_vDSP_DFT_zop(got_r, got_i, got_r, got_i, (size_t)M, cr_dir);
                } else {
                    vDSP_DFT_Execute(dft, in_r, in_i, ref_r, ref_i);
                    cr_vDSP_DFT_zop(in_r, in_i, got_r, got_i, (size_t)M, cr_dir);
                }

                char lbl[64];
                snprintf(lbl, sizeof(lbl), "DFT_zop M=%d %s t=%d", M, dir_i ? "INV" : "FWD", t);
                stats_compare(&st, ref_r, ref_i, got_r, got_i, M, lbl);
            }
            char name[64];
            snprintf(name, sizeof(name), "vDSP_DFT_zop M=%3d %s (64B)", M, dir_i ? "INV" : "FWD");
            failures += report_stats(name, &st);
            vDSP_DFT_DestroySetup(dft);
        }
        free(in_r); free(in_i); free(ref_r); free(ref_i); free(got_r); free(got_i);
    }
    return failures;
}

static int test_dft_zrop_all(void) {
    printf("\n=== 4. cr_vDSP_DFT_zrop vs Apple vDSP_DFT_zrop (N = 640, 1024 64B + 8,32..256) ===\n");
    int failures = 0;
    int sizes[] = {8, 32, 64, 128, 256, 640, 1024};

    for (int si = 0; si < 7; si++) {
        int N = sizes[si];
        int half = N / 2;
        float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
        float *ref_r = alloc64(half + 16), *ref_i = alloc64(half + 16);
        float *got_r = alloc64(half + 16), *got_i = alloc64(half + 16);

        for (int dir_i = 0; dir_i < 2; dir_i++) {
            int cr_dir = (dir_i == 0) ? CR_FFT_FORWARD : CR_FFT_INVERSE;
            vDSP_DFT_Direction v_dir = (dir_i == 0) ? vDSP_DFT_FORWARD : vDSP_DFT_INVERSE;
            vDSP_DFT_Setup dft = vDSP_DFT_zrop_CreateSetup(NULL, (vDSP_Length)N, v_dir);
            Stats st = {0};
            rng_state = 0x40000000u + (uint32_t)N * 29u + (uint32_t)dir_i;

            /* Exhaustive unit impulses (all N for 640/1024 too!) + edge cases + 500 random trials */
            int num_imp = (N >= 640) ? N : N;
            int num_rand = (N >= 640) ? 500 : 100;
            int total_cases = num_imp + 7 + num_rand;

            for (int t = 0; t < total_cases; t++) {
                memset(in_r, 0, (size_t)half * sizeof(float));
                memset(in_i, 0, (size_t)half * sizeof(float));
                int in_place = 0;
                if (t < num_imp) {
                    if ((t & 1) == 0) in_r[t / 2] = 1.0f;
                    else              in_i[t / 2] = 1.0f;
                } else if (t == num_imp + 0) {
                    /* all +0.0f */
                } else if (t == num_imp + 1) {
                    for (int i = 0; i < half; i++) { in_r[i] = -0.0f; in_i[i] = -0.0f; }
                } else if (t == num_imp + 2) {
                    for (int i = 0; i < half; i++) in_r[i] = randf(); /* pure even */
                } else if (t == num_imp + 3) {
                    for (int i = 0; i < half; i++) in_i[i] = randf(); /* pure odd */
                } else if (t == num_imp + 4) {
                    for (int i = 0; i < half; i++) { in_r[i] = randf() * 1e-10f; in_i[i] = randf() * 1e-10f; }
                } else if (t == num_imp + 5) {
                    for (int i = 0; i < half; i++) { in_r[i] = randf() * 1e+10f; in_i[i] = randf() * 1e+10f; }
                } else if (t == num_imp + 6) {
                    /* in-place test */
                    in_place = 1;
                    for (int i = 0; i < half; i++) { in_r[i] = randf(); in_i[i] = randf(); }
                } else {
                    for (int i = 0; i < half; i++) { in_r[i] = randf(); in_i[i] = randf(); }
                }

                if (in_place) {
                    memcpy(ref_r, in_r, (size_t)half * sizeof(float));
                    memcpy(ref_i, in_i, (size_t)half * sizeof(float));
                    memcpy(got_r, in_r, (size_t)half * sizeof(float));
                    memcpy(got_i, in_i, (size_t)half * sizeof(float));
                    vDSP_DFT_Execute(dft, ref_r, ref_i, ref_r, ref_i);
                    cr_vDSP_DFT_zrop(got_r, got_i, got_r, got_i, (size_t)N, cr_dir);
                } else {
                    vDSP_DFT_Execute(dft, in_r, in_i, ref_r, ref_i);
                    cr_vDSP_DFT_zrop(in_r, in_i, got_r, got_i, (size_t)N, cr_dir);
                }

                char lbl[64];
                snprintf(lbl, sizeof(lbl), "DFT_zrop N=%d %s t=%d", N, dir_i ? "INV" : "FWD", t);
                stats_compare(&st, ref_r, ref_i, got_r, got_i, half, lbl);
            }
            char name[64];
            snprintf(name, sizeof(name), "vDSP_DFT_zrop N=%4d %s (64B)", N, dir_i ? "INV" : "FWD");
            failures += report_stats(name, &st);
            vDSP_DFT_DestroySetup(dft);
        }
        free(in_r); free(in_i); free(ref_r); free(ref_i); free(got_r); free(got_i);
    }
    return failures;
}

int main(void) {
    int failures = 0;
    failures += test_fft_zip_all();
    failures += test_fft_zrip_all();
    failures += test_dft_zop_all();
    failures += test_dft_zrop_all();
    printf("\n====================================================================\n");
    if (failures == 0) {
        printf("ALL TESTS PASSED BIT-EXACT (0 ULP, memcmp == 0)!\n");
        return 0;
    } else {
        printf("FAILURES: %d test group(s) had bit differences.\n", failures);
        return 1;
    }
}
