#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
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
    int32_t s = (int32_t)rng_state;
    return (float)s * (1.0f / 2147483648.0f);
}

static int compare_split(const DSPSplitComplex *a, const DSPSplitComplex *b, int half) {
    int diffs = 0;
    for (int i = 0; i < half; i++) {
        if (f2u(a->realp[i]) != f2u(b->realp[i])) diffs++;
        if (f2u(a->imagp[i]) != f2u(b->imagp[i])) diffs++;
    }
    return diffs;
}

static void test_zrip_invariants(void) {
    printf("=== 1. vDSP_fft_zrip alignment & setup-size dependence ===\n");
    int sizes[] = {8, 16, 32, 64, 128, 256, 512, 1024};
    int nsizes = sizeof(sizes)/sizeof(sizes[0]);
    FFTSetup setup_big = vDSP_create_fftsetup(12, kFFTRadix2);

    for (int si = 0; si < nsizes; si++) {
        int N = sizes[si];
        int half = N / 2;
        int log2n = __builtin_ctz(N);
        FFTSetup setup_exact = vDSP_create_fftsetup(log2n, kFFTRadix2);

        float *in_r = alloc64(half + 32);
        float *in_i = alloc64(half + 32);
        rng_state = 0xCAFE0000u + N;
        for (int i = 0; i < half; i++) {
            in_r[i] = randf();
            in_i[i] = randf();
        }

        for (int dir_i = 0; dir_i < 2; dir_i++) {
            FFTDirection dir = (dir_i == 0) ? kFFTDirection_Forward : kFFTDirection_Inverse;
            float *ref_r = alloc64(half + 32);
            float *ref_i = alloc64(half + 32);
            memcpy(ref_r, in_r, half * sizeof(float));
            memcpy(ref_i, in_i, half * sizeof(float));
            DSPSplitComplex ref = {ref_r, ref_i};
            vDSP_fft_zrip(setup_exact, &ref, 1, log2n, dir);

            // Check setup_big vs setup_exact
            float *b_r = alloc64(half + 32);
            float *b_i = alloc64(half + 32);
            memcpy(b_r, in_r, half * sizeof(float));
            memcpy(b_i, in_i, half * sizeof(float));
            DSPSplitComplex bigc = {b_r, b_i};
            vDSP_fft_zrip(setup_big, &bigc, 1, log2n, dir);
            int d_setup = compare_split(&ref, &bigc, half);

            // Check alignments: offsets 0, 1, 2, 3, 4, 8, 12 floats (0, 4, 8, 12, 16, 32, 48 bytes)
            int offsets[] = {1, 2, 3, 4, 8, 12};
            int align_diffs[6] = {0};
            for (int oi = 0; oi < 6; oi++) {
                int off = offsets[oi];
                memcpy(b_r + off, in_r, half * sizeof(float));
                memcpy(b_i + off, in_i, half * sizeof(float));
                DSPSplitComplex ac = {b_r + off, b_i + off};
                vDSP_fft_zrip(setup_exact, &ac, 1, log2n, dir);
                align_diffs[oi] = compare_split(&ref, &ac, half);
            }

            // Also check zrop (out-of-place) vs zrip (in-place)
            memcpy(b_r, in_r, half * sizeof(float));
            memcpy(b_i, in_i, half * sizeof(float));
            float *out_r = alloc64(half + 32);
            float *out_i = alloc64(half + 32);
            DSPSplitComplex src = {b_r, b_i};
            DSPSplitComplex dst = {out_r, out_i};
            vDSP_fft_zrop(setup_exact, &src, 1, &dst, 1, log2n, dir);
            int d_zrop = compare_split(&ref, &dst, half);

            printf("N=%4d %s: setup_big_diffs=%d zrop_diffs=%d align_diffs(4,8,12,16,32,48B)=(%d,%d,%d,%d,%d,%d)\n",
                   N, dir_i == 0 ? "FWD" : "INV", d_setup, d_zrop,
                   align_diffs[0], align_diffs[1], align_diffs[2],
                   align_diffs[3], align_diffs[4], align_diffs[5]);

            free(ref_r); free(ref_i); free(b_r); free(b_i); free(out_r); free(out_i);
        }
        vDSP_destroy_fftsetup(setup_exact);
        free(in_r); free(in_i);
    }
    vDSP_destroy_fftsetup(setup_big);
}

static void test_dft_zrop_invariants(void) {
    printf("\n=== 2. vDSP_DFT_zrop supported sizes, alignment, vs vDSP_fft_zrip ===\n");
    int sizes[] = {8, 10, 16, 20, 32, 40, 64, 80, 128, 160, 256, 320, 512, 640, 1024};
    int nsizes = sizeof(sizes)/sizeof(sizes[0]);
    FFTSetup fft_setup = vDSP_create_fftsetup(12, kFFTRadix2);

    for (int si = 0; si < nsizes; si++) {
        int N = sizes[si];
        int half = N / 2;
        vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
        vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);
        if (!fwd || !inv) {
            printf("N=%4d: NOT SUPPORTED (fwd=%p, inv=%p)\n", N, (void*)fwd, (void*)inv);
            if (fwd) vDSP_DFT_DestroySetup(fwd);
            if (inv) vDSP_DFT_DestroySetup(inv);
            continue;
        }

        float *in_r = alloc64(half + 32);
        float *in_i = alloc64(half + 32);
        rng_state = 0xBEEF0000u + N;
        for (int i = 0; i < half; i++) {
            in_r[i] = randf();
            in_i[i] = randf();
        }

        for (int dir_i = 0; dir_i < 2; dir_i++) {
            vDSP_DFT_Setup dft = (dir_i == 0) ? fwd : inv;
            float *ref_r = alloc64(half + 32);
            float *ref_i = alloc64(half + 32);
            vDSP_DFT_Execute(dft, in_r, in_i, ref_r, ref_i);

            float *b_r = alloc64(half + 32);
            float *b_i = alloc64(half + 32);
            float *out_r = alloc64(half + 32);
            float *out_i = alloc64(half + 32);

            int offsets[] = {1, 2, 3, 4, 8, 12};
            int align_diffs[6] = {0};
            for (int oi = 0; oi < 6; oi++) {
                int off = offsets[oi];
                memcpy(b_r + off, in_r, half * sizeof(float));
                memcpy(b_i + off, in_i, half * sizeof(float));
                vDSP_DFT_Execute(dft, b_r + off, b_i + off, out_r + off, out_i + off);
                DSPSplitComplex ref = {ref_r, ref_i};
                DSPSplitComplex ac = {out_r + off, out_i + off};
                align_diffs[oi] = compare_split(&ref, &ac, half);
            }

            // Also check in-place vs out-of-place
            memcpy(b_r, in_r, half * sizeof(float));
            memcpy(b_i, in_i, half * sizeof(float));
            vDSP_DFT_Execute(dft, b_r, b_i, b_r, b_i);
            DSPSplitComplex ref = {ref_r, ref_i};
            DSPSplitComplex ipc = {b_r, b_i};
            int d_ip = compare_split(&ref, &ipc, half);

            // Compare against vDSP_fft_zrip if power of 2
            int d_zrip = -1;
            if ((N & (N - 1)) == 0) {
                int log2n = __builtin_ctz(N);
                memcpy(b_r, in_r, half * sizeof(float));
                memcpy(b_i, in_i, half * sizeof(float));
                DSPSplitComplex zc = {b_r, b_i};
                vDSP_fft_zrip(fft_setup, &zc, 1, log2n, dir_i == 0 ? kFFTDirection_Forward : kFFTDirection_Inverse);
                d_zrip = compare_split(&ref, &zc, half);
            }

            printf("N=%4d %s: ip_diffs=%d vs_zrip=%d align_diffs(4,8,12,16,32,48B)=(%d,%d,%d,%d,%d,%d)\n",
                   N, dir_i == 0 ? "FWD" : "INV", d_ip, d_zrip,
                   align_diffs[0], align_diffs[1], align_diffs[2],
                   align_diffs[3], align_diffs[4], align_diffs[5]);

            free(ref_r); free(ref_i); free(b_r); free(b_i); free(out_r); free(out_i);
        }

        vDSP_DFT_DestroySetup(fwd);
        vDSP_DFT_DestroySetup(inv);
        free(in_r); free(in_i);
    }
    vDSP_destroy_fftsetup(fft_setup);
}

int main(void) {
    test_zrip_invariants();
    test_dft_zrop_invariants();
    return 0;
}
