/* Exhaustive fingerprint matcher for XTC Mix=0% (h = delta[d]) across all vDSP FFT/DFT APIs, sizes, and offsets! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void mul_zrop(const DSPSplitComplex *A, const DSPSplitComplex *B, DSPSplitComplex *C, size_t n2, int use_zvmul) {
    if (use_zvmul) {
        vDSP_zvmul(A, 1, B, 1, C, 1, n2, 1);
    } else {
        for (size_t k = 1; k < n2; k++) {
            float ar = A->realp[k], ai = A->imagp[k];
            float br = B->realp[k], bi = B->imagp[k];
            C->realp[k] = ar * br - ai * bi;
            C->imagp[k] = ar * bi + ai * br;
        }
    }
    C->realp[0] = A->realp[0] * B->realp[0];
    C->imagp[0] = A->imagp[0] * B->imagp[0];
}

/* Returns number of exact bit matches out of 512 against ref512 */
static int count_exact(const float *a, const float *b, size_t n) {
    int eq = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua == ub) eq++;
    }
    return eq;
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

void sweep_dft_match(const float *ref512, size_t delay, size_t N) {
    size_t N2 = N / 2;
    float *tmp = calloc(N, sizeof(float));
    float *hr = calloc(N2, sizeof(float)), *hi = calloc(N2, sizeof(float));
    float *Hr = calloc(N2, sizeof(float)), *Hi = calloc(N2, sizeof(float));
    float *xr = calloc(N2, sizeof(float)), *xi = calloc(N2, sizeof(float));
    float *Xr = calloc(N2, sizeof(float)), *Xi = calloc(N2, sizeof(float));
    float *Yr = calloc(N2, sizeof(float)), *Yi = calloc(N2, sizeof(float));
    float *yr = calloc(N2, sizeof(float)), *yi = calloc(N2, sizeof(float));
    float *out = calloc(N, sizeof(float));
    float *out_s = calloc(512, sizeof(float));

    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    if (fwd && inv) {
        size_t test_offs[6] = {0, 96, 128, N - 512, 512 < N ? 512 : 0, 64};
        for (int oi = 0; oi < 6; oi++) {
            size_t xoff = test_offs[oi];
            if (xoff + 512 > N) continue;
            for (int sc = 0; sc < 3; sc++) {
                for (int zm = 0; zm < 2; zm++) {
                    for (int h_flip = 0; h_flip < 2; h_flip++) {
                        memset(tmp, 0, N * sizeof(float));
                        tmp[delay] = 1.0f;
                        DSPSplitComplex hs = {hr, hi}, Hs = {Hr, Hi};
                        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
                        vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);

                        float inv4N = 1.0f / (float)(4 * N);
                        float inv2N = 1.0f / (float)(2 * N);
                        if (sc == 1) {
                            vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2);
                            vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
                        } else if (sc == 2) {
                            float half = 0.5f;
                            vDSP_vsmul(Hr, 1, &half, Hr, 1, N2);
                            vDSP_vsmul(Hi, 1, &half, Hi, 1, N2);
                        }

                        memset(tmp, 0, N * sizeof(float));
                        tmp[xoff] = 1.0f;
                        DSPSplitComplex xs = {xr, xi}, Xs = {Xr, Xi}, Ys = {Yr, Yi}, ys = {yr, yi};
                        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
                        vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

                        if (h_flip == 0) mul_zrop(&Xs, &Hs, &Ys, N2, zm);
                        else mul_zrop(&Hs, &Xs, &Ys, N2, zm);

                        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
                        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);

                        if (sc == 0) vDSP_vsmul(out + xoff, 1, &inv4N, out_s, 1, 512);
                        else if (sc == 2) vDSP_vsmul(out + xoff, 1, &inv2N, out_s, 1, 512);
                        else memcpy(out_s, out + xoff, 512 * sizeof(float));

                        int eq = count_exact(ref512, out_s, 512);
                        float mx = max_abs_diff(ref512, out_s, 512);
                        if (eq > 5 || mx < 1e-9f) {
                            printf("  DFT_zrop N=%zu xoff=%zu sc=%d zm=%d flip=%d -> eq=%d/512 mx=%.3e out[0]=%+.9e\n",
                                   N, xoff, sc, zm, h_flip, eq, mx, out_s[0]);
                        }
                    }
                }
            }
        }
        vDSP_DFT_DestroySetup(inv);
        vDSP_DFT_DestroySetup(fwd);
    }

    /* Also test vDSP_fft_zrip if N is power of 2 */
    if ((N & (N - 1)) == 0) {
        vDSP_Length log2n = 0;
        while ((1ULL << log2n) < N) log2n++;
        FFTSetup setup = vDSP_create_fftsetup(log2n, FFT_RADIX2);
        size_t test_offs[5] = {0, 96, 128, N - 512, 64};
        for (int oi = 0; oi < 5; oi++) {
            size_t xoff = test_offs[oi];
            if (xoff + 512 > N) continue;
            for (int sc = 0; sc < 3; sc++) {
                for (int zm = 0; zm < 2; zm++) {
                    memset(tmp, 0, N * sizeof(float));
                    tmp[delay] = 1.0f;
                    DSPSplitComplex Hs = {Hr, Hi}, Xs = {Xr, Xi}, Ys = {Yr, Yi};
                    vDSP_ctoz((const DSPComplex *)tmp, 2, &Hs, 1, N2);
                    vDSP_fft_zrip(setup, &Hs, 1, log2n, FFT_FORWARD);

                    float inv4N = 1.0f / (float)(4 * N);
                    float inv2N = 1.0f / (float)(2 * N);
                    if (sc == 1) {
                        vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2);
                        vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
                    } else if (sc == 2) {
                        float half = 0.5f;
                        vDSP_vsmul(Hr, 1, &half, Hr, 1, N2);
                        vDSP_vsmul(Hi, 1, &half, Hi, 1, N2);
                    }

                    memset(tmp, 0, N * sizeof(float));
                    tmp[xoff] = 1.0f;
                    vDSP_ctoz((const DSPComplex *)tmp, 2, &Xs, 1, N2);
                    vDSP_fft_zrip(setup, &Xs, 1, log2n, FFT_FORWARD);

                    mul_zrop(&Xs, &Hs, &Ys, N2, zm);
                    vDSP_fft_zrip(setup, &Ys, 1, log2n, FFT_INVERSE);
                    vDSP_ztoc(&Ys, 1, (DSPComplex *)out, 2, N2);

                    if (sc == 0) vDSP_vsmul(out + xoff, 1, &inv4N, out_s, 1, 512);
                    else if (sc == 2) vDSP_vsmul(out + xoff, 1, &inv2N, out_s, 1, 512);
                    else memcpy(out_s, out + xoff, 512 * sizeof(float));

                    int eq = count_exact(ref512, out_s, 512);
                    float mx = max_abs_diff(ref512, out_s, 512);
                    if (eq > 5 || mx < 1e-9f) {
                        printf("  fft_zrip N=%zu xoff=%zu sc=%d zm=%d -> eq=%d/512 mx=%.3e out[0]=%+.9e\n",
                               N, xoff, sc, zm, eq, mx, out_s[0]);
                    }
                }
            }
        }
        vDSP_destroy_fftsetup(setup);
    }

    free(tmp); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi);
    free(Yr); free(Yi); free(yr); free(yi);
    free(out); free(out_s);
}
