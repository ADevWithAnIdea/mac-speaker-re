#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static volatile float sink;

static void check_libm(int N) {
    int half = N / 2, q = N / 4;
    int log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
    float *r = calloc(half, sizeof(float));
    float *im = calloc(half, sizeof(float));
    im[0] = 1.0f;
    DSPSplitComplex c = {r, im};
    vDSP_fft_zrip(setup, &c, 1, log2n, kFFTDirection_Forward);

    float step_f = (float)(2.0 * M_PI / N);
    int d_sep = 0, d_sc = 0, d_dbl = 0;
    for (int k = 1; k < q; k++) {
        float cr = r[k] * 0.5f, sr = -im[k] * 0.5f;
        volatile float ang = (float)k * step_f;
        float c1 = cosf(ang);
        sink = c1;
        float s1 = sinf(ang);

        float s2, c2;
        __sincosf((float)k * step_f, &s2, &c2);

        float c3 = (float)cos(2.0 * M_PI * k / N);
        float s3 = (float)sin(2.0 * M_PI * k / N);

        if (f2u(cr) != f2u(c1) || f2u(sr) != f2u(s1)) d_sep++;
        if (f2u(cr) != f2u(c2) || f2u(sr) != f2u(s2)) {
            d_sc++;
            printf("  N=%d k=%d: act=(%08x,%08x) sep=(%08x,%08x) sincosf=(%08x,%08x) dbl=(%08x,%08x)\n",
                   N, k, f2u(cr), f2u(sr), f2u(c1), f2u(s1), f2u(c2), f2u(s2), f2u(c3), f2u(s3));
        }
        if (f2u(cr) != f2u(c3) || f2u(sr) != f2u(s3)) d_dbl++;
    }
    printf("N=%4d: d_sep_cosf_sinf=%d d_sincosf=%d d_dbl=%d\n", N, d_sep, d_sc, d_dbl);
    free(r); free(im);
    vDSP_destroy_fftsetup(setup);
}

static void check_n8_exact(void) {
    printf("\n=== N=8 exact unpack check ===\n");
    FFTSetup setup = vDSP_create_fftsetup(3, kFFTRadix2);
    // Check FWD with c = s = 0x3f3504f3 (or what about k=2?)
    // Wait: why did N=8 FWD have c=s=0x3f3504f3 while INV had c=0x3f3504f3, s=0x3f3504f4?
    // Test 1000 random trials for N=8 FWD and INV!
    int fwd_d0 = 0, fwd_d1 = 0, inv_d0 = 0, inv_d1 = 0;
    uint32_t rng = 0x11223344u;
    float c_f3 = cosf((float)(M_PI / 4)); // 0x3f3504f3
    float s_f4 = sinf((float)(M_PI / 4)); // 0x3f3504f4
    float c_q  = cosf((float)(M_PI / 2)); // 0xb33bbd2e
    float s_q  = sinf((float)(M_PI / 2)); // 0x3f800000
    printf("c_f3=%08x s_f4=%08x c_q=%08x s_q=%08x\n", f2u(c_f3), f2u(s_f4), f2u(c_q), f2u(s_q));

    for (int t = 0; t < 1000; t++) {
        float in_r[4], in_i[4], ref_r[4], ref_i[4], u_r[4], u_i[4];
        for (int i = 0; i < 4; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        // FWD
        memcpy(ref_r, in_r, 16); memcpy(ref_i, in_i, 16);
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zrip(setup, &ref, 1, 3, kFFTDirection_Forward);

        for (int mode = 0; mode < 2; mode++) {
            memcpy(u_r, in_r, 16); memcpy(u_i, in_i, 16);
            DSPSplitComplex uc = {u_r, u_i};
            vDSP_fft_zip(setup, &uc, 1, 2, kFFTDirection_Forward);
            float dc = (u_r[0] + u_i[0]) * 2.0f;
            float nyq = (u_r[0] - u_i[0]) * 2.0f;
            u_r[0] = dc; u_i[0] = nyq;
            for (int k = 1; k <= 2; k++) {
                int m = 4 - k;
                float ar = u_r[k] + u_r[m], ai = u_i[k] - u_i[m];
                float br = u_i[k] + u_i[m], bi = u_r[m] - u_r[k];
                float c = (k == 1) ? c_f3 : c_q;
                float s = (k == 1) ? (mode == 0 ? s_f4 : c_f3) : s_q;
                float tr = c * br + s * bi;
                float ti = c * bi - s * br;
                u_r[k] = ar + tr; u_i[k] = ai + ti;
                u_r[m] = ar - tr; u_i[m] = ti - ai;
            }
            for (int i = 0; i < 4; i++) {
                if (f2u(ref_r[i]) != f2u(u_r[i])) { if (mode==0) fwd_d0++; else fwd_d1++; }
                if (f2u(ref_i[i]) != f2u(u_i[i])) { if (mode==0) fwd_d0++; else fwd_d1++; }
            }
        }

        // INV
        memcpy(ref_r, in_r, 16); memcpy(ref_i, in_i, 16);
        vDSP_fft_zrip(setup, &ref, 1, 3, kFFTDirection_Inverse);

        for (int mode = 0; mode < 2; mode++) {
            memcpy(u_r, in_r, 16); memcpy(u_i, in_i, 16);
            float z0r = u_r[0] + u_i[0], z0i = u_r[0] - u_i[0];
            u_r[0] = z0r; u_i[0] = z0i;
            for (int k = 1; k <= 2; k++) {
                int m = 4 - k;
                float ar = u_r[k] + u_r[m], ai = u_i[k] - u_i[m];
                float dr = u_r[k] - u_r[m], di = u_i[k] + u_i[m];
                float c = (k == 1) ? c_f3 : c_q;
                float s = (k == 1) ? (mode == 0 ? s_f4 : c_f3) : s_q;
                float tr = c * di + s * dr;
                float ti = c * dr - s * di;
                u_r[k] = ar - tr; u_i[k] = ai + ti;
                u_r[m] = ar + tr; u_i[m] = ti - ai;
            }
            DSPSplitComplex uc = {u_r, u_i};
            vDSP_fft_zip(setup, &uc, 1, 2, kFFTDirection_Inverse);
            for (int i = 0; i < 4; i++) {
                if (f2u(ref_r[i]) != f2u(u_r[i])) { if (mode==0) inv_d0++; else inv_d1++; }
                if (f2u(ref_i[i]) != f2u(u_i[i])) { if (mode==0) inv_d0++; else inv_d1++; }
            }
        }
    }
    printf("N=8 (1000 trials): fwd(s=f4)=%d fwd(s=f3)=%d | inv(s=f4)=%d inv(s=f3)=%d\n",
           fwd_d0, fwd_d1, inv_d0, inv_d1);
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    int sizes[] = {8, 16, 32, 64, 128, 256};
    for (int i = 0; i < 6; i++) check_libm(sizes[i]);
    check_n8_exact();
    return 0;
}
