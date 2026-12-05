#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void inspect_twiddles(int N) {
    int half = N / 2;
    int q = N / 4;
    int oct = N / 8;
    int log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
    float *r = calloc(half, sizeof(float));
    float *im = calloc(half, sizeof(float));
    im[0] = 1.0f;
    DSPSplitComplex c = {r, im};
    vDSP_fft_zrip(setup, &c, 1, log2n, kFFTDirection_Forward);

    float step_f = (float)(2.0 * M_PI / N);
    int d_stepf = 0, d_mirror = 0, d_acc = 0, d_cos_only = 0, d_sin_only = 0;
    float ang_acc = 0.0f;
    printf("=== N=%d (q=%d, oct=%d) ===\n", N, q, oct);
    for (int k = 1; k < q; k++) {
        ang_acc += step_f;
        float cr = r[k] * 0.5f;
        float sr = -im[k] * 0.5f;

        float c_sf = cosf((float)k * step_f), s_sf = sinf((float)k * step_f);
        float c_mir = (k <= oct) ? cosf((float)k * step_f) : sinf((float)(q - k) * step_f);
        float s_mir = (k <= oct) ? sinf((float)k * step_f) : cosf((float)(q - k) * step_f);
        float c_acc = cosf(ang_acc), s_acc = sinf(ang_acc);
        // Check double-angle / table from max_log2n?
        float c_co = cosf((float)k * step_f), s_co = cosf((float)(q - k) * step_f);
        float c_so = sinf((float)(q - k) * step_f), s_so = sinf((float)k * step_f);

        if (f2u(cr) != f2u(c_sf) || f2u(sr) != f2u(s_sf)) {
            d_stepf++;
            printf("  diff stepf k=%3d (q-k=%3d): act=(%08x,%08x) sf=(%08x,%08x) mir=(%08x,%08x) acc=(%08x,%08x) dbl=(%08x,%08x)\n",
                   k, q - k, f2u(cr), f2u(sr), f2u(c_sf), f2u(s_sf), f2u(c_mir), f2u(s_mir),
                   f2u(c_acc), f2u(s_acc),
                   f2u((float)cos(2.0*M_PI*k/N)), f2u((float)sin(2.0*M_PI*k/N)));
        }
        if (f2u(cr) != f2u(c_mir) || f2u(sr) != f2u(s_mir)) d_mirror++;
        if (f2u(cr) != f2u(c_acc) || f2u(sr) != f2u(s_acc)) d_acc++;
        if (f2u(cr) != f2u(c_co) || f2u(sr) != f2u(s_co)) d_cos_only++;
        if (f2u(cr) != f2u(c_so) || f2u(sr) != f2u(s_so)) d_sin_only++;
    }
    printf("Summary N=%d: d_stepf=%d d_mirror=%d d_acc=%d d_cos_only=%d d_sin_only=%d\n",
           N, d_stepf, d_mirror, d_acc, d_cos_only, d_sin_only);

    // Check symmetry cr[k] == sr[q-k] and sr[k] == cr[q-k]
    int sym_diffs = 0;
    for (int k = 1; k < q; k++) {
        float cr = r[k] * 0.5f, sr = -im[k] * 0.5f;
        float crm = r[q - k] * 0.5f, srm = -im[q - k] * 0.5f;
        if (f2u(cr) != f2u(srm) || f2u(sr) != f2u(crm)) sym_diffs++;
    }
    printf("  octant symmetry (cr[k]==sr[q-k]): diffs=%d\n", sym_diffs);

    free(r); free(im);
    vDSP_destroy_fftsetup(setup);
}

static void inspect_n8_diffs(void) {
    printf("\n=== Inspect N=8 FWD/INV diffs vs zip ===\n");
    FFTSetup setup = vDSP_create_fftsetup(3, kFFTRadix2);
    float in_r[4] = {0.3f, -0.7f, 0.5f, 0.9f};
    float in_i[4] = {-0.2f, 0.4f, -0.8f, 0.1f};
    float ref_r[4], ref_i[4], u_r[4], u_i[4];

    // FWD
    memcpy(ref_r, in_r, 16); memcpy(ref_i, in_i, 16);
    DSPSplitComplex ref = {ref_r, ref_i};
    vDSP_fft_zrip(setup, &ref, 1, 3, kFFTDirection_Forward);

    memcpy(u_r, in_r, 16); memcpy(u_i, in_i, 16);
    DSPSplitComplex uc = {u_r, u_i};
    vDSP_fft_zip(setup, &uc, 1, 2, kFFTDirection_Forward);
    float step_f = (float)(2.0 * M_PI / 8);
    float dc = (u_r[0] + u_i[0]) * 2.0f;
    float nyq = (u_r[0] - u_i[0]) * 2.0f;
    u_r[0] = dc; u_i[0] = nyq;
    for (int k = 1; k <= 2; k++) {
        int m = 4 - k;
        float ar = u_r[k] + u_r[m];
        float ai = u_i[k] - u_i[m];
        float br = u_i[k] + u_i[m];
        float bi = u_r[m] - u_r[k];
        float c = cosf((float)k * step_f);
        float s = sinf((float)k * step_f);
        float tr = c * br + s * bi;
        float ti = c * bi - s * br;
        u_r[k] = ar + tr;
        u_i[k] = ai + ti;
        u_r[m] = ar - tr;
        u_i[m] = ti - ai;
    }
    printf("FWD:\n");
    for (int i = 0; i < 4; i++) {
        printf("  [%d] ref=(%08x, %08x) u=(%08x, %08x) diff=(%d,%d)\n", i,
               f2u(ref_r[i]), f2u(ref_i[i]), f2u(u_r[i]), f2u(u_i[i]),
               (int)f2u(ref_r[i]) - (int)f2u(u_r[i]), (int)f2u(ref_i[i]) - (int)f2u(u_i[i]));
    }

    // INV
    memcpy(ref_r, in_r, 16); memcpy(ref_i, in_i, 16);
    vDSP_fft_zrip(setup, &ref, 1, 3, kFFTDirection_Inverse);

    memcpy(u_r, in_r, 16); memcpy(u_i, in_i, 16);
    float z0r = u_r[0] + u_i[0], z0i = u_r[0] - u_i[0];
    u_r[0] = z0r; u_i[0] = z0i;
    for (int k = 1; k <= 2; k++) {
        int m = 4 - k;
        float ar = u_r[k] + u_r[m];
        float ai = u_i[k] - u_i[m];
        float dr = u_r[k] - u_r[m];
        float di = u_i[k] + u_i[m];
        float c = cosf((float)k * step_f);
        float s = sinf((float)k * step_f);
        float tr = c * di + s * dr;
        float ti = c * dr - s * di;
        u_r[k] = ar - tr;
        u_i[k] = ai + ti;
        u_r[m] = ar + tr;
        u_i[m] = ti - ai;
    }
    vDSP_fft_zip(setup, &uc, 1, 2, kFFTDirection_Inverse);
    printf("INV:\n");
    for (int i = 0; i < 4; i++) {
        printf("  [%d] ref=(%08x, %08x) u=(%08x, %08x) diff=(%d,%d)\n", i,
               f2u(ref_r[i]), f2u(ref_i[i]), f2u(u_r[i]), f2u(u_i[i]),
               (int)f2u(ref_r[i]) - (int)f2u(u_r[i]), (int)f2u(ref_i[i]) - (int)f2u(u_i[i]));
    }
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    int sizes[] = {16, 32, 64, 128, 256};
    for (int i = 0; i < 5; i++) inspect_twiddles(sizes[i]);
    inspect_n8_diffs();
    return 0;
}
