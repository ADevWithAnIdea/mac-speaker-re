#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static float *alloc64(size_t count) {
    void *p = NULL;
    size_t bytes = ((count * sizeof(float) + 63) / 64) * 64;
    if (posix_memalign(&p, 64, bytes) != 0) abort();
    memset(p, 0, bytes);
    return (float *)p;
}

static void check_dft_zrop_vs_zop(int N) {
    int half = N / 2, q = N / 4;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup r_inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup c_inv = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_INVERSE);
    if (!r_fwd || !c_fwd) {
        printf("N=%4d: r_fwd=%p c_fwd=%p\n", N, (void*)r_fwd, (void*)c_fwd);
        if (r_fwd) vDSP_DFT_DestroySetup(r_fwd);
        if (r_inv) vDSP_DFT_DestroySetup(r_inv);
        if (c_fwd) vDSP_DFT_DestroySetup(c_fwd);
        if (c_inv) vDSP_DFT_DestroySetup(c_inv);
        return;
    }

    // Extract unpack twiddles from x[1]=1 (64-byte aligned!)
    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *out_r = alloc64(half + 16), *out_i = alloc64(half + 16);
    in_i[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
    float *tw_c = calloc(q + 1, sizeof(float));
    float *tw_s = calloc(q + 1, sizeof(float));
    for (int k = 1; k < q; k++) {
        tw_c[k] = out_r[k] * 0.5f;
        tw_s[k] = -out_i[k] * 0.5f;
    }
    tw_c[q] = -out_r[q] * 0.5f;
    tw_s[q] = -out_i[q] * 0.5f;
    // Check if k=q has 0 or cos(pi/2)!
    printf("N=%4d: unpack k=q: out_r[q]=%08x out_i[q]=%08x", N, f2u(out_r[q]), f2u(out_i[q]));

    // Random input (test BOTH 64B aligned offset=0 AND 16B aligned offset=4 AND 4B aligned offset=1!)
    uint32_t rng = 0xAABB0000u + N;
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }

    float *ref_r = alloc64(half + 16), *ref_i = alloc64(half + 16);
    float *z_r = alloc64(half + 16), *z_i = alloc64(half + 16);
    float *u_r = alloc64(half + 16), *u_i = alloc64(half + 16);

    int offsets[3] = {0, 4, 1};
    for (int oi = 0; oi < 3; oi++) {
        int off = offsets[oi];
        float *ir = alloc64(half + 16), *ii = alloc64(half + 16);
        memcpy(ir + off, in_r, half * 4);
        memcpy(ii + off, in_i, half * 4);

        vDSP_DFT_Execute(r_fwd, ir + off, ii + off, ref_r + off, ref_i + off);
        vDSP_DFT_Execute(c_fwd, ir + off, ii + off, z_r + off, z_i + off);

        // Test non-FMA and FMA1 unpack
        int d_nf = 0, d_f1 = 0, d_f2 = 0, max_ulp_nf = 0, max_ulp_f1 = 0;
        for (int fm = 0; fm < 3; fm++) {
            float *zr = z_r + off, *zi = z_i + off;
            u_r[0] = (zr[0] + zi[0]) * 2.0f;
            u_i[0] = (zr[0] - zi[0]) * 2.0f;
            for (int k = 1; k <= q; k++) {
                int m = half - k;
                float ar = zr[k] + zr[m], ai = zi[k] - zi[m];
                float br = zi[k] + zi[m], bi = zr[m] - zr[k];
                float c = tw_c[k], s = tw_s[k];
                float tr, ti;
                if (fm == 0) { tr = c*br + s*bi; ti = c*bi - s*br; }
                else if (fm == 1) { tr = fmaf(c, br, s*bi); ti = fmaf(c, bi, -(s*br)); }
                else { tr = fmaf(s, bi, c*br); ti = fmaf(-s, br, c*bi); }
                u_r[k] = ar + tr; u_i[k] = ai + ti;
                u_r[m] = ar - tr; u_i[m] = ti - ai;
            }
            int d = 0, mu = 0;
            for (int i = 0; i < half; i++) {
                int dr = abs((int)f2u(ref_r[off+i]) - (int)f2u(u_r[i]));
                int di = abs((int)f2u(ref_i[off+i]) - (int)f2u(u_i[i]));
                if (dr) d++;
                if (di) d++;
                if (dr > mu) mu = dr;
                if (di > mu) mu = di;
            }
            if (fm == 0) { d_nf = d; max_ulp_nf = mu; }
            else if (fm == 1) { d_f1 = d; max_ulp_f1 = mu; }
            else d_f2 = d;
        }
        printf(" | off=%dB: nf=%d(u%d) f1=%d(u%d) f2=%d", off*4, d_nf, max_ulp_nf, d_f1, max_ulp_f1, d_f2);
        free(ir); free(ii);
    }
    printf("\n");

    // Also check DC addition tree for N=80, 640, 1024 (64B aligned)!
    if (N == 80 || N == 640 || N == 1024) {
        printf("  DC add-tree of vDSP_DFT_zop(M=%d, 64B aligned) — pairs (0, b) with >= M/2 survivors:\n", half);
        float eps = 0x1p-24f;
        int M = half;
        int shown = 0;
        for (int b = 1; b < M; b++) {
            int surv = 0;
            // Sample all c if M <= 80, else sample every 1 (fast enough for M<=512? 512*512=262k DFT calls -> too slow!
            // Instead test ONLY b dividing M or M/b small, OR test 32 representative c values!)
            int step_c = (M <= 64) ? 1 : (M / 64);
            int total_c = 0;
            for (int c = 1; c < M; c += step_c) {
                if (c == b) continue;
                total_c++;
                memset(in_r, 0, M * 4); memset(in_i, 0, M * 4);
                in_r[0] = 2.0f; in_r[b] = -2.0f; in_r[c] = eps;
                vDSP_DFT_Execute(c_fwd, in_r, in_i, out_r, out_i);
                if (out_r[0] != 0.0f) surv++;
            }
            if (surv == total_c || (M <= 80 && surv >= total_c * 3 / 4) || (M > 80 && surv >= total_c * 7 / 8)) {
                printf("    pair (0, %3d): %2d/%2d", b, surv, total_c);
                if (++shown % 4 == 0) printf("\n");
            }
        }
        if (shown % 4 != 0) printf("\n");
    }

    free(tw_c); free(tw_s); free(in_r); free(in_i); free(out_r); free(out_i);
    free(ref_r); free(ref_i); free(z_r); free(z_i); free(u_r); free(u_i);
    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(r_inv);
    vDSP_DFT_DestroySetup(c_fwd); vDSP_DFT_DestroySetup(c_inv);
}

int main(void) {
    int sizes[] = {80, 160, 320, 512, 640, 1024};
    for (int i = 0; i < 6; i++) check_dft_zrop_vs_zop(sizes[i]);
    return 0;
}
