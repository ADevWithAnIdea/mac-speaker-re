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

static void probe_stage2_tree(int M, int inner_len) {
    // Stage 1 combines multiples of inner_len (16 elements).
    // Now test Stage 2 by putting +2 at 0, -2 at b (1..inner_len-1), eps at c (1..inner_len-1)!
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, M, vDSP_DFT_FORWARD);
    float *in_r = alloc64(M + 16), *in_i = alloc64(M + 16);
    float *out_r = alloc64(M + 16), *out_i = alloc64(M + 16);
    float eps = 0x1p-24f;

    printf("=== Stage 2 DC tree of vDSP_DFT_zop(M=%d, 64B, inner_len=%d) ===\n", M, inner_len);
    for (int b = 1; b < inner_len; b++) {
        int surv = 0;
        printf("  (0, %2d) surv:", b);
        for (int c = 1; c < inner_len; c++) {
            if (c == b) continue;
            memset(in_r, 0, M * 4); memset(in_i, 0, M * 4);
            in_r[0] = 2.0f; in_r[b] = -2.0f; in_r[c] = eps;
            vDSP_DFT_Execute(c_fwd, in_r, in_i, out_r, out_i);
            if (out_r[0] != 0.0f) { surv++; printf(" %d", c); }
        }
        printf("  [%d/%d]\n", surv, inner_len - 2);
    }
    vDSP_DFT_DestroySetup(c_fwd);
    free(in_r); free(in_i); free(out_r); free(out_i);
}

static void probe_zrop_vs_zop_64B_bins(int N) {
    int half = N / 2, q = N / 4;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup r_inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup c_inv = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_INVERSE);

    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *ref_r = alloc64(half + 16), *ref_i = alloc64(half + 16);
    float *z_r = alloc64(half + 16), *z_i = alloc64(half + 16);

    // Extract twiddles from x[1]=1 (64B aligned)
    float *tw_c = calloc(q + 1, sizeof(float));
    float *tw_s = calloc(q + 1, sizeof(float));
    in_i[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, ref_r, ref_i);
    for (int k = 1; k < q; k++) { tw_c[k] = ref_r[k] * 0.5f; tw_s[k] = -ref_i[k] * 0.5f; }
    tw_c[q] = -ref_r[q] * 0.5f; tw_s[q] = -ref_i[q] * 0.5f;

    // Also test with ONLY in_r[0..half-1] non-zero, in_i = 0!
    // Wait: if in_i = 0, then Z[k] = conj(Z[half-k]), so ar = 2*zr[k], ai = 2*zi[k], br = 0, bi = 0!
    // So unpack is JUST (2*zr[k], 2*zi[k]) with ZERO twiddle arithmetic!!
    // THAT IMMEDIATELY TELLS US IF zrop_64B USES THE EXACT SAME COMPLEX DFT AS zop_64B!!
    uint32_t rng = 0x55AA1122u + N;
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        in_i[i] = 0.0f;
    }
    vDSP_DFT_Execute(r_fwd, in_r, in_i, ref_r, ref_i);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, z_r, z_i);
    int even_only_diffs = 0, even_only_max_ulp = 0;
    for (int k = 0; k < half; k++) {
        int m = (k == 0) ? 0 : (half - k);
        float er = (k == 0) ? (z_r[0] * 2.0f) : (z_r[k] + z_r[m]);
        float ei = (k == 0) ? (z_r[0] * 2.0f) : (z_i[k] - z_i[m]);
        int dr = abs((int)f2u(ref_r[k]) - (int)f2u(er));
        int di = abs((int)f2u(ref_i[k]) - (int)f2u(ei));
        if (dr || di) even_only_diffs++;
        if (dr > even_only_max_ulp) even_only_max_ulp = dr;
        if (di > even_only_max_ulp) even_only_max_ulp = di;
    }
    printf("\nN=%4d 64B even-only (in_i=0) zrop vs 2*zop: diffs=%d/%d max_ulp=%d\n",
           N, even_only_diffs, half, even_only_max_ulp);
    // Print first 8 diffs if any!
    if (even_only_diffs > 0) {
        int shown = 0;
        for (int k = 0; k < half && shown < 10; k++) {
            int m = (k == 0) ? 0 : (half - k);
            float er = (k == 0) ? (z_r[0] * 2.0f) : (z_r[k] + z_r[m]);
            float ei = (k == 0) ? (z_r[0] * 2.0f) : (z_i[k] - z_i[m]);
            if (f2u(ref_r[k]) != f2u(er) || f2u(ref_i[k]) != f2u(ei)) {
                printf("  k=%3d: zrop=(%08x,%08x) 2*zop=(%08x,%08x) diff=(%d,%d)\n",
                       k, f2u(ref_r[k]), f2u(ref_i[k]), f2u(er), f2u(ei),
                       (int)f2u(ref_r[k])-(int)f2u(er), (int)f2u(ref_i[k])-(int)f2u(ei));
                shown++;
            }
        }
    }

    // Check INVERSE 64B vs 16B!
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
    // Check pack + zop(INV, 64B)!
    float *pr = alloc64(half + 16), *pi = alloc64(half + 16);
    pr[0] = in_r[0] + in_i[0]; pi[0] = in_r[0] - in_i[0];
    for (int k = 1; k <= q; k++) {
        int m = half - k;
        float ar = in_r[k] + in_r[m], ai = in_i[k] - in_i[m];
        float dr = in_r[k] - in_r[m], di = in_i[k] + in_i[m];
        float c = tw_c[k], s = tw_s[k];
        float tr = c*di + s*dr, ti = c*dr - s*di;
        pr[k] = ar - tr; pi[k] = ai + ti;
        pr[m] = ar + tr; pi[m] = ti - ai;
    }
    vDSP_DFT_Execute(c_inv, pr, pi, z_r, z_i);
    int inv_diffs = 0, inv_mu = 0;
    for (int i = 0; i < half; i++) {
        int dr = abs((int)f2u(ref_r[i]) - (int)f2u(z_r[i]));
        int di = abs((int)f2u(ref_i[i]) - (int)f2u(z_i[i]));
        if (dr) inv_diffs++;
        if (di) inv_diffs++;
        if (dr > inv_mu) inv_mu = dr;
        if (di > inv_mu) inv_mu = di;
    }
    printf("N=%4d 64B INV zrop vs pack+zop_64B: diffs=%d/%d max_ulp=%d\n", N, inv_diffs, N, inv_mu);

    // Also check pack + zop(INV, 16B) vs zrop(INV, 16B)!
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r + 4, ref_i + 4);
    vDSP_DFT_Execute(c_inv, pr, pi, z_r + 4, z_i + 4);
    int inv16_diffs = 0;
    for (int i = 0; i < half; i++) {
        if (f2u(ref_r[4+i]) != f2u(z_r[4+i])) inv16_diffs++;
        if (f2u(ref_i[4+i]) != f2u(z_i[4+i])) inv16_diffs++;
    }
    printf("N=%4d 16B INV zrop vs pack+zop_16B: diffs=%d/%d\n", N, inv16_diffs, N);

    free(tw_c); free(tw_s); free(in_r); free(in_i); free(ref_r); free(ref_i); free(z_r); free(z_i); free(pr); free(pi);
    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(r_inv);
    vDSP_DFT_DestroySetup(c_fwd); vDSP_DFT_DestroySetup(c_inv);
}

int main(void) {
    probe_stage2_tree(320, 20);
    probe_stage2_tree(512, 32);
    probe_zrop_vs_zop_64B_bins(640);
    probe_zrop_vs_zop_64B_bins(1024);
    return 0;
}
