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

static void amx_zop_fwd(int M, int C, const float *in_r, const float *in_i,
                        float *out_r, float *out_i) {
    const int ord16[16] = {0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8};
    float W16r[16][16], W16i[16][16];
    for (int k = 0; k < 16; k++)
        for (int r = 0; r < 16; r++) {
            double ang = -2.0 * M_PI * k * r / 16.0;
            W16r[k][r] = (float)cos(ang); W16i[k][r] = (float)sin(ang);
            if ((k * r) % 4 == 0) {
                int q = ((k * r) / 4) & 3;
                W16r[k][r] = (q==0)?1.0f:(q==2)?-1.0f:0.0f;
                W16i[k][r] = (q==1)?-1.0f:(q==3)?1.0f:0.0f;
            }
        }
    float WCr[32][32], WCi[32][32];
    for (int k = 0; k < C; k++)
        for (int c = 0; c < C; c++) {
            double ang = -2.0 * M_PI * k * c / C;
            WCr[k][c] = (float)cos(ang); WCi[k][c] = (float)sin(ang);
        }
    float Ar[16][32], Ai[16][32];
    for (int k1 = 0; k1 < 16; k1++) {
        for (int c = 0; c < C; c++) {
            float sr = 0.0f, si = 0.0f;
            for (int oi = 0; oi < 16; oi++) {
                int r = ord16[oi];
                float wr = W16r[k1][r], wi = W16i[k1][r];
                float xr = in_r[r * C + c], xi = in_i[r * C + c];
                sr = fmaf(wr, xr, sr); sr = fmaf(-wi, xi, sr);
                si = fmaf(wi, xr, si); si = fmaf( wr, xi, si);
            }
            if (k1 == 0 || c == 0) {
                Ar[k1][c] = sr; Ai[k1][c] = si;
            } else {
                double ang = -2.0 * M_PI * k1 * c / M;
                float wc = (float)cos(ang), ws = (float)sin(ang);
                Ar[k1][c] = fmaf(-ws, si, wc * sr);
                Ai[k1][c] = fmaf( ws, sr, wc * si);
            }
        }
    }
    for (int k2 = 0; k2 < C; k2++) {
        for (int k1 = 0; k1 < 16; k1++) {
            float sr = 0.0f, si = 0.0f;
            for (int c = 0; c < C; c++) {
                float wr = WCr[k2][c], wi = WCi[k2][c];
                sr = fmaf(wr, Ar[k1][c], sr); sr = fmaf(-wi, Ai[k1][c], sr);
                si = fmaf(wr, Ai[k1][c], si); si = fmaf( wi, Ar[k1][c], si);
            }
            out_r[k2 * 16 + k1] = sr;
            out_i[k2 * 16 + k1] = si;
        }
    }
}

static void nail_inv(int N, int C) {
    int half = N / 2, q = N / 4;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup r_inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);
    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *ref_r = alloc64(half + 16), *ref_i = alloc64(half + 16);
    float *out_r = alloc64(half + 16), *out_i = alloc64(half + 16);
    float *pr = alloc64(half + 16), *pi = alloc64(half + 16);

    float *tw_c = calloc(q + 1, sizeof(float));
    float *tw_s = calloc(q + 1, sizeof(float));
    in_i[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, ref_r, ref_i);
    for (int k = 1; k < q; k++) { tw_c[k] = ref_r[k] * 0.5f; tw_s[k] = -ref_i[k] * 0.5f; }
    tw_c[q] = -ref_r[q] * 0.5f; tw_s[q] = -ref_i[q] * 0.5f;

    // Test every single k in 0..q individually with random (kr, ki, mr, mi) for cand 5 vs cand 8!
    printf("=== N=%d (64B) INV per-k scan ===\n", N);
    int fail5 = 0, fail8 = 0;
    for (int k = 0; k <= q; k++) {
        int m = (k == 0) ? 0 : (half - k);
        memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
        in_r[k] = 0.37123f; in_i[k] = 0.71828f;
        if (k > 0 && k < q) { in_r[m] = -0.51234f; in_i[m] = 0.23456f; }
        vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);

        for (int mode = 0; mode < 2; mode++) {
            memset(pr, 0, half * 4); memset(pi, 0, half * 4);
            if (k == 0) {
                pr[0] = in_r[0] + in_i[0];
                pi[0] = in_r[0] - in_i[0];
            } else {
                float ck = tw_c[k], sk = tw_s[k];
                float r_k = in_r[k], i_k = in_i[k], r_m = in_r[m], i_m = in_i[m];
                float a_r = r_k + r_m, a_i = i_k - i_m;
                pr[k] = fmaf( sk, r_m, fmaf(-sk, r_k, fmaf(-ck, i_m, fmaf(-ck, i_k, a_r))));
                pr[m] = fmaf(-sk, r_m, fmaf( sk, r_k, fmaf( ck, i_m, fmaf( ck, i_k, a_r))));
                if (mode == 0) { // cand 5: -c*mr FIRST, then +c*kr
                    pi[k] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf( ck, r_k, fmaf(-ck, r_m, a_i))));
                    pi[m] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf( ck, r_k, fmaf(-ck, r_m, -a_i))));
                } else { // cand 8: +c*kr FIRST, then -c*mr
                    pi[k] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf(-ck, r_m, fmaf( ck, r_k, a_i))));
                    pi[m] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf(-ck, r_m, fmaf( ck, r_k, -a_i))));
                }
            }
            amx_zop_fwd(half, C, pi, pr, out_i, out_r);
            int d = 0;
            for (int i = 0; i < half; i++) if (f2u(ref_r[i])!=f2u(out_r[i]) || f2u(ref_i[i])!=f2u(out_i[i])) d++;
            if (d > 0) {
                if (mode == 0) fail5++; else fail8++;
                if ((mode == 0 && fail5 <= 5) || (mode == 1 && fail8 <= 5))
                    printf("  mode=%d FAIL k=%3d: diffs=%d/%d | ref[0]=(%08x,%08x) out[0]=(%08x,%08x)\n",
                           mode, k, d, half, f2u(ref_r[0]), f2u(ref_i[0]), f2u(out_r[0]), f2u(out_i[0]));
            }
        }
    }
    printf("  Summary: fail5=%d/%d fail8=%d/%d\n", fail5, q+1, fail8, q+1);

    // Also test FULL 20 random trials of mode 1 (cand 8) and mode 0 (cand 5)!
    for (int mode = 0; mode < 2; mode++) {
        int tot = 0;
        uint32_t rng = 0xBEEF0000u + N;
        for (int t = 0; t < 20; t++) {
            for (int i = 0; i < half; i++) {
                rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
                rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            }
            vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
            pr[0] = in_r[0] + in_i[0]; pi[0] = in_r[0] - in_i[0];
            for (int k = 1; k <= q; k++) {
                int m = half - k;
                float ck = tw_c[k], sk = tw_s[k];
                float r_k = in_r[k], i_k = in_i[k], r_m = in_r[m], i_m = in_i[m];
                float a_r = r_k + r_m, a_i = i_k - i_m;
                pr[k] = fmaf( sk, r_m, fmaf(-sk, r_k, fmaf(-ck, i_m, fmaf(-ck, i_k, a_r))));
                pr[m] = fmaf(-sk, r_m, fmaf( sk, r_k, fmaf( ck, i_m, fmaf( ck, i_k, a_r))));
                if (mode == 0) {
                    pi[k] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf( ck, r_k, fmaf(-ck, r_m, a_i))));
                    pi[m] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf( ck, r_k, fmaf(-ck, r_m, -a_i))));
                } else {
                    pi[k] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf(-ck, r_m, fmaf( ck, r_k, a_i))));
                    pi[m] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf(-ck, r_m, fmaf( ck, r_k, -a_i))));
                }
            }
            amx_zop_fwd(half, C, pi, pr, out_i, out_r);
            for (int i = 0; i < half; i++) {
                if (f2u(ref_r[i]) != f2u(out_r[i])) tot++;
                if (f2u(ref_i[i]) != f2u(out_i[i])) tot++;
            }
        }
        printf("  FULL 20 trials mode=%d: diffs=%d/%d\n", mode, tot, 20*N);
    }

    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(r_inv);
    free(tw_c); free(tw_s); free(in_r); free(in_i); free(ref_r); free(ref_i); free(out_r); free(out_i); free(pr); free(pi);
}

int main(void) {
    nail_inv(640, 20);
    nail_inv(1024, 32);
    return 0;
}
