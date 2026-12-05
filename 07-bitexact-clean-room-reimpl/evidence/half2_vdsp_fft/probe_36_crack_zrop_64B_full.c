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

static void test_full_zrop_64B(int N, int C) {
    int half = N / 2, q = N / 4;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup r_inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);

    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *ref_r = alloc64(half + 16), *ref_i = alloc64(half + 16);
    float *out_r = alloc64(half + 16), *out_i = alloc64(half + 16);

    // Extract Q1 twiddles from x[1] = 1
    in_i[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, ref_r, ref_i);
    float *tw_c = calloc(q + 1, sizeof(float));
    float *tw_s = calloc(q + 1, sizeof(float));
    int d_sincosf = 0, d_sep = 0, d_dbl = 0;
    float step_f = (float)(2.0 * M_PI / N);
    for (int k = 1; k < q; k++) {
        tw_c[k] = ref_r[k] * 0.5f;
        tw_s[k] = -ref_i[k] * 0.5f;
        float ss, cc; __sincosf((float)k * step_f, &ss, &cc);
        if (f2u(tw_c[k]) != f2u(cc) || f2u(tw_s[k]) != f2u(ss)) d_sincosf++;
        volatile float ang = (float)k * step_f;
        if (f2u(tw_c[k]) != f2u(cosf(ang)) || f2u(tw_s[k]) != f2u(sinf(ang))) d_sep++;
        if (f2u(tw_c[k]) != f2u((float)cos(2*M_PI*k/N)) || f2u(tw_s[k]) != f2u((float)sin(2*M_PI*k/N))) d_dbl++;
    }
    tw_c[q] = -ref_r[q] * 0.5f;
    tw_s[q] = -ref_i[q] * 0.5f;
    printf("=== N=%d (64B) Q1 twiddles (k=1..%d): sincosf=%d cosf/sinf=%d dbl=%d | k=q: (%08x,%08x) ===\n",
           N, q - 1, d_sincosf, d_sep, d_dbl, f2u(tw_c[q]), f2u(tw_s[q]));

    // Test 20 random trials of FULL portable FWD (amx_zop_fwd + cos-first/sin-second FMA unpack)!
    uint32_t rng = 0xCAFE0000u + N;
    int fwd_diffs = 0, fwd_q_diffs = 0;
    for (int t = 0; t < 20; t++) {
        for (int i = 0; i < half; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        vDSP_DFT_Execute(r_fwd, in_r, in_i, ref_r, ref_i);

        float zr[512], zi[512];
        amx_zop_fwd(half, C, in_r, in_i, zr, zi);
        out_r[0] = (zr[0] + zi[0]) * 2.0f;
        out_i[0] = (zr[0] - zi[0]) * 2.0f;
        for (int k = 1; k <= q; k++) {
            int m = half - k;
            float c = tw_c[k], s = tw_s[k];
            float kr = zr[k], ki = zi[k], mr = zr[m], mi = zi[m];
            float ar = kr + mr, ai = ki - mi;
            float rk  = fmaf(-s, kr, fmaf( s, mr, fmaf( c, mi, fmaf( c, ki, ar))));
            float ik  = fmaf(-s, mi, fmaf(-s, ki, fmaf(-c, kr, fmaf( c, mr, ai))));
            float rm  = fmaf( s, kr, fmaf(-s, mr, fmaf(-c, mi, fmaf(-c, ki, ar))));
            float im_ = fmaf(-s, mi, fmaf(-s, ki, fmaf(-c, kr, fmaf( c, mr, -ai))));
            out_r[k] = rk; out_i[k] = ik;
            out_r[m] = rm; out_i[m] = im_;
        }
        for (int i = 0; i < half; i++) {
            if (f2u(ref_r[i]) != f2u(out_r[i]) || f2u(ref_i[i]) != f2u(out_i[i])) {
                fwd_diffs++;
                if (i == q) fwd_q_diffs++;
            }
        }
    }
    printf("  FULL PORTABLE FWD (20 trials): diffs=%d/%d (k=q diffs=%d)\n", fwd_diffs, 20*half, fwd_q_diffs);

    // Test 20 random trials of FULL portable INV (cos-first/sin-second FMA pack + swap(amx_zop_fwd))!
    // Try 4 pack sign/order variants for INV:
    for (int pv = 0; pv < 4; pv++) {
        int inv_diffs = 0;
        uint32_t r2 = 0xBEEF0000u + N;
        for (int t = 0; t < 20; t++) {
            for (int i = 0; i < half; i++) {
                r2 = r2 * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)r2 * (1.0f / 2147483648.0f);
                r2 = r2 * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)r2 * (1.0f / 2147483648.0f);
            }
            vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);

            float pr[512], pi[512];
            pr[0] = in_r[0] + in_i[0];
            pi[0] = in_r[0] - in_i[0];
            for (int k = 1; k <= q; k++) {
                int m = half - k;
                float c = tw_c[k], s = tw_s[k];
                float kr = in_r[k], ki = in_i[k], mr = in_r[m], mi = in_i[m];
                float ar = kr + mr, ai = ki - mi;
                // INV pack:
                // pr[k] = ar - c*(ki+mi) - s*(kr-mr) = ar - c*ki - c*mi + s*mr - s*kr
                // pr[m] = ar + c*(ki+mi) + s*(kr-mr) = ar + c*ki + c*mi - s*mr + s*kr
                // pi[k] = ai + c*(kr-mr) - s*(ki+mi) = ai + c*kr - c*mr - s*ki - s*mi
                // pi[m] = -ai + c*(kr-mr) - s*(ki+mi) = -ai + c*kr - c*mr - s*ki - s*mi
                float pk_r, pk_i, pm_r, pm_i;
                if (pv == 0) {
                    pk_r = fmaf(-s, kr, fmaf( s, mr, fmaf(-c, mi, fmaf(-c, ki, ar))));
                    pm_r = fmaf( s, kr, fmaf(-s, mr, fmaf( c, mi, fmaf( c, ki, ar))));
                    pk_i = fmaf(-s, mi, fmaf(-s, ki, fmaf(-c, mr, fmaf( c, kr, ai))));
                    pm_i = fmaf(-s, mi, fmaf(-s, ki, fmaf(-c, mr, fmaf( c, kr, -ai))));
                } else if (pv == 1) {
                    pk_r = fmaf( s, mr, fmaf(-s, kr, fmaf(-c, mi, fmaf(-c, ki, ar))));
                    pm_r = fmaf(-s, mr, fmaf( s, kr, fmaf( c, mi, fmaf( c, ki, ar))));
                    pk_i = fmaf(-s, mi, fmaf(-s, ki, fmaf( c, kr, fmaf(-c, mr, ai))));
                    pm_i = fmaf(-s, mi, fmaf(-s, ki, fmaf( c, kr, fmaf(-c, mr, -ai))));
                } else if (pv == 2) {
                    // Swap ki/mi order:
                    pk_r = fmaf(-s, kr, fmaf( s, mr, fmaf(-c, ki, fmaf(-c, mi, ar))));
                    pm_r = fmaf( s, kr, fmaf(-s, mr, fmaf( c, ki, fmaf( c, mi, ar))));
                    pk_i = fmaf(-s, ki, fmaf(-s, mi, fmaf(-c, mr, fmaf( c, kr, ai))));
                    pm_i = fmaf(-s, ki, fmaf(-s, mi, fmaf(-c, mr, fmaf( c, kr, -ai))));
                } else {
                    // Swap mr/kr order on BOTH:
                    pk_r = fmaf( s, mr, fmaf(-s, kr, fmaf(-c, ki, fmaf(-c, mi, ar))));
                    pm_r = fmaf(-s, mr, fmaf( s, kr, fmaf( c, ki, fmaf( c, mi, ar))));
                    pk_i = fmaf(-s, ki, fmaf(-s, mi, fmaf( c, kr, fmaf(-c, mr, ai))));
                    pm_i = fmaf(-s, ki, fmaf(-s, mi, fmaf( c, kr, fmaf(-c, mr, -ai))));
                }
                pr[k] = pk_r; pi[k] = pk_i;
                pr[m] = pm_r; pi[m] = pm_i;
            }
            // INV zop = swap(FWD(swap))!
            amx_zop_fwd(half, C, pi, pr, out_i, out_r);
            for (int i = 0; i < half; i++) {
                if (f2u(ref_r[i]) != f2u(out_r[i])) inv_diffs++;
                if (f2u(ref_i[i]) != f2u(out_i[i])) inv_diffs++;
            }
        }
        printf("  FULL PORTABLE INV pv=%d (20 trials): diffs=%d/%d\n", pv, inv_diffs, 20*N);
    }

    free(tw_c); free(tw_s);
    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(r_inv);
    free(in_r); free(in_i); free(ref_r); free(ref_i); free(out_r); free(out_i);
}

int main(void) {
    test_full_zrop_64B(640, 20);
    test_full_zrop_64B(1024, 32);
    return 0;
}
