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

static void amx_zop(int M, int C, const float *in_r, const float *in_i,
                    float *out_r, float *out_i, int inv, int s3_si_order) {
    const int ord16[16] = {0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8};
    double sgn = inv ? 1.0 : -1.0;

    float W16r[16][16], W16i[16][16];
    for (int k = 0; k < 16; k++)
        for (int r = 0; r < 16; r++) {
            double ang = sgn * 2.0 * M_PI * k * r / 16.0;
            W16r[k][r] = (float)cos(ang); W16i[k][r] = (float)sin(ang);
            if ((k * r) % 4 == 0) {
                int q = ((k * r) / 4) & 3;
                W16r[k][r] = (q==0)?1.0f:(q==2)?-1.0f:0.0f;
                W16i[k][r] = (q==1)?(float)sgn:(q==3)?(float)(-sgn):0.0f;
            }
        }

    float WCr[32][32], WCi[32][32];
    for (int k = 0; k < C; k++)
        for (int c = 0; c < C; c++) {
            double ang = sgn * 2.0 * M_PI * k * c / C;
            WCr[k][c] = (float)cos(ang); WCi[k][c] = (float)sin(ang);
        }

    // Step 1 + Step 2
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
                double ang = sgn * 2.0 * M_PI * k1 * c / M;
                float wc = (float)cos(ang), ws = (float)sin(ang);
                Ar[k1][c] = fmaf(-ws, si, wc * sr);
                Ai[k1][c] = fmaf( ws, sr, wc * si);
            }
        }
    }

    // Step 3
    for (int k2 = 0; k2 < C; k2++) {
        for (int k1 = 0; k1 < 16; k1++) {
            float sr = 0.0f, si = 0.0f;
            for (int c = 0; c < C; c++) {
                float wr = WCr[k2][c], wi = WCi[k2][c];
                sr = fmaf(wr, Ar[k1][c], sr); sr = fmaf(-wi, Ai[k1][c], sr);
                if (s3_si_order == 0) {
                    si = fmaf(wr, Ai[k1][c], si); si = fmaf(wi, Ar[k1][c], si);
                } else {
                    si = fmaf(wi, Ar[k1][c], si); si = fmaf(wr, Ai[k1][c], si);
                }
            }
            out_r[k2 * 16 + k1] = sr;
            out_i[k2 * 16 + k1] = si;
        }
    }
}

static void test_full_zop(int M, int C) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zop_CreateSetup(NULL, M, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zop_CreateSetup(NULL, M, vDSP_DFT_INVERSE);
    float *in_r = alloc64(M + 16), *in_i = alloc64(M + 16);
    float *ref_r = alloc64(M + 16), *ref_i = alloc64(M + 16);
    float *out_r = alloc64(M + 16), *out_i = alloc64(M + 16);

    uint32_t rng = 0x42420000u + M;
    for (int dir = 0; dir < 2; dir++) {
        for (int s3o = 0; s3o < 2; s3o++) {
            int diffs = 0, max_ulp = 0;
            for (int t = 0; t < 20; t++) {
                for (int i = 0; i < M; i++) {
                    rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
                    rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
                }
                vDSP_DFT_Execute(dir == 0 ? fwd : inv, in_r, in_i, ref_r, ref_i);
                amx_zop(M, C, in_r, in_i, out_r, out_i, dir, s3o);
                for (int i = 0; i < M; i++) {
                    int dr = abs((int)f2u(ref_r[i]) - (int)f2u(out_r[i]));
                    int di = abs((int)f2u(ref_i[i]) - (int)f2u(out_i[i]));
                    if (dr) diffs++;
                    if (di) diffs++;
                    if (dr > max_ulp) max_ulp = dr;
                    if (di > max_ulp) max_ulp = di;
                }
            }
            printf("FULL vDSP_DFT_zop(M=%3d, 64B) %s s3_order=%d (20 trials): diffs=%d/%d max_ulp=%d\n",
                   M, dir == 0 ? "FWD" : "INV", s3o, diffs, 20*2*M, max_ulp);
        }
    }
    vDSP_DFT_DestroySetup(fwd); vDSP_DFT_DestroySetup(inv);
    free(in_r); free(in_i); free(ref_r); free(ref_i); free(out_r); free(out_i);
}

static void probe_zrop_stage2_tree(int N, int C) {
    int half = N / 2;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *out_r = alloc64(half + 16), *out_i = alloc64(half + 16);
    float eps = 0x1p-24f;

    printf("\n=== Stage 2 DC tree of vDSP_DFT_zrop(N=%d, 64B, inner_len=%d) ===\n", N, C);
    for (int b = 1; b < C; b++) {
        int surv = 0;
        for (int c = 1; c < C; c++) {
            if (c == b) continue;
            memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
            in_r[0] = 2.0f; in_r[b] = -2.0f; in_r[c] = eps;
            vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
            if (out_r[0] != 0.0f) surv++;
        }
        printf("  (0,%2d):%2d", b, surv);
        if (b % 8 == 0) printf("\n");
    }
    printf("\n");

    // Isolate Step 1 (c=0 only, in_i=0) on zrop(N, 64B) vs 2*zop(half, 64B)!
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_FORWARD);
    float *zr = alloc64(half + 16), *zi = alloc64(half + 16);
    uint32_t rng = 0x77770000u + N;
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    for (int r = 0; r < 16; r++) {
        rng = rng * 1664525u + 1013904223u; in_r[r * C] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, zr, zi);
    int d_s1 = 0;
    for (int k = 1; k < half; k++) {
        int m = half - k;
        float er = zr[k] + zr[m], ei = zi[k] - zi[m];
        if (f2u(out_r[k]) != f2u(er) || f2u(out_i[k]) != f2u(ei)) d_s1++;
    }
    printf("  zrop(%d, 64B) Step1-only (c=0, in_i=0) vs zop+unpack: diffs=%d/%d\n", N, d_s1, half-1);

    // Isolate Step 3 (r=0 only, in_i=0) on zrop(N, 64B) vs zop+unpack!
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    for (int c = 0; c < C; c++) {
        rng = rng * 1664525u + 1013904223u; in_r[c] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, zr, zi);
    int d_s3 = 0, d_s3_k1eq0 = 0;
    for (int k = 1; k < half; k++) {
        int m = half - k;
        float er = zr[k] + zr[m], ei = zi[k] - zi[m];
        if (f2u(out_r[k]) != f2u(er) || f2u(out_i[k]) != f2u(ei)) {
            d_s3++;
            if ((k % 16) == 0) d_s3_k1eq0++;
        }
    }
    printf("  zrop(%d, 64B) Step3-only (r=0, in_i=0) vs zop+unpack: diffs=%d/%d (k%%16==0 diffs=%d)\n",
           N, d_s3, half-1, d_s3_k1eq0);

    // Isolate Step 2 (single impulse in_r[1]=0.3f, in_i[1]=0.7f) on zrop(N, 64B) vs zop+unpack!
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[1] = 0.3f; in_i[1] = 0.7f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, zr, zi);
    // Print k=1..4
    for (int k = 1; k <= 4; k++) {
        int m = half - k;
        float ar = zr[k]+zr[m], ai = zi[k]-zi[m], br = zi[k]+zi[m], bi = zr[m]-zr[k];
        double ang = 2.0 * M_PI * k / N;
        float c = (float)cos(ang), s = (float)sin(ang);
        float ur = ar + (c*br + s*bi), ui = ai + (c*bi - s*br);
        printf("    impulse c=1 k=%d: zrop=(%08x,%08x) zop+unp=(%08x,%08x) diff=(%d,%d)\n",
               k, f2u(out_r[k]), f2u(out_i[k]), f2u(ur), f2u(ui),
               (int)f2u(out_r[k])-(int)f2u(ur), (int)f2u(out_i[k])-(int)f2u(ui));
    }

    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(c_fwd);
    free(in_r); free(in_i); free(out_r); free(out_i); free(zr); free(zi);
}

int main(void) {
    test_full_zop(320, 20);
    test_full_zop(512, 32);
    probe_zrop_stage2_tree(640, 20);
    probe_zrop_stage2_tree(1024, 32);
    return 0;
}
