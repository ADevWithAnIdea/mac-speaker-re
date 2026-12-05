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

static void test_zop_inv_swap(int M, int C) {
    vDSP_DFT_Setup inv = vDSP_DFT_zop_CreateSetup(NULL, M, vDSP_DFT_INVERSE);
    float *in_r = alloc64(M + 16), *in_i = alloc64(M + 16);
    float *ref_r = alloc64(M + 16), *ref_i = alloc64(M + 16);
    float *out_r = alloc64(M + 16), *out_i = alloc64(M + 16);
    uint32_t rng = 0x12345678u + M;
    int diffs = 0;
    for (int t = 0; t < 20; t++) {
        for (int i = 0; i < M; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        vDSP_DFT_Execute(inv, in_r, in_i, ref_r, ref_i);
        // Swap (in_i, in_r) -> FWD -> (out_i, out_r)!
        amx_zop_fwd(M, C, in_i, in_r, out_i, out_r);
        for (int i = 0; i < M; i++) {
            if (f2u(ref_r[i]) != f2u(out_r[i])) diffs++;
            if (f2u(ref_i[i]) != f2u(out_i[i])) diffs++;
        }
    }
    printf("vDSP_DFT_zop(M=%3d, 64B) INV via swap(FWD): diffs=%d/%d\n", M, diffs, 20*2*M);
    vDSP_DFT_DestroySetup(inv);
    free(in_r); free(in_i); free(ref_r); free(ref_i); free(out_r); free(out_i);
}

static void inspect_zrop_c0(int N, int C) {
    int half = N / 2;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_FORWARD);
    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *rr = alloc64(half + 16), *ri = alloc64(half + 16);
    float *zr = alloc64(half + 16), *zi = alloc64(half + 16);

    uint32_t rng = 0x77770000u + N;
    for (int r = 0; r < 16; r++) {
        rng = rng * 1664525u + 1013904223u; in_r[r * C] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, zr, zi);

    printf("\n=== N=%d (64B) c=0 only (in_i=0): zrop[k] vs 2*zop[k] for k=0..32 ===\n", N);
    for (int k = 0; k <= 32; k++) {
        int m = (k == 0) ? 0 : (half - k);
        float er = (k == 0) ? (zr[0] * 2.0f) : (zr[k] + zr[m]);
        float ei = (k == 0) ? (zr[0] * 2.0f) : (zi[k] - zi[m]);
        int dr = (int)f2u(rr[k]) - (int)f2u(er);
        int di = (int)f2u(ri[k]) - (int)f2u(ei);
        if (k < 18 || dr != 0 || di != 0) {
            printf("  k=%2d: zrop=(%08x,%08x) 2zop=(%08x,%08x) zop[k]=(%08x,%08x) zop[m]=(%08x,%08x) diff=(%d,%d)\n",
                   k, f2u(rr[k]), f2u(ri[k]), f2u(er), f2u(ei),
                   f2u(zr[k]), f2u(zi[k]), f2u(zr[m]), f2u(zi[m]), dr, di);
        }
    }

    // ALSO test single impulse in_r[0] = 1.0f, and in_r[C] = 1.0f, and in_i[0] = 1.0f!
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[C] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, zr, zi);
    printf("  Single impulse in_r[%d]=1: diffs vs 2*zop:", C);
    int d1 = 0;
    for (int k = 1; k < half; k++) {
        if (f2u(rr[k]) != f2u(zr[k]*2.0f) || f2u(ri[k]) != f2u(zi[k]*2.0f)) d1++;
    }
    printf(" %d/%d\n", d1, half - 1);
    for (int k = 1; k <= 8; k++) {
        printf("    k=%d: zrop=(%08x,%08x) 2zop=(%08x,%08x)\n",
               k, f2u(rr[k]), f2u(ri[k]), f2u(zr[k]*2.0f), f2u(zi[k]*2.0f));
    }

    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(c_fwd);
    free(in_r); free(in_i); free(rr); free(ri); free(zr); free(zi);
}

int main(void) {
    test_zop_inv_swap(320, 20);
    test_zop_inv_swap(512, 32);
    inspect_zrop_c0(640, 20);
    inspect_zrop_c0(1024, 32);
    return 0;
}
