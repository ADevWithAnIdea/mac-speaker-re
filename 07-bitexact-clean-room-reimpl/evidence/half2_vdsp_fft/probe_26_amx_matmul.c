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

static void test_amx_2step_zop(int M, int R, int C) {
    // M = R * C (R=16, C=20 for M=320; R=16, C=32 for M=512)
    // Input x[r * C + c] for r = 0..R-1, c = 0..C-1
    // Step 1: 16-pt DFT along r (stride C):
    //   A[k1][c] = sum_{r=0}^{15} W_16^(k1 * r) * x[r * C + c]
    //   Accumulation order over r: 0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8!
    // Step 2: Twiddle multiply:
    //   B[k1][c] = A[k1][c] * W_M^(k1 * c)
    // Step 3: C-pt DFT along c:
    //   Y[k2 * 16 + k1] = sum_{c=0}^{C-1} W_C^(k2 * c) * B[k1][c]
    //   Accumulation order over c: 0, 1, 2, ..., C-1!
    // Note: check whether Step 2 (twiddle) is fused into Step 3 (i.e. B[k1][c] * W_C^(k2*c) = A[k1][c] * W_M^((k2*16+k1)*c)!)
    //   OR separate!
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, M, vDSP_DFT_FORWARD);
    float *in_r = alloc64(M + 16), *in_i = alloc64(M + 16);
    float *ref_r = alloc64(M + 16), *ref_i = alloc64(M + 16);

    uint32_t rng = 0x99881122u + M;
    for (int i = 0; i < M; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(c_fwd, in_r, in_i, ref_r, ref_i);

    const int ord16[16] = {0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8};

    // Test real-only input first (in_i = 0) AND full complex input!
    // Check 4 variants of Step 1 + Step 2 + Step 3:
    //   V0: Step 1 (separate real/imag FMA: all Wr*xr then all -Wi*xi), Step 2 separate twiddle (fma1), Step 3 (all Wr*br then all -Wi*bi)
    //   V1: Step 1 (interleaved: for each r, acc_r = fma(Wr,xr,acc_r), acc_r = fma(-Wi,xi,acc_r)), Step 2 separate, Step 3 interleaved
    //   V2: Step 1 (separate), Step 2 FUSED into Step 3 (no intermediate twiddle — wait: that would need 16 different C*C matrices! Probably separate twiddle!)
    //   V3: Check Step 1 using (x[r] + x[16-r]) and (x[r] - x[16-r])? No, earlier intra-group test proved
    //       (0, 1) had 14/14 and (0, 15) had 13/14 (1 was absorbed when cancelling 0 & 15)! That proves
    //       x[1] is added BEFORE x[15], NOT (x[1]+x[15]) first!
    //   Wait: check real-only (in_i = 0) FIRST to isolate Step 1 & Step 3 matrix entries and Step 2!
    for (int complex_in = 0; complex_in < 2; complex_in++) {
        float *tr = alloc64(M + 16), *ti = alloc64(M + 16);
        memcpy(tr, in_r, M * 4);
        if (complex_in) memcpy(ti, in_i, M * 4);
        vDSP_DFT_Execute(c_fwd, tr, ti, ref_r, ref_i);

        // Precompute W16, WM, WC in double -> float
        float W16r[16][16], W16i[16][16];
        for (int k = 0; k < 16; k++)
            for (int r = 0; r < 16; r++) {
                double ang = -2.0 * M_PI * k * r / 16.0;
                W16r[k][r] = (float)cos(ang);
                W16i[k][r] = (float)sin(ang);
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
                WCr[k][c] = (float)cos(ang);
                WCi[k][c] = (float)sin(ang);
            }

        for (int v = 0; v < 4; v++) {
            // v=0: separate re/im accumulation, twiddle fma1 (fma(c,r,-s*i))
            // v=1: separate re/im accumulation, twiddle non-fma
            // v=2: interleaved re/im accumulation, twiddle fma1
            // v=3: separate re/im accumulation, Step 1 WITHOUT exact 0/1 snapping on W16!
            float Ar[16][32], Ai[16][32];
            for (int k1 = 0; k1 < 16; k1++) {
                for (int c = 0; c < C; c++) {
                    float sr = 0.0f, si = 0.0f;
                    if (v == 2) {
                        for (int oi = 0; oi < 16; oi++) {
                            int r = ord16[oi];
                            float wr = W16r[k1][r], wi = W16i[k1][r];
                            float xr = tr[r * C + c], xi = ti[r * C + c];
                            sr = fmaf(wr, xr, sr); sr = fmaf(-wi, xi, sr);
                            si = fmaf(wr, xi, si); si = fmaf(wi, xr, si);
                        }
                    } else {
                        for (int oi = 0; oi < 16; oi++) {
                            int r = ord16[oi];
                            float wr = (v==3) ? (float)cos(-2.0*M_PI*k1*r/16.0) : W16r[k1][r];
                            float wi = (v==3) ? (float)sin(-2.0*M_PI*k1*r/16.0) : W16i[k1][r];
                            sr = fmaf(wr, tr[r * C + c], sr);
                            si = fmaf(wi, tr[r * C + c], si);
                        }
                        for (int oi = 0; oi < 16; oi++) {
                            int r = ord16[oi];
                            float wr = (v==3) ? (float)cos(-2.0*M_PI*k1*r/16.0) : W16r[k1][r];
                            float wi = (v==3) ? (float)sin(-2.0*M_PI*k1*r/16.0) : W16i[k1][r];
                            sr = fmaf(-wi, ti[r * C + c], sr);
                            si = fmaf(wr, ti[r * C + c], si);
                        }
                    }
                    // Twiddle W_M^(k1 * c)
                    double ang = -2.0 * M_PI * k1 * c / M;
                    float wc = (float)cos(ang), ws = (float)sin(ang);
                    if (v == 1) {
                        Ar[k1][c] = wc * sr - ws * si;
                        Ai[k1][c] = wc * si + ws * sr;
                    } else {
                        Ar[k1][c] = fmaf(wc, sr, -(ws * si));
                        Ai[k1][c] = fmaf(wc, si, ws * sr);
                    }
                }
            }
            float out_r[512], out_i[512];
            for (int k2 = 0; k2 < C; k2++) {
                for (int k1 = 0; k1 < 16; k1++) {
                    float sr = 0.0f, si = 0.0f;
                    if (v == 2) {
                        for (int c = 0; c < C; c++) {
                            sr = fmaf(WCr[k2][c], Ar[k1][c], sr); sr = fmaf(-WCi[k2][c], Ai[k1][c], sr);
                            si = fmaf(WCr[k2][c], Ai[k1][c], si); si = fmaf(WCi[k2][c], Ar[k1][c], si);
                        }
                    } else {
                        for (int c = 0; c < C; c++) {
                            sr = fmaf(WCr[k2][c], Ar[k1][c], sr);
                            si = fmaf(WCi[k2][c], Ar[k1][c], si);
                        }
                        for (int c = 0; c < C; c++) {
                            sr = fmaf(-WCi[k2][c], Ai[k1][c], sr);
                            si = fmaf(WCr[k2][c], Ai[k1][c], si);
                        }
                    }
                    out_r[k2 * 16 + k1] = sr;
                    out_i[k2 * 16 + k1] = si;
                }
            }
            int diffs = 0, max_ulp = 0;
            for (int i = 0; i < M; i++) {
                int dr = abs((int)f2u(ref_r[i]) - (int)f2u(out_r[i]));
                int di = abs((int)f2u(ref_i[i]) - (int)f2u(out_i[i]));
                if (dr) diffs++;
                if (di) diffs++;
                if (dr > max_ulp) max_ulp = dr;
                if (di > max_ulp) max_ulp = di;
            }
            printf("M=%3d (%s) V%d: diffs=%3d/%d max_ulp=%d | DC=(ref:%08x/%08x, ours:%08x/%08x)\n",
                   M, complex_in ? "CPLX" : "REAL", v, diffs, 2*M, max_ulp,
                   f2u(ref_r[0]), f2u(ref_i[0]), f2u(out_r[0]), f2u(out_i[0]));
        }
        free(tr); free(ti);
    }
    vDSP_DFT_DestroySetup(c_fwd);
    free(in_r); free(in_i); free(ref_r); free(ref_i);
}

int main(void) {
    test_amx_2step_zop(320, 16, 20);
    test_amx_2step_zop(512, 16, 32);
    return 0;
}
