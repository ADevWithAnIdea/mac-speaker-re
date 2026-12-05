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

// Compute pr[k], pi[k], pr[m], pi[m] from one of several candidate pack formulas
static void test_inv_pack_candidates(int N, int C) {
    int half = N / 2, q = N / 4;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup r_inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup c_inv = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_INVERSE);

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

    // Test ONLY pair (k=3, m=half-3) with random (kr, ki, mr, mi) over 10 trials!
    // Wait: FIRST check if ONLY in_r[0], in_i[0] matches swap(amx_zop_fwd)!
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[0] = 0.3f; in_i[0] = 0.7f;
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
    pr[0] = 1.0f; pi[0] = -0.4f;
    amx_zop_fwd(half, C, pi, pr, out_i, out_r);
    int d0 = 0;
    for (int i = 0; i < half; i++) if (f2u(ref_r[i])!=f2u(out_r[i]) || f2u(ref_i[i])!=f2u(out_i[i])) d0++;
    printf("=== N=%d (64B) INV ===\n  k=0 only diffs: %d/%d\n", N, d0, half);

    // Check k=q only!
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[q] = 0.3f; in_i[q] = 0.7f;
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
    printf("  k=q only: ref[0]=(%08x,%08x) | 2*r=%08x -2*i=%08x | with cq: pr=%08x pi=%08x\n",
           f2u(ref_r[0]), f2u(ref_i[0]), f2u(0.6f), f2u(-1.4f),
           f2u(0.6f + tw_c[q]*1.4f), f2u(-1.4f));

    // Check SINGLE pair k=3, m=half-3 across MANY candidate pack formulas!
    // Candidates:
    //   0: non-FMA standard: tr = c*di + s*dr, ti = c*dr - s*di; pr[k]=ar-tr, pi[k]=ai+ti, pr[m]=ar+tr, pi[m]=ti-ai
    //   1: FMA1 standard:    tr = fma(c, di, s*dr), ti = fma(c, dr, -s*di)
    //   2: FMA2 standard:    tr = fma(s, dr, c*di), ti = fma(-s, di, c*dr)
    //   3: Fused 2-FMA into ar/ai (using dr, di):
    //        pr[k] = fma(-s, dr, fma(-c, di, ar)), pr[m] = fma(s, dr, fma(c, di, ar))
    //        pi[k] = fma(-s, di, fma(c, dr, ai)),  pi[m] = fma(-s, di, fma(c, dr, -ai))
    //   4: Fused 2-FMA into ar/ai (s first, then c):
    //        pr[k] = fma(-c, di, fma(-s, dr, ar)), pr[m] = fma(c, di, fma(s, dr, ar))
    //        pi[k] = fma(c, dr, fma(-s, di, ai)),  pi[m] = fma(c, dr, fma(-s, di, -ai))
    //   5..28: ALL 4! = 24 permutations of the 4 expanded FMA terms on top of ar/ai!
    //   AND ALSO check if zrop_inv uses amx_zop_inv (via vDSP_DFT_zop) vs amx_zop_fwd!
    //   WAIT: in probe_37, Hermitian input had out_r[0], [1], [3] EXACT for swap(amx_zop_fwd)!
    //   Let's test candidates 0..4 PLUS all 24 permutations of expanded 4-FMA for pr and pi INDEPENDENTLY!
    //   How? Put ONLY k=3, m=half-3, and check ref_r[0..half-1] and ref_i[0..half-1]!
    //   EVEN FASTER: we can check `pr` and `pi` against `vDSP_DFT_zop(INV)` on the EXACT SAME input!
    int kk = 3, mm = half - 3;
    float c = tw_c[kk], s = tw_s[kk];
    float kr = 0.3f, ki = 0.7f, mr = -0.5f, mi = 0.2f;
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[kk] = kr; in_i[kk] = ki; in_r[mm] = mr; in_i[mm] = mi;
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);

    // Helper: test a given (pk_r, pk_i, pm_r, pm_i) by running amx_zop_inv and counting diffs!
    float ar = kr + mr, ai = ki - mi, dr = kr - mr, di = ki + mi;
    for (int cand = 0; cand < 10; cand++) {
        float pkr=0, pki=0, pmr=0, pmi=0;
        if (cand == 0) {
            float tr = c*di + s*dr, ti = c*dr - s*di;
            pkr = ar - tr; pki = ai + ti; pmr = ar + tr; pmi = ti - ai;
        } else if (cand == 1) {
            float tr = fmaf(c, di, s*dr), ti = fmaf(c, dr, -(s*di));
            pkr = ar - tr; pki = ai + ti; pmr = ar + tr; pmi = ti - ai;
        } else if (cand == 2) {
            float tr = fmaf(s, dr, c*di), ti = fmaf(-s, di, c*dr);
            pkr = ar - tr; pki = ai + ti; pmr = ar + tr; pmi = ti - ai;
        } else if (cand == 3) {
            pkr = fmaf(-s, dr, fmaf(-c, di, ar)); pmr = fmaf(s, dr, fmaf(c, di, ar));
            pki = fmaf(-s, di, fmaf(c, dr, ai));  pmi = fmaf(-s, di, fmaf(c, dr, -ai));
        } else if (cand == 4) {
            pkr = fmaf(-c, di, fmaf(-s, dr, ar)); pmr = fmaf(c, di, fmaf(s, dr, ar));
            pki = fmaf(c, dr, fmaf(-s, di, ai));  pmi = fmaf(c, dr, fmaf(-s, di, -ai));
        } else if (cand == 5) {
            // Exact same structure as FWD unpack with (c -> -c, s -> s) on re and (c -> -c, s -> s) on im?
            // Wait: FWD was:
            //   rk = fma(-s, kr, fma( s, mr, fma( c, mi, fma( c, ki, ar))))
            //   ik = fma(-s, mi, fma(-s, ki, fma(-c, kr, fma( c, mr, ai))))
            // For INV, swap signs on c (since W_N^(-k) = conj(W_N^k) -> s -> -s, AND in INV it's +i*O instead of -i*O -> c -> -c, s -> +s!):
            //   pkr = fma(-s, kr, fma( s, mr, fma(-c, mi, fma(-c, ki, ar))))
            //   pki = fma(-s, mi, fma(-s, ki, fma( c, kr, fma(-c, mr, ai))))  <-- NOTICE: -c*mr FIRST, then +c*kr!!
            pkr = fmaf(-s, kr, fmaf( s, mr, fmaf(-c, mi, fmaf(-c, ki, ar))));
            pmr = fmaf( s, kr, fmaf(-s, mr, fmaf( c, mi, fmaf( c, ki, ar))));
            pki = fmaf(-s, mi, fmaf(-s, ki, fmaf( c, kr, fmaf(-c, mr, ai))));
            pmi = fmaf(-s, mi, fmaf(-s, ki, fmaf( c, kr, fmaf(-c, mr, -ai))));
        } else if (cand == 6) {
            // What if INV calls FWD-like unpack with SWAP(r, i) (conjugate trick!) BEFORE swap(amx_zop_fwd)!!
            // OMG!! CHECK CONJUGATE TRICK FOR REAL IFFT!!
            // In conjugate trick: swap(in_r, in_i), negate? Wait:
            //   If you swap (r, i) of input: X' = (ki, kr), X'_m = (mi, mr)!
            //   Run FWD unpack on X' -> produces Z' = (pi, pr)!
            //   Then run amx_zop_fwd on Z' -> produces (out_i, out_r)!
            // TEST THAT EXACT FORMULA RIGHT HERE!!
            // In FWD unpack on (kr'=ki, ki'=kr, mr'=mi, mi'=mr):
            //   ar' = ki + mi, ai' = kr - mr
            //   Wait: check sign of DC: (ki + kr) -> no, DC is (kr+ki, kr-ki)!
            //   Check sign of k: FWD unpack on (kr'=kr, ki'=-ki) (conjugate input!):
            //     ar' = kr + mr, ai' = -ki + mi = -ai!
            //     rk' = fma(-s, kr, fma( s, mr, fma( c, -mi, fma( c, -ki, ar)))) = pkr!!
            //     ik' = fma(-s, -mi, fma(-s, -ki, fma(-c, kr, fma( c, mr, -ai)))) = -pki!!
            //     -> NEGATE ik' = pki!!
            //     Wait: negating (fmaf(s, mi, fmaf(s, ki, fmaf(-c, kr, fmaf(c, mr, -ai)))))!
            pkr = fmaf(-s, kr, fmaf( s, mr, fmaf( c, -mi, fmaf( c, -ki, ar))));
            pmr = fmaf( s, kr, fmaf(-s, mr, fmaf(-c, -mi, fmaf(-c, -ki, ar))));
            pki = -(fmaf(-s, -mi, fmaf(-s, -ki, fmaf(-c, kr, fmaf( c, mr, -ai)))));
            pmi = -(fmaf(-s, -mi, fmaf(-s, -ki, fmaf(-c, kr, fmaf( c, mr,  ai)))));
        } else if (cand == 7) {
            // What if INV runs amx_zop_fwd(in_r, -in_i) -> negate imag? Same as cand 6!
            // What if INV runs pack with (c, s) using +0.5/-0.5 scaling?
            float tr = fmaf(-s, kr, fmaf( s, mr, fmaf(-c, mi, -(c*ki))));
            float ti = fmaf(-s, mi, fmaf(-s, ki, fmaf( c, kr, -(c*mr))));
            pkr = ar + tr; pmr = ar - tr; pki = ai + ti; pmi = ti - ai;
        } else if (cand == 8) {
            // Check: what if INV does NOT use swap(amx_zop_fwd), i.e., check against vDSP_DFT_zop(INV) directly!
            float tr = fmaf(-s, kr, fmaf( s, mr, fmaf(-c, mi, fmaf(-c, ki, ar))));
            float tm = fmaf( s, kr, fmaf(-s, mr, fmaf( c, mi, fmaf( c, ki, ar))));
            pkr = tr; pmr = tm;
            pki = fmaf(-s, mi, fmaf(-s, ki, fmaf(-c, mr, fmaf( c, kr, ai))));
            pmi = fmaf(-s, mi, fmaf(-s, ki, fmaf(-c, mr, fmaf( c, kr, -ai))));
        } else {
            // cand == 9: check (kr + mr) then (ki + mi) vs (mr - kr)!
            pkr = fmaf(-s, kr, fmaf( s, mr, fmaf(-c, di, ar)));
            pmr = fmaf( s, kr, fmaf(-s, mr, fmaf( c, di, ar)));
            pki = fmaf(-s, di, fmaf( c, kr, fmaf(-c, mr, ai)));
            pmi = fmaf(-s, di, fmaf( c, kr, fmaf(-c, mr, -ai)));
        }
        memset(pr, 0, half * 4); memset(pi, 0, half * 4);
        pr[kk] = pkr; pi[kk] = pki; pr[mm] = pmr; pi[mm] = pmi;
        amx_zop_fwd(half, C, pi, pr, out_i, out_r);
        int d = 0, mu = 0;
        for (int i = 0; i < half; i++) {
            int dr_ = abs((int)f2u(ref_r[i]) - (int)f2u(out_r[i]));
            int di_ = abs((int)f2u(ref_i[i]) - (int)f2u(out_i[i]));
            if (dr_) d++;
            if (di_) d++;
            if (dr_ > mu) mu = dr_;
            if (di_ > mu) mu = di_;
        }
        printf("  pair(3, %d) cand %d: diffs=%3d/%d max_ulp=%d\n", mm, cand, d, N, mu);
    }

    // Check ALSO: what if we test cand 5 and cand 6 on FULL random input (all 320 bins)?!
    uint32_t rng = 0xBEEF0000u + N;
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
    for (int cand = 5; cand <= 6; cand++) {
        pr[0] = in_r[0] + in_i[0]; pi[0] = in_r[0] - in_i[0];
        for (int k = 1; k <= q; k++) {
            int m = half - k;
            float ck = tw_c[k], sk = tw_s[k];
            float r_k = in_r[k], i_k = in_i[k], r_m = in_r[m], i_m = in_i[m];
            float a_r = r_k + r_m, a_i = i_k - i_m;
            if (cand == 5) {
                pr[k] = fmaf(-sk, r_k, fmaf( sk, r_m, fmaf(-ck, i_m, fmaf(-ck, i_k, a_r))));
                pr[m] = fmaf( sk, r_k, fmaf(-sk, r_m, fmaf( ck, i_m, fmaf( ck, i_k, a_r))));
                pi[k] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf( ck, r_k, fmaf(-ck, r_m, a_i))));
                pi[m] = fmaf(-sk, i_m, fmaf(-sk, i_k, fmaf( ck, r_k, fmaf(-ck, r_m, -a_i))));
            } else {
                pr[k] = fmaf(-sk, r_k, fmaf( sk, r_m, fmaf( ck, -i_m, fmaf( ck, -i_k, a_r))));
                pr[m] = fmaf( sk, r_k, fmaf(-sk, r_m, fmaf(-ck, -i_m, fmaf(-ck, -i_k, a_r))));
                pi[k] = -(fmaf(-sk, -i_m, fmaf(-sk, -i_k, fmaf(-ck, r_k, fmaf( ck, r_m, -a_i)))));
                pi[m] = -(fmaf(-sk, -i_m, fmaf(-sk, -i_k, fmaf(-ck, r_k, fmaf( ck, r_m,  a_i)))));
            }
        }
        amx_zop_fwd(half, C, pi, pr, out_i, out_r);
        int d = 0, mu = 0;
        for (int i = 0; i < half; i++) {
            int dr_ = abs((int)f2u(ref_r[i]) - (int)f2u(out_r[i]));
            int di_ = abs((int)f2u(ref_i[i]) - (int)f2u(out_i[i]));
            if (dr_) d++;
            if (di_) d++;
            if (dr_ > mu) mu = dr_;
            if (di_ > mu) mu = di_;
        }
        printf("  FULL random cand %d: diffs=%3d/%d max_ulp=%d\n", cand, d, N, mu);
    }

    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(r_inv); vDSP_DFT_DestroySetup(c_inv);
    free(tw_c); free(tw_s); free(in_r); free(in_i); free(ref_r); free(ref_i); free(out_r); free(out_i); free(pr); free(pi);
}

int main(void) {
    test_inv_pack_candidates(640, 20);
    test_inv_pack_candidates(1024, 32);
    return 0;
}
