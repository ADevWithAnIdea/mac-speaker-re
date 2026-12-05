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

static void probe_inv_64B(int N, int C) {
    int half = N / 2, q = N / 4;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup r_inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup c_inv = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_INVERSE);

    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *ref_r = alloc64(half + 16), *ref_i = alloc64(half + 16);
    float *out_r = alloc64(half + 16), *out_i = alloc64(half + 16);

    // Extract twiddles from FWD x[1]=1
    float *tw_c = calloc(q + 1, sizeof(float));
    float *tw_s = calloc(q + 1, sizeof(float));
    in_i[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, ref_r, ref_i);
    for (int k = 1; k < q; k++) { tw_c[k] = ref_r[k] * 0.5f; tw_s[k] = -ref_i[k] * 0.5f; }
    tw_c[q] = -ref_r[q] * 0.5f; tw_s[q] = -ref_i[q] * 0.5f;

    printf("=== N=%d (64B) INV probe ===\n", N);

    // 1. Check Hermitian-symmetric input (in_r[m]=in_r[k], in_i[m]=-in_i[k]) -> pure even output (out_i == 0)!
    //    Wait: check ALSO pure real symmetric (in_i = 0, in_r[m] = in_r[k])!
    uint32_t rng = 0x11223344u + N;
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[0] = 0.5f; in_i[0] = 0.5f;
    for (int k = 1; k < q; k++) {
        rng = rng * 1664525u + 1013904223u;
        float vr = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u;
        float vi = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        in_r[k] = in_r[half - k] = vr;
        in_i[k] = vi; in_i[half - k] = -vi;
    }
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
    // Compare against zop_inv(2*in_r, 2*in_i)!
    float *pr = alloc64(half + 16), *pi = alloc64(half + 16);
    pr[0] = in_r[0] + in_i[0]; pi[0] = in_r[0] - in_i[0];
    for (int k = 1; k < half; k++) { pr[k] = in_r[k] * 2.0f; pi[k] = in_i[k] * 2.0f; }
    amx_zop_fwd(half, C, pi, pr, out_i, out_r);
    int d_herm_re = 0, d_herm_im = 0;
    for (int i = 0; i < half; i++) {
        if (f2u(ref_r[i]) != f2u(out_r[i])) d_herm_re++;
        if (f2u(ref_i[i]) != f2u(out_i[i])) d_herm_im++;
    }
    printf("  1. Hermitian input (dr=di=0) vs swap(amx_zop_fwd): diffs=(re:%d, im:%d)/%d\n", d_herm_re, d_herm_im, half);
    // Also check DC tree of INV (put +2 at 0, -2 at b, eps at c on in_r[b]=in_r[half-b] or just in_r[b]!)
    // Wait: check if INV pointer alignment sensitivity is on INPUT or OUTPUT!
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
    float *tr = alloc64(half + 16), *ti = alloc64(half + 16);
    float *or_ = alloc64(half + 16), *oi = alloc64(half + 16);
    memcpy(tr + 4, in_r, half * 4); memcpy(ti + 4, in_i, half * 4);
    vDSP_DFT_Execute(r_inv, tr + 4, ti + 4, or_, oi);
    int d_inal = 0;
    for (int i = 0; i < half; i++) if (f2u(ref_r[i])!=f2u(or_[i]) || f2u(ref_i[i])!=f2u(oi[i])) d_inal++;
    vDSP_DFT_Execute(r_inv, in_r, in_i, or_ + 4, oi + 4);
    int d_outal = 0;
    for (int i = 0; i < half; i++) if (f2u(ref_r[i])!=f2u(or_[4+i]) || f2u(ref_i[i])!=f2u(oi[4+i])) d_outal++;
    printf("  2. INV alignment sensitivity: in+16B diffs=%d, out+16B diffs=%d\n", d_inal, d_outal);

    // 3. Probe INV DC tree on in_r[0..half-1] (which b cancel 0 before all non-group c)!
    // Wait: for INV, out_r[0] = sum_k pr[k] = (in_r[0]+in_i[0]) + sum_{k=1..half-1} pr[k]!
    // Notice pr[k] + pr[m] = 2*(in_r[k] + in_r[m])! So if we put in_r[k]=in_r[m], pr[k]=2*in_r[k]!
    // Even simpler: put in_r[0] = 2.0f, in_r[b] = -1.0f, in_r[half-b] = -1.0f (so pr[0]=2, pr[b]=-2 -> wait, pr[half-b]=-2 too! Put -0.5 at b and -0.5 at half-b so pr[b]=-1, pr[m]=-1? No, we want ONE pr[b]=-2!)
    // Actually: just check out_r[0] = sum_k pr[k] with in_r[0]=1, in_i[0]=1 (pr[0]=2, pi[0]=0),
    //   and for a single k: pr[k]+pr[m] = 2*(in_r[k]+in_r[m]), so put in_r[b]=-1.0f -> wait, that puts -1+s*1 at pr[b] and -1-s*1 at pr[m]!
    // BETTER: compare ref_r[0], ref_i[0] for Hermitian input (1) above!
    printf("  3. Hermitian out[0..3]:\n");
    // Re-run Hermitian input
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[0] = 0.5f; in_i[0] = 0.5f;
    rng = 0x11223344u + N;
    for (int k = 1; k < q; k++) {
        rng = rng * 1664525u + 1013904223u; float vr = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float vi = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        in_r[k] = in_r[half - k] = vr;
        in_i[k] = vi; in_i[half - k] = -vi;
    }
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
    for (int i = 0; i < 4; i++) {
        printf("    [%d] zrop_inv=(%08x, %08x) swap_fwd=(%08x, %08x) diff=(%d,%d)\n",
               i, f2u(ref_r[i]), f2u(ref_i[i]), f2u(out_r[i]), f2u(out_i[i]),
               (int)f2u(ref_r[i])-(int)f2u(out_r[i]), (int)f2u(ref_i[i])-(int)f2u(out_i[i]));
    }
    // Check ALSO: what is out_i[0..3] for Hermitian input?! If pr[k]=2*in_r[k], pi[k]=2*in_i[k] EXACTLY,
    // then out_i should be ~0 (1e-8)! Look at ref_i[0..3] vs out_i[0..3]!

    // 4. Test SINGLE pair k=1, m=half-1: in_r[1]=0.3, in_i[1]=0.7, in_r[m]=-0.5, in_i[m]=0.2 ->
    //    Check ref_r[0], ref_i[0] (which = pr[1]+pr[m], pi[1]+pi[m]) AND ref_r[1], ref_i[1]!
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[1] = 0.3f; in_i[1] = 0.7f; in_r[half - 1] = -0.5f; in_i[half - 1] = 0.2f;
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
    // Compute what pr[1], pi[1], pr[m], pi[m] MUST be in double precision!
    // Wait: we can invert out = zop_inv(p) by running zop_fwd(out) / half!!
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_FORWARD);
    vDSP_DFT_Execute(c_fwd, ref_r, ref_i, tr, ti);
    printf("  4. Recovered pack p[1] and p[m] (from zop_fwd(ref)/%d):\n", half);
    printf("    p[1] ~ (%.9g, %.9g)  p[m] ~ (%.9g, %.9g)\n",
           tr[1]/half, ti[1]/half, tr[half-1]/half, ti[half-1]/half);
    // Check ref_r[0] and ref_i[0] directly!
    // Note: in amx_zop_inv, out_r[0] = sum_k pr[k], out_i[0] = sum_k pi[k]!
    // And since ONLY k=1 and k=m are nonzero:
    //   pr[1] + pr[m] = 2*(in_r[1] + in_r[m]) = 2*(0.3 - 0.5) = -0.4!
    //   pi[1] + pi[m] = 2*(c*(kr-mr) - s*(ki+mi))!
    float kr = 0.3f, ki = 0.7f, mr = -0.5f, mi = 0.2f;
    float c = tw_c[1], s = tw_s[1];
    printf("    ref[0]=(%08x, %08x) | 2*(kr+mr)=%08x | 2*(c*(kr-mr)-s*(ki+mi))=%08x\n",
           f2u(ref_r[0]), f2u(ref_i[0]), f2u(2.0f*(kr+mr)),
           f2u(2.0f*(c*(kr-mr) - s*(ki+mi))));

    // 5. Check SINGLE impulse in_r[1] = 0.3f (only 1 non-zero input!) -> compare against pack+swap_fwd
    //    AND check ALL 4 possible ways pack computes pr[1], pi[1], pr[m], pi[m] when kr=0.3, mr=0, ki=0, mi=0!
    //    Notice: for kr=0.3 ONLY, pr[1] = 0.3 - s*0.3, pr[m] = 0.3 + s*0.3, pi[1] = pi[m] = c*0.3!
    //    Check ref_r[0] (= pr[1] + pr[m]) AND ref_i[0] (= pi[1] + pi[m])!
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[1] = 1.0f;
    vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
    // For in_r[1] = 1.0f, mathematically:
    //   out_r[n] = 2*cos(2*pi*2n/N), out_i[n] = 2*cos(2*pi*(2n+1)/N)
    //   Specifically out_r[0] = 2.0, out_i[0] = 2*cos(2*pi/N)!
    printf("  5. Single impulse in_r[1]=1.0f: ref[0]=(%08x, %08x) vs (2.0, 2*c=%08x)\n",
           f2u(ref_r[0]), f2u(ref_i[0]), f2u(2.0f * c));
    // Test in_r[k] = 1.0f for k = 1..15 and see where ref_r[0] == 0x3fffffff!!
    int inv_3fff = 0;
    for (int k = 1; k < q; k++) {
        memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
        in_r[k] = 1.0f;
        vDSP_DFT_Execute(r_inv, in_r, in_i, ref_r, ref_i);
        if (f2u(ref_r[0]) != 0x40000000u) inv_3fff++;
    }
    printf("     in_r[k]=1.0f (k=1..%d): ref_r[0] != 2.0 count = %d\n", q-1, inv_3fff);

    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(r_inv);
    vDSP_DFT_DestroySetup(c_inv); vDSP_DFT_DestroySetup(c_fwd);
    free(tw_c); free(tw_s); free(in_r); free(in_i); free(ref_r); free(ref_i);
    free(out_r); free(out_i); free(pr); free(pi); free(tr); free(ti); free(or_); free(oi);
}

int main(void) {
    probe_inv_64B(640, 20);
    probe_inv_64B(1024, 32);
    return 0;
}
