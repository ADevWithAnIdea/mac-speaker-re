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

static void test_fused_unpack_64B(int N) {
    int half = N / 2, q = N / 4;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup r_inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup c_inv = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_INVERSE);

    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *rr = alloc64(half + 16), *ri = alloc64(half + 16);
    float *zr = alloc64(half + 16), *zi = alloc64(half + 16);

    // 1. Check x[0]=1 fingerprint: (2.0f + s) - s vs rr[k]!
    in_r[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    int d_fp = 0;
    for (int k = 1; k < q; k++) {
        float s = (float)sin(2.0 * M_PI * k / N);
        float pred_k = fmaf(-s, 1.0f, fmaf(s, 1.0f, 2.0f));
        float pred_m = fmaf( s, 1.0f, fmaf(-s, 1.0f, 2.0f));
        if (f2u(rr[k]) != f2u(pred_k)) d_fp++;
        if (f2u(rr[half - k]) != f2u(pred_m)) d_fp++;
    }
    printf("N=%4d x[0]=1 (2+s)-s fingerprint diffs: %d/%d\n", N, d_fp, half - 2);

    // 2. Check in_r[0]=0.3f, in_i[0]=0: fmaf(-c, 0.3, c*0.3) vs ri[k]!
    in_r[0] = 0.3f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    int d_im1 = 0, d_im2 = 0;
    for (int k = 1; k < q; k++) {
        float c = (float)cos(2.0 * M_PI * k / N);
        float p1 = fmaf(-c, 0.3f, c * 0.3f);
        float p2 = fmaf( c, 0.3f, -(c * 0.3f));
        if (f2u(ri[k]) != f2u(p1)) d_im1++;
        if (f2u(ri[k]) != f2u(p2)) d_im2++;
    }
    printf("N=%4d in_r[0]=0.3 im diffs: fma(-c,0.3,c*0.3)=%d fma(c,0.3,-c*0.3)=%d (out of %d)\n",
           N, d_im1, d_im2, q - 1);

    // 3. Test FULL random complex input against ALL fused FMA orders on top of vDSP_DFT_zop(half, 64B)!
    uint32_t rng = 0x1234ABCDu + N;
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, zr, zi);

    // Note: in u_r[k] = ar + tr, u_r[m] = ar - tr:
    //   ar = zr[k] + zr[m], ai = zi[k] - zi[m]
    //   br = zi[k] + zi[m], bi = zr[m] - zr[k]
    //   Wait: if bi is NOT precomputed, we have 4 terms:
    //     Re[k] = zr[k] + zr[m] + c*(zi[k]+zi[m]) + s*zr[m] - s*zr[k]
    //     Im[k] = zi[k] - zi[m] - s*(zi[k]+zi[m]) + c*zr[m] - c*zr[k]
    //   Notice:
    //     - If we do:
    //       V0: ar=zr[k]+zr[m], ai=zi[k]-zi[m], br=zi[k]+zi[m];
    //           r_k = fmaf(-s, zr[k], fmaf(s, zr[m], fmaf(c, br, ar)));
    //           i_k = fmaf(-c, zr[k], fmaf(c, zr[m], fmaf(-s, br, ai)));
    //       V1: tr = fmaf(-s, zr[k], fmaf(s, zr[m], c*br));  -- no, that wouldn't give (2+s)-s for x[0]=1!
    //       V2: r_k = fmaf(c, br, fmaf(-s, zr[k], fmaf(s, zr[m], ar)));
    //           i_k = fmaf(-s, br, fmaf(-c, zr[k], fmaf(c, zr[m], ai)));
    //       V3: Expand br too!
    //           r_k = zr[k]+zr[m]; r_k = fmaf(s, zr[m], r_k); r_k = fmaf(-s, zr[k], r_k);
    //           r_k = fmaf(c, zi[k], r_k); r_k = fmaf(c, zi[m], r_k);
    //       V4: Exact 4-term FMA starting from zr[k]+zr[m], adding (c*zi[k]+c*zi[m]) with FMA
    //       V5: What about using (1-s)*zr[k] + (1+s)*zr[m]?! No, we already tested that (24/319 diffs on x[0]=1)!
    //       V6: Wait: what about u_r[k] = fmaf(c, zi[k]+zi[m], fmaf(-s, zr[k], fmaf(s, zr[m], zr[k]+zr[m])))
    //           vs starting from zr[k], then +zr[m], etc.
    for (int v = 0; v < 8; v++) {
        int d_k = 0, d_m = 0, d_q = 0;
        for (int k = 1; k < q; k++) {
            int m = half - k;
            double ang = 2.0 * M_PI * k / N;
            float c = (float)cos(ang), s = (float)sin(ang);
            float zk_r = zr[k], zk_i = zi[k], zm_r = zr[m], zm_i = zi[m];
            float ar = zk_r + zm_r, ai = zk_i - zm_i, br = zk_i + zm_i;
            float rk = 0, ik = 0, rm = 0, im_ = 0;
            if (v == 0) {
                rk  = fmaf(-s, zk_r, fmaf(s, zm_r, fmaf(c, br, ar)));
                ik  = fmaf(-c, zk_r, fmaf(c, zm_r, fmaf(-s, br, ai)));
                rm  = fmaf( s, zk_r, fmaf(-s, zm_r, fmaf(-c, br, ar)));
                im_ = fmaf(-c, zk_r, fmaf(c, zm_r, fmaf(-s, br, -ai)));
            } else if (v == 1) {
                rk  = fmaf(c, br, fmaf(-s, zk_r, fmaf(s, zm_r, ar)));
                ik  = fmaf(-s, br, fmaf(-c, zk_r, fmaf(c, zm_r, ai)));
                rm  = fmaf(-c, br, fmaf( s, zk_r, fmaf(-s, zm_r, ar)));
                im_ = fmaf(-s, br, fmaf(-c, zk_r, fmaf(c, zm_r, -ai)));
            } else if (v == 2) {
                // Separate (s*zm_r - s*zk_r) vs (c*br):
                rk  = fmaf(c, zi[m], fmaf(c, zi[k], fmaf(-s, zk_r, fmaf(s, zm_r, ar))));
                ik  = fmaf(-s, zi[m], fmaf(-s, zi[k], fmaf(-c, zk_r, fmaf(c, zm_r, ai))));
                rm  = fmaf(-c, zi[m], fmaf(-c, zi[k], fmaf( s, zk_r, fmaf(-s, zm_r, ar))));
                im_ = fmaf(-s, zi[m], fmaf(-s, zi[k], fmaf(-c, zk_r, fmaf(c, zm_r, -ai))));
            } else if (v == 3) {
                // ar + s*zm_r - s*zk_r + c*zi[k] + c*zi[m], but zi[k] BEFORE zi[m] and c before s!
                rk  = fmaf(-s, zk_r, fmaf(s, zm_r, fmaf(c, zm_i, fmaf(c, zk_i, ar))));
                ik  = fmaf(-c, zk_r, fmaf(c, zm_r, fmaf(-s, zm_i, fmaf(-s, zk_i, ai))));
                rm  = fmaf( s, zk_r, fmaf(-s, zm_r, fmaf(-c, zm_i, fmaf(-c, zk_i, ar))));
                im_ = fmaf(-c, zk_r, fmaf(c, zm_r, fmaf(-s, zm_i, fmaf(-s, zk_i, -ai))));
            } else if (v == 4) {
                // Separate pair sums:
                // rk = (zr[k] + zr[m]) + s*zm_r - s*zk_r + c*br  -> wait: what if ai + c*zm_r - c*zk_r - s*br with c*zm_r FIRST?
                // Wait: for in_r[0]=0.3, in_i[0]=0: ai=0, br=0!
                //   In v=0: fmaf(-c, 0.3, fmaf(c, 0.3, 0)) -> = fmaf(-c, 0.3, c*0.3)!
                // What about: ik = fmaf(-s, br, ai) + fmaf(-c, zk_r, c*zm_r)  (NOT fused with ai!)
                float tr = fmaf(-s, zk_r, fmaf(s, zm_r, ar));
                float ti = fmaf(-c, zk_r, c * zm_r);
                rk  = fmaf(c, br, tr);
                ik  = fmaf(-s, br, ai + ti);
                rm  = fmaf(-c, br, fmaf(s, zk_r, fmaf(-s, zm_r, ar)));
                im_ = fmaf(-s, br, ti - ai);
            } else if (v == 5) {
                // What if we start from zr[k], then +zm_r, then +s*zm_r, then -s*zk_r? Same as ar!
                // What if we do:
                //   t1 = fmaf(s, zm_r, ar); t1 = fmaf(c, zm_i, t1); t1 = fmaf(-s, zk_r, t1); t1 = fmaf(c, zk_i, t1);
                rk  = fmaf(c, zk_i, fmaf(-s, zk_r, fmaf(c, zm_i, fmaf(s, zm_r, ar))));
                ik  = fmaf(-s, zk_i, fmaf(-c, zk_r, fmaf(-s, zm_i, fmaf(c, zm_r, ai))));
                rm  = fmaf(-c, zk_i, fmaf( s, zk_r, fmaf(-c, zm_i, fmaf(-s, zm_r, ar))));
                im_ = fmaf(-s, zk_i, fmaf(-c, zk_r, fmaf(-s, zm_i, fmaf(c, zm_r, -ai))));
            } else if (v == 6) {
                // Reverse k/m order: zm first then zk, but with cosf/sinf twiddles!
                float cf = cosf((float)k * (float)(2.0*M_PI/N)), sf = sinf((float)k * (float)(2.0*M_PI/N));
                rk  = fmaf(-sf, zk_r, fmaf(sf, zm_r, fmaf(cf, br, ar)));
                ik  = fmaf(-cf, zk_r, fmaf(cf, zm_r, fmaf(-sf, br, ai)));
                rm  = fmaf( sf, zk_r, fmaf(-sf, zm_r, fmaf(-cf, br, ar)));
                im_ = fmaf(-cf, zk_r, fmaf(cf, zm_r, fmaf(-sf, br, -ai)));
            } else {
                // v == 7: Compute X[k] = (zr[k] + zm_r) + (c*br + s*zm_r - s*zk_r) with c*(zi[k]+zi[m]) FIRST!
                // Wait: test ALL orders of (ar, c*br, s*zm_r, -s*zk_r) where s*zm_r is before -s*zk_r:
                //   ar_s = fmaf(s, zm_r, ar); ar_s = fmaf(-s, zk_r, ar_s); rk = ar_s + c*br;
                float tr_k = fmaf(-s, zk_r, fmaf(s, zm_r, ar));
                float ti_k = fmaf(-c, zk_r, fmaf(c, zm_r, ai));
                rk  = fmaf(c, br, tr_k);
                ik  = fmaf(-s, br, ti_k);
                float tr_m = fmaf(s, zk_r, fmaf(-s, zm_r, ar));
                float ti_m = fmaf(-c, zk_r, fmaf(c, zm_r, -ai));
                rm  = fmaf(-c, br, tr_m);
                im_ = fmaf(-s, br, ti_m);
            }
            if (f2u(rr[k]) != f2u(rk) || f2u(ri[k]) != f2u(ik)) d_k++;
            if (f2u(rr[m]) != f2u(rm) || f2u(ri[m]) != f2u(im_)) d_m++;
        }
        printf("  FULL random V%d: d_k=%3d/%d d_m=%3d/%d\n", v, d_k, q-1, d_m, q-1);
        (void)d_q;
    }

    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(r_inv);
    vDSP_DFT_DestroySetup(c_fwd); vDSP_DFT_DestroySetup(c_inv);
    free(in_r); free(in_i); free(rr); free(ri); free(zr); free(zi);
}

int main(void) {
    test_fused_unpack_64B(640);
    test_fused_unpack_64B(1024);
    return 0;
}
