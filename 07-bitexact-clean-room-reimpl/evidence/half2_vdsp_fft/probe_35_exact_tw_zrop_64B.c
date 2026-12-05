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

static void test_with_exact_twiddles(int N) {
    int half = N / 2, q = N / 4;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_FORWARD);
    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *rr = alloc64(half + 16), *ri = alloc64(half + 16);
    float *zr = alloc64(half + 16), *zi = alloc64(half + 16);

    // Extract exact twiddles from x[1]=1 (in_i[0]=1)
    in_i[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    float *tw_c = calloc(half, sizeof(float));
    float *tw_s = calloc(half, sizeof(float));
    for (int k = 1; k < half; k++) {
        tw_c[k] = rr[k] * 0.5f;
        tw_s[k] = -ri[k] * 0.5f;
    }

    // 1. Check x[0]=1 fingerprint with EXACT tw_s!
    in_i[0] = 0.0f; in_r[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    int d_fp = 0, d_fp2 = 0;
    for (int k = 1; k < q; k++) {
        float s = tw_s[k];
        float pred_k = fmaf(-s, 1.0f, fmaf(s, 1.0f, 2.0f));
        float pred_m = fmaf( s, 1.0f, fmaf(-s, 1.0f, 2.0f));
        if (f2u(rr[k]) != f2u(pred_k)) d_fp++;
        if (f2u(rr[half - k]) != f2u(pred_m)) d_fp++;
        // Also check: (1 + s) + (1 - s) -> wait: fmaf(s, 1, 1) + fmaf(-s, 1, 1)
        float p2k = fmaf(s, 1.0f, 1.0f) + fmaf(-s, 1.0f, 1.0f);
        if (f2u(rr[k]) != f2u(p2k)) d_fp2++;
    }
    printf("=== N=%d (exact twiddles from x[1]=1) ===\n", N);
    printf("  x[0]=1 (2+s)-s diffs: %d/%d (and (1+s)+(1-s) diffs=%d)\n", d_fp, half - 2, d_fp2);

    // 2. Check in_r[0]=0.3f, in_i[0]=0 with EXACT tw_c!
    in_r[0] = 0.3f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    int d_im = 0;
    for (int k = 1; k < q; k++) {
        float c = tw_c[k];
        float p1 = fmaf(-c, 0.3f, c * 0.3f);
        if (f2u(ri[k]) != f2u(p1)) {
            d_im++;
            if (d_im <= 5) printf("    im diff k=%3d: act=%08x pred=%08x c=%08x c_dbl=%08x\n",
                                  k, f2u(ri[k]), f2u(p1), f2u(c), f2u((float)cos(2*M_PI*k/N)));
        }
    }
    printf("  in_r[0]=0.3 fmaf(-c,0.3,c*0.3) diffs: %d/%d\n", d_im, q - 1);

    // Check also k = q+1 .. half-1 (m side!) for in_r[0] = 0.3f!
    int d_im_m = 0;
    for (int k = 1; k < q; k++) {
        int m = half - k;
        float c = tw_c[k];
        float p1 = fmaf(-c, 0.3f, c * 0.3f);
        if (f2u(ri[m]) != f2u(p1)) d_im_m++;
    }
    printf("  in_r[0]=0.3 (m side) fmaf(-c,0.3,c*0.3) diffs: %d/%d\n", d_im_m, q - 1);

    // 3. Test FULL random complex input against ALL FMA orders using exact tw_c, tw_s!
    uint32_t rng = 0x1234ABCDu + N;
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, zr, zi);

    // Exhaustively test ALL reasonable FMA orderings of the 5 terms for Re and Im!
    // Terms for Re[k]: ar (= zk_r + zm_r),  +s*zm_r, -s*zk_r, +c*zk_i, +c*zm_i  (or +c*(zk_i+zm_i))
    // Terms for Im[k]: ai (= zk_i - zm_i),  +c*zm_r, -c*zk_r, -s*zk_i, -s*zm_i  (or -s*(zk_i+zm_i))
    // WAIT: ALSO CHECK: could (zk_r + zm_r) NOT be pre-added, i.e., start with zm_r, then +zk_r? Same!
    // What about:
    //   acc_r = (zk_r + zm_r) + c*zk_i + c*zm_i + s*zm_r - s*zk_r  (all 24 permutations of the 4 FMAs + br grouped!)
    // Let's test 12 specific clean orderings first!
    for (int v = 0; v < 12; v++) {
        int dk_r = 0, dk_i = 0, dm_r = 0, dm_i = 0;
        for (int k = 1; k < q; k++) {
            int m = half - k;
            float c = tw_c[k], s = tw_s[k];
            float kr = zr[k], ki = zi[k], mr = zr[m], mi = zi[m];
            float ar = kr + mr, ai = ki - mi, br = ki + mi;
            float rk = 0, ik = 0, rm = 0, im_ = 0;
            switch (v) {
            case 0: // ar, c*br, s*mr, -s*kr
                rk  = fmaf(-s, kr, fmaf(s, mr, fmaf(c, br, ar)));
                ik  = fmaf(-c, kr, fmaf(c, mr, fmaf(-s, br, ai)));
                rm  = fmaf( s, kr, fmaf(-s, mr, fmaf(-c, br, ar)));
                im_ = fmaf(-c, kr, fmaf(c, mr, fmaf(-s, br, -ai)));
                break;
            case 1: // ar, s*mr, -s*kr, c*br
                rk  = fmaf(c, br, fmaf(-s, kr, fmaf(s, mr, ar)));
                ik  = fmaf(-s, br, fmaf(-c, kr, fmaf(c, mr, ai)));
                rm  = fmaf(-c, br, fmaf( s, kr, fmaf(-s, mr, ar)));
                im_ = fmaf(-s, br, fmaf(-c, kr, fmaf(c, mr, -ai)));
                break;
            case 2: // ar, s*mr, -s*kr, c*ki, c*mi
                rk  = fmaf(c, mi, fmaf(c, ki, fmaf(-s, kr, fmaf(s, mr, ar))));
                ik  = fmaf(-s, mi, fmaf(-s, ki, fmaf(-c, kr, fmaf(c, mr, ai))));
                rm  = fmaf(-c, mi, fmaf(-c, ki, fmaf( s, kr, fmaf(-s, mr, ar))));
                im_ = fmaf(-s, mi, fmaf(-s, ki, fmaf(-c, kr, fmaf(c, mr, -ai))));
                break;
            case 3: // ar, s*mr, -s*kr, c*mi, c*ki
                rk  = fmaf(c, ki, fmaf(c, mi, fmaf(-s, kr, fmaf(s, mr, ar))));
                ik  = fmaf(-s, ki, fmaf(-s, mi, fmaf(-c, kr, fmaf(c, mr, ai))));
                rm  = fmaf(-c, ki, fmaf(-c, mi, fmaf( s, kr, fmaf(-s, mr, ar))));
                im_ = fmaf(-s, ki, fmaf(-s, mi, fmaf(-c, kr, fmaf(c, mr, -ai))));
                break;
            case 4: // ar, c*ki, c*mi, s*mr, -s*kr
                rk  = fmaf(-s, kr, fmaf(s, mr, fmaf(c, mi, fmaf(c, ki, ar))));
                ik  = fmaf(-c, kr, fmaf(c, mr, fmaf(-s, mi, fmaf(-s, ki, ai))));
                rm  = fmaf( s, kr, fmaf(-s, mr, fmaf(-c, mi, fmaf(-c, ki, ar))));
                im_ = fmaf(-c, kr, fmaf(c, mr, fmaf(-s, mi, fmaf(-s, ki, -ai))));
                break;
            case 5: // ar, c*mi, c*ki, s*mr, -s*kr
                rk  = fmaf(-s, kr, fmaf(s, mr, fmaf(c, ki, fmaf(c, mi, ar))));
                ik  = fmaf(-c, kr, fmaf(c, mr, fmaf(-s, ki, fmaf(-s, mi, ai))));
                rm  = fmaf( s, kr, fmaf(-s, mr, fmaf(-c, ki, fmaf(-c, mi, ar))));
                im_ = fmaf(-c, kr, fmaf(c, mr, fmaf(-s, ki, fmaf(-s, mi, -ai))));
                break;
            case 6: // ar, s*mr, c*mi, -s*kr, c*ki  (m first, then k!)
                rk  = fmaf(c, ki, fmaf(-s, kr, fmaf(c, mi, fmaf(s, mr, ar))));
                ik  = fmaf(-s, ki, fmaf(-c, kr, fmaf(-s, mi, fmaf(c, mr, ai))));
                rm  = fmaf(-c, ki, fmaf( s, kr, fmaf(-c, mi, fmaf(-s, mr, ar))));
                im_ = fmaf(-s, ki, fmaf(-c, kr, fmaf(-s, mi, fmaf(c, mr, -ai))));
                break;
            case 7: // ar, c*mi, s*mr, c*ki, -s*kr
                rk  = fmaf(-s, kr, fmaf(c, ki, fmaf(s, mr, fmaf(c, mi, ar))));
                ik  = fmaf(-c, kr, fmaf(-s, ki, fmaf(c, mr, fmaf(-s, mi, ai))));
                rm  = fmaf( s, kr, fmaf(-c, ki, fmaf(-s, mr, fmaf(-c, mi, ar))));
                im_ = fmaf(-c, kr, fmaf(-s, ki, fmaf(c, mr, fmaf(-s, mi, -ai))));
                break;
            case 8: // Separate! tr = fma(-s, kr, fma(s, mr, c*br))? No, try:
                // (ar + s*mr) + (-s*kr + c*br)
                rk  = fmaf(s, mr, ar) + fmaf(-s, kr, c * br);
                ik  = fmaf(c, mr, ai) + fmaf(-c, kr, -(s * br));
                rm  = fmaf(-s, mr, ar) + fmaf(s, kr, -(c * br));
                im_ = fmaf(c, mr, -ai) + fmaf(-c, kr, -(s * br));
                break;
            case 9: // Separate: (ar + c*br) + (s*mr - s*kr)?
                rk  = fmaf(c, br, ar) + fmaf(-s, kr, s * mr);
                ik  = fmaf(-s, br, ai) + fmaf(-c, kr, c * mr);
                rm  = fmaf(-c, br, ar) + fmaf(s, kr, -(s * mr));
                im_ = fmaf(-s, br, -ai) + fmaf(-c, kr, c * mr);
                break;
            case 10: // Wait: what if we start with (kr + mr + s*mr - s*kr) where mr+s*mr is done FIRST?!
                // mr + kr + s*mr - s*kr:
                // Wait: what if (mr + c*ki) etc. -> try:
                //   e_r = kr + mr, o_r = ki + mi
                //   Actually check: fmaf(s, mr, kr) + fmaf(-s, kr, mr)?? NO, for x[0]=1 that gives (1+s)+(1-s)=2!
                // Try: t_r = fmaf(s, mr, ar); rk = fmaf(c, br, fmaf(-s, kr, t_r)); (same as case 1)
                // Try: s*mr + c*mi, THEN + kr, + mr, -s*kr, +c*ki!
                {
                    float a_r = fmaf(c, ki, fmaf(-s, kr, kr));
                    float b_r = fmaf(c, mi, fmaf( s, mr, mr));
                    rk = a_r + b_r;
                    float a_i = fmaf(-s, ki, fmaf(-c, kr, ki));
                    float b_i = fmaf(-s, mi, fmaf( c, mr, -mi));
                    ik = a_i + b_i;
                    rm  = fmaf(-c, ki, fmaf( s, kr, kr)) + fmaf(-c, mi, fmaf(-s, mr, mr));
                    im_ = fmaf(-s, ki, fmaf(-c, kr, -ki)) + fmaf(-s, mi, fmaf( c, mr, mi));
                }
                break;
            case 11: // Start from 0: mr, +kr, +s*mr, -s*kr, +c*ki, +c*mi — wait, check if m uses tw_c[m], tw_s[m]!
                {
                    float cm = tw_c[m], sm = tw_s[m];
                    rk  = fmaf(c, mi, fmaf(c, ki, fmaf(-s, kr, fmaf(s, mr, ar))));
                    ik  = fmaf(-s, mi, fmaf(-s, ki, fmaf(-c, kr, fmaf(c, mr, ai))));
                    // On m side, angle is pi - ang, so cos(m) = -c, sin(m) = +s!
                    rm  = fmaf(cm, ki, fmaf(cm, mi, fmaf(-sm, mr, fmaf(sm, kr, mr + kr))));
                    im_ = fmaf(-sm, ki, fmaf(-sm, mi, fmaf(-cm, mr, fmaf(cm, kr, mi - ki))));
                }
                break;
            }
            if (f2u(rr[k]) != f2u(rk)) dk_r++;
            if (f2u(ri[k]) != f2u(ik)) dk_i++;
            if (f2u(rr[m]) != f2u(rm)) dm_r++;
            if (f2u(ri[m]) != f2u(im_)) dm_i++;
        }
        printf("  V%2d: k=(re:%3d, im:%3d) m=(re:%3d, im:%3d) / %d\n", v, dk_r, dk_i, dm_r, dm_i, q - 1);
    }

    free(tw_c); free(tw_s);
    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(c_fwd);
    free(in_r); free(in_i); free(rr); free(ri); free(zr); free(zi);
}

int main(void) {
    test_with_exact_twiddles(640);
    test_with_exact_twiddles(1024);
    return 0;
}
