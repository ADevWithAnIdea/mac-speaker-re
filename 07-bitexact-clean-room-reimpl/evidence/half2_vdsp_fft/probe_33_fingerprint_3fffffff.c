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

static void check_fingerprint(int N) {
    int half = N / 2;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *rr = alloc64(half + 16), *ri = alloc64(half + 16);
    in_r[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);

    // Print ALL k where rr[k] != 2.0f!
    printf("=== N=%d: k where rr[k] != 2.0f (x[0]=1) ===\n", N);
    int cnt = 0;
    for (int k = 1; k < half; k++) {
        if (f2u(rr[k]) != 0x40000000u) {
            if (cnt < 25) printf("  k=%3d: %08x", k, f2u(rr[k]));
            cnt++;
            if (cnt <= 25 && cnt % 5 == 0) printf("\n");
        }
    }
    printf("\n  total=%d\n", cnt);

    // Test candidate expressions that equal 2.0 mathematically!
    int d_cs_nf = 0, d_cs_fma = 0, d_half_nf = 0, d_half_fma = 0, d_cs2_nf = 0, d_cs2_fma = 0;
    int d_w_nf = 0, d_w_fma = 0;
    for (int k = 1; k < half; k++) {
        double ang = 2.0 * M_PI * k / N;
        float c = (float)cos(ang), s = (float)sin(ang);
        float c2 = (float)cos(ang * 0.5), s2 = (float)sin(ang * 0.5);
        float cm = (float)cos(2.0 * M_PI * (half - k) / N), sm = (float)sin(2.0 * M_PI * (half - k) / N);
        // 1. 2*(c*c + s*s)
        if (f2u(rr[k]) != f2u(2.0f * (c*c + s*s))) d_cs_nf++;
        if (f2u(rr[k]) != f2u(2.0f * fmaf(c, c, s*s))) d_cs_fma++;
        // 2. 2*(c2*c2 + s2*s2)
        if (f2u(rr[k]) != f2u(2.0f * (c2*c2 + s2*s2))) d_half_nf++;
        if (f2u(rr[k]) != f2u(2.0f * fmaf(c2, c2, s2*s2))) d_half_fma++;
        // 3. (1-c) + (1+c) or (1-s2) + (1+s2)
        float one_m_c = (float)(1.0 - cos(ang)), one_p_c = (float)(1.0 + cos(ang));
        if (f2u(rr[k]) != f2u(one_m_c + one_p_c)) d_cs2_nf++;
        // 4. c*(c) + s*(s) with k and half-k: (1 - s) + (1 + sm)?
        float a1 = (1.0f - s) + (1.0f + sm);
        if (f2u(rr[k]) != f2u(a1)) d_cs2_fma++;
        // 5. Look at k=1..15 vs k=16..31! Is rr[k] symmetric around half/2?
        if (f2u(rr[k]) != f2u(rr[half - k])) d_w_nf++;
        // 6. Test in_r[0] = 1.0f -> 0.5*(1-s)*2 + ...? Wait: what about (c+s)^2 + (c-s)^2?!
        if (f2u(rr[k]) != f2u((c+s)*(c+s) + (c-s)*(c-s))) d_w_fma++;
        (void)cm;
    }
    printf("  matches (0=EXACT): 2*(c^2+s^2)nf=%d fma=%d | half_nf=%d fma=%d | 1+-c=%d 1-s+1+sm=%d | sym(k,half-k)=%d | (c+s)^2+(c-s)^2=%d\n",
           d_cs_nf, d_cs_fma, d_half_nf, d_half_fma, d_cs2_nf, d_cs2_fma, d_w_nf, d_w_fma);

    // ALSO test in_r[0] = 0.3f, in_i[0] = 0.0f!! (Wait: we never tested in_r[0]=0.3f ALONE!)
    in_r[0] = 0.3f; in_i[0] = 0.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    int non06 = 0, im_non0 = 0;
    for (int k = 1; k < half; k++) {
        if (f2u(rr[k]) != f2u(0.6f)) non06++;
        if (ri[k] != 0.0f) im_non0++;
    }
    printf("  in_r[0]=0.3f, in_i[0]=0: re!=0.6: %d/%d, im!=0: %d/%d\n", non06, half-1, im_non0, half-1);
    for (int k = 1; k <= 8; k++) {
        printf("    k=%2d: (%08x, %08x) = (%.9g, %.9g)\n", k, f2u(rr[k]), f2u(ri[k]), rr[k], ri[k]);
    }

    // ALSO test in_r[0] = 0.0f, in_i[0] = 0.7f ALONE!!
    in_r[0] = 0.0f; in_i[0] = 0.7f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    printf("  in_r[0]=0, in_i[0]=0.7f:\n");
    for (int k = 1; k <= 4; k++) {
        float c = (float)cos(2*M_PI*k/N), s = (float)sin(2*M_PI*k/N);
        printf("    k=%2d: act=(%08x, %08x) vs (1.4*c=%08x, -1.4*s=%08x)\n",
               k, f2u(rr[k]), f2u(ri[k]), f2u(1.4f*c), f2u(-1.4f*s));
    }

    vDSP_DFT_DestroySetup(r_fwd);
    free(in_r); free(in_i); free(rr); free(ri);
}

int main(void) {
    check_fingerprint(640);
    check_fingerprint(1024);
    return 0;
}
