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

static void probe_64B_dc_tree_zrop(int N) {
    int half = N / 2;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *out_r = alloc64(half + 16), *out_i = alloc64(half + 16);
    float eps = 0x1p-24f;

    printf("=== DC add-tree of vDSP_DFT_zrop(N=%d, 64B aligned) on even inputs in_r[0..%d] ===\n", N, half - 1);
    // Test all b = 1..half-1 against 40 probe c values (not divisible by small factors)
    // First find which b have ALL non-group c surviving!
    int group[64], ng = 0;
    for (int b = 1; b < half; b++) {
        int surv = 0, total = 0;
        for (int c = 1; c < half; c += (half / 32)) {
            if (c == b) continue;
            total++;
            memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
            in_r[0] = 2.0f; in_r[b] = -2.0f; in_r[c] = eps;
            vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
            if (out_r[0] != 0.0f) surv++;
        }
        if (surv == total) {
            if (ng < 64) group[ng++] = b;
        }
    }
    printf("  100%%-surviving b (count=%d):", ng);
    for (int i = 0; i < ng; i++) printf(" %d", group[i]);
    printf("\n");

    // Now test WITHIN the group! Put +2 at 0, -2 at group[i], eps at group[j] (for ALL i, j in group)!
    if (ng > 0 && ng <= 32) {
        printf("  Intra-group cancellation (which c in group survive when cancelling (0, b)):\n");
        for (int i = 0; i < ng; i++) {
            int b = group[i];
            int surv = 0;
            printf("    (0, %3d) surv:", b);
            for (int j = 0; j < ng; j++) {
                int c = group[j];
                if (c == b) continue;
                memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
                in_r[0] = 2.0f; in_r[b] = -2.0f; in_r[c] = eps;
                vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
                if (out_r[0] != 0.0f) { surv++; printf(" %d", c); }
            }
            printf("  [%d/%d]\n", surv, ng - 1);
        }
    }

    // ALSO test which alignment pointer matters: in_r, in_i, out_r, out_i individually!
    uint32_t rng = 0x12340000u + N;
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    float *ref_r = alloc64(half + 16), *ref_i = alloc64(half + 16);
    vDSP_DFT_Execute(r_fwd, in_r, in_i, ref_r, ref_i);
    float *tr = alloc64(half + 16), *ti = alloc64(half + 16);
    float *or_ = alloc64(half + 16), *oi = alloc64(half + 16);
    printf("  Pointer alignment sensitivity (offset +16B on each pointer individually):\n");
    for (int mask = 1; mask < 16; mask++) {
        int o_ir = (mask & 1) ? 4 : 0;
        int o_ii = (mask & 2) ? 4 : 0;
        int o_or = (mask & 4) ? 4 : 0;
        int o_oi = (mask & 8) ? 4 : 0;
        memcpy(tr + o_ir, in_r, half * 4);
        memcpy(ti + o_ii, in_i, half * 4);
        vDSP_DFT_Execute(r_fwd, tr + o_ir, ti + o_ii, or_ + o_or, oi + o_oi);
        int d = 0;
        for (int i = 0; i < half; i++) {
            if (f2u(ref_r[i]) != f2u(or_[o_or + i])) d++;
            if (f2u(ref_i[i]) != f2u(oi[o_oi + i])) d++;
        }
        if (mask == 1 || mask == 2 || mask == 4 || mask == 8 || mask == 15) {
            printf("    mask(ir=%d,ii=%d,or=%d,oi=%d): diffs=%d\n",
                   (mask&1)!=0, (mask&2)!=0, (mask&4)!=0, (mask&8)!=0, d);
        }
    }

    // ALSO check if vDSP_DFT_zrop(N, 64B) == vDSP_DFT_zop(half, 64B) with FUSED unpack, OR check diffs per bin!
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_FORWARD);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, or_, oi);
    // Check DC & Nyquist!
    float dc_from_zop = (or_[0] + oi[0]) * 2.0f;
    float nyq_from_zop = (or_[0] - oi[0]) * 2.0f;
    printf("  DC check:  zrop=(%08x, %08x) vs zop_64B_unpack=(%08x, %08x) diff=(%d,%d)\n",
           f2u(ref_r[0]), f2u(ref_i[0]), f2u(dc_from_zop), f2u(nyq_from_zop),
           (int)f2u(ref_r[0]) - (int)f2u(dc_from_zop), (int)f2u(ref_i[0]) - (int)f2u(nyq_from_zop));
    // Check DC of zop_16B vs zrop_64B!
    memcpy(tr + 4, in_r, half * 4); memcpy(ti + 4, in_i, half * 4);
    vDSP_DFT_Execute(c_fwd, tr + 4, ti + 4, or_ + 4, oi + 4);
    float dc16 = (or_[4] + oi[4]) * 2.0f;
    float nyq16 = (or_[4] - oi[4]) * 2.0f;
    printf("  DC check:  zrop=(%08x, %08x) vs zop_16B_unpack=(%08x, %08x) diff=(%d,%d)\n",
           f2u(ref_r[0]), f2u(ref_i[0]), f2u(dc16), f2u(nyq16),
           (int)f2u(ref_r[0]) - (int)f2u(dc16), (int)f2u(ref_i[0]) - (int)f2u(nyq16));

    // Also check if odd inputs (in_i) ever cancel with even inputs (in_r) BEFORE final DC sum!
    memset(in_r, 0, half * 4); memset(in_i, 0, half * 4);
    in_r[0] = 2.0f; in_i[0] = -2.0f; in_r[1] = eps;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
    printf("  Even-odd cancel test (in_r[0]=2, in_i[0]=-2, in_r[1]=eps): DC=%g (%08x)\n",
           out_r[0], f2u(out_r[0]));

    vDSP_DFT_DestroySetup(c_fwd);
    vDSP_DFT_DestroySetup(r_fwd);
    free(in_r); free(in_i); free(out_r); free(out_i); free(ref_r); free(ref_i); free(tr); free(ti); free(or_); free(oi);
}

int main(void) {
    probe_64B_dc_tree_zrop(640);
    probe_64B_dc_tree_zrop(1024);
    return 0;
}
