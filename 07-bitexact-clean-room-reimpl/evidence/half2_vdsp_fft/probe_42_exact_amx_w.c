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

static void inspect_wc_and_wm(int M, int C) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zop_CreateSetup(NULL, M, vDSP_DFT_FORWARD);
    float *ir = alloc64(M+16), *ii = alloc64(M+16), *or_ = alloc64(M+16), *oi = alloc64(M+16);

    printf("=== M=%d (C=%d) exact WCr/WCi at k2*c multiples of C/4 ===\n", M, C);
    for (int c = 1; c <= 5; c++) {
        memset(ir, 0, M*4); memset(ii, 0, M*4);
        ir[c] = 1.0f;
        vDSP_DFT_Execute(fwd, ir, ii, or_, oi);
        for (int k2 = 0; k2 < C; k2++) {
            int p = (k2 * c) % C;
            if ((p * 4) % C == 0 && p != 0) {
                int q = (p * 4) / C; // 1=pi/2, 2=pi, 3=3pi/2
                printf("  W_%d[%2d][%d] (q=%d, k2*c=%3d): ref=(%08x, %08x) = (%.3e, %.3e)\n",
                       C, k2, c, q, k2*c, f2u(or_[k2*16]), f2u(oi[k2*16]), or_[k2*16], oi[k2*16]);
            }
        }
    }

    printf("=== M=%d exact W_M(k1, c) at k1*c multiples of M/4 ===\n", M);
    for (int c = 1; c < C; c++) {
        memset(ir, 0, M*4); memset(ii, 0, M*4);
        ir[c] = 1.0f;
        vDSP_DFT_Execute(fwd, ir, ii, or_, oi);
        for (int k1 = 1; k1 < 16; k1++) {
            int p = (k1 * c) % M;
            if ((p * 4) % M == 0) {
                int q = (p * 4) / M;
                printf("  W_%d(k1=%2d, c=%2d) (q=%d, k1*c=%3d): ref=(%08x, %08x) = (%.3e, %.3e)\n",
                       M, k1, c, q, k1*c, f2u(or_[k1]), f2u(oi[k1]), or_[k1], oi[k1]);
            }
        }
    }

    vDSP_DFT_DestroySetup(fwd);
    free(ir); free(ii); free(or_); free(oi);
}

int main(void) {
    inspect_wc_and_wm(320, 20);
    inspect_wc_and_wm(512, 32);
    return 0;
}
