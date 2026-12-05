#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t fbits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

// Positive-only 3-term tree probe:
// L^2 = 2^40 (L = 2^20), ulp(2^40) = 2^17.
// s^2 = 0.375 * 2^17 = 3 * 2^14 -> s = sqrt(3) * 2^7 (~221.7025f)
// Check: s^2 + s^2 = 0.75 * ulp(2^40) -> L^2 + (s^2 + s^2) = 2^40 + 2^17 (+1 ULP)
//        (L^2 + s^2) + s^2 = 2^40 + 0 (+0 ULP)
// So returns 1 iff (y, z) are summed BEFORE x meets them!
static int probe_tree_yz_before_x(int N, int IA, int x, int y, int z) {
    float L = ldexpf(1.0f, 20);
    float s = 221.7025033688f; // s^2 ~ 49152 = 3 * 2^14
    float *buf = calloc((size_t)(N * abs(IA) + 32), sizeof(float));
    float *base = (IA > 0) ? buf : (buf + N * abs(IA) + 16);
    base[x * IA] = L;
    base[y * IA] = s;
    base[z * IA] = s;
    float out = 0.0f;
    vDSP_svesq(base, IA, &out, (vDSP_Length)N);
    uint32_t b = fbits(out);
    uint32_t bL2 = fbits(L * L);
    free(buf);
    if (b == bL2) return 0;
    if (b == bL2 + 1) return 1;
    printf("UNEXPECTED tree result: 0x%08x vs 0x%08x\n", b, bL2);
    return -1;
}

static int probe_fma_pair(int N, int IA, int i, int j) {
    float y = ldexpf(1.0f, -13);
    float x = 1.0f + ldexpf(1.0f, -12);
    uint32_t ref_fma = fbits(fmaf(x, x, y * y));
    float *buf = calloc((size_t)(N * abs(IA) + 32), sizeof(float));
    float *base = (IA > 0) ? buf : (buf + N * abs(IA) + 16);
    base[i * IA] = y;
    base[j * IA] = x;
    float out = 0.0f;
    vDSP_svesq(base, IA, &out, (vDSP_Length)N);
    free(buf);
    return fbits(out) == ref_fma;
}

static void print_tree4(int N, int IA, int idx[4], const char *label) {
    // For 4 elements a,b,c,d, test all 4 choices of x=L and pairs
    printf("Tree4 %s (N=%d, IA=%d): ", label, N, IA);
    for (int a = 0; a < 4; a++) {
        for (int b = a + 1; b < 4; b++) {
            // Are (a,b) paired against both other elements?
            int c = -1, d = -1;
            for (int k = 0; k < 4; k++) if (k != a && k != b) { if (c < 0) c = k; else d = k; }
            int rc = probe_tree_yz_before_x(N, IA, idx[c], idx[a], idx[b]);
            int rd = probe_tree_yz_before_x(N, IA, idx[d], idx[a], idx[b]);
            if (rc && rd) printf("(%d+%d) ", idx[a], idx[b]);
        }
    }
    printf("\n");
}

int main(void) {
    // 1. Check exact threshold where dual-accum (a,b) kicks in (between 32 and 96)
    printf("=== Dual-accum threshold check (0->16, 0->32, 16->32, 16->48, 0->48) ===\n");
    for (int N = 32; N <= 100; N += 4) {
        int f0_16 = probe_fma_pair(N, 1, 0, 16);
        int f0_32 = (N > 32) ? probe_fma_pair(N, 1, 0, 32) : -1;
        int f16_32 = (N > 32) ? probe_fma_pair(N, 1, 16, 32) : -1;
        int f0_48 = (N > 48) ? probe_fma_pair(N, 1, 0, 48) : -1;
        int f16_48 = (N > 48) ? probe_fma_pair(N, 1, 16, 48) : -1;
        printf("N=%3d: 0->16=%d  0->32=%2d  16->32=%2d  0->48=%2d  16->48=%2d\n",
               N, f0_16, f0_32, f16_32, f0_48, f16_48);
    }
    // Check fine-grained around 60..68 and 92..100
    printf("=== Fine-grained N=60..68 ===\n");
    for (int N = 60; N <= 68; N++) {
        printf("N=%2d: 0->16=%d 0->32=%d 16->32=%d 0->48=%d 16->48=%d\n",
               N, probe_fma_pair(N, 1, 0, 16), probe_fma_pair(N, 1, 0, 32),
               probe_fma_pair(N, 1, 16, 32), probe_fma_pair(N, 1, 0, 48),
               probe_fma_pair(N, 1, 16, 48));
    }

    // 2. Reduction tree for N=4 (indices 0,1,2,3)
    int i4[4] = {0,1,2,3};
    print_tree4(4, 1, i4, "v0[0..3]");
    print_tree4(4, 2, i4, "strided v[0..3]");

    // 3. Reduction tree for N=16 (indices 0,4,8,12)
    int i16[4] = {0,4,8,12};
    print_tree4(16, 1, i16, "N=16 lane0 {0,4,8,12}");

    // 4. Reduction tree for N=32 (indices 0,4,8,12)
    print_tree4(32, 1, i16, "N=32 lane0 {0,4,8,12}");

    // 5. Reduction tree for N=64 (indices 0,4,8,12)
    print_tree4(64, 1, i16, "N=64 lane0 {0,4,8,12}");

    // 6. Check N=3 tree (indices 0,1,2)
    printf("N=3 tree: L@0,s@1,2=%d  L@1,s@0,2=%d  L@2,s@0,1=%d\n",
           probe_tree_yz_before_x(3, 1, 0, 1, 2),
           probe_tree_yz_before_x(3, 1, 1, 0, 2),
           probe_tree_yz_before_x(3, 1, 2, 0, 1));

    // 7. Check N=1..3 for IA=1 and IA=2
    printf("N=2 IA=1 FMA 0->1: %d, IA=2 FMA 0->1: %d\n",
           probe_fma_pair(2, 1, 0, 1), probe_fma_pair(2, 2, 0, 1));
    printf("N=3 IA=1 FMA 0->1:%d 0->2:%d 1->2:%d\n",
           probe_fma_pair(3, 1, 0, 1), probe_fma_pair(3, 1, 0, 2), probe_fma_pair(3, 1, 1, 2));
    printf("N=3 IA=2 FMA 0->1:%d 0->2:%d 1->2:%d\n",
           probe_fma_pair(3, 2, 0, 1), probe_fma_pair(3, 2, 0, 2), probe_fma_pair(3, 2, 1, 2));

    // 8. Check IA=2 for N=32, 64 to see if IA!=1 ever uses >4 lanes
    printf("IA=2 N=32 FMA 0->4:%d 0->8:%d 0->16:%d\n",
           probe_fma_pair(32, 2, 0, 4), probe_fma_pair(32, 2, 0, 8), probe_fma_pair(32, 2, 0, 16));
    printf("IA=2 N=64 FMA 0->4:%d 0->8:%d 0->16:%d\n",
           probe_fma_pair(64, 2, 0, 4), probe_fma_pair(64, 2, 0, 8), probe_fma_pair(64, 2, 0, 16));
    printf("IA=2 N=9: FMA 0->8:%d 1->8:%d 2->8:%d 3->8:%d\n",
           probe_fma_pair(9, 2, 0, 8), probe_fma_pair(9, 2, 1, 8),
           probe_fma_pair(9, 2, 2, 8), probe_fma_pair(9, 2, 3, 8));

    return 0;
}
