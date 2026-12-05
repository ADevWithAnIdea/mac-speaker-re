#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Copy of our current cr_vDSP_sve
static void cr_vDSP_sve(const float *A, vDSP_Stride IA, float *C, vDSP_Length N) {
    if (N == 0) { *C = 0.0f; return; }
    if (N == 1) { *C = A[0]; return; }
    if (N == 2) { *C = A[0] + A[IA]; return; }
    if (N == 3) { *C = (A[0] + A[2 * IA]) + A[IA]; return; }

    if (IA != 1) {
        float v[4] = { A[0], A[IA], A[2 * IA], A[3 * IA] };
        vDSP_Length i = 4;
        while (i + 4 <= N) {
            v[0] += A[(vDSP_Stride)(i + 0) * IA];
            v[1] += A[(vDSP_Stride)(i + 1) * IA];
            v[2] += A[(vDSP_Stride)(i + 2) * IA];
            v[3] += A[(vDSP_Stride)(i + 3) * IA];
            i += 4;
        }
        float s = (v[0] + v[1]) + (v[2] + v[3]);
        while (i < N) {
            s += A[(vDSP_Stride)i * IA];
            i++;
        }
        *C = s;
        return;
    }

    float v0[4];
    vDSP_Length i = 0;

    if (N >= 32) {
        float a[16];
        for (int k = 0; k < 16; k++) a[k] = A[k] + A[16 + k];
        i = 32;
        if (N >= 128) {
            float b[16];
            for (int k = 0; k < 16; k++) {
                a[k] += A[i + k];
                b[k] = A[i + 16 + k];
            }
            i += 32;
            while (N - i >= 64) {
                for (int k = 0; k < 16; k++) {
                    a[k] += A[i + k];
                    b[k] += A[i + 16 + k];
                }
                i += 32;
            }
            for (int k = 0; k < 16; k++) a[k] += b[k];
        }
        while (N - i >= 32) {
            for (int k = 0; k < 16; k++) a[k] += A[i + k];
            for (int k = 0; k < 16; k++) a[k] += A[i + 16 + k];
            i += 32;
        }
        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = a[j] + a[8 + j];
            v1[j] = a[4 + j] + a[12 + j];
        }
        for (int j = 0; j < 4; j++) v0[j] += v1[j];
    } else if (N >= 16) {
        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] + A[8 + j];
            v1[j] = A[4 + j] + A[12 + j];
        }
        i = 16;
        if (N - i >= 8) {
            for (int j = 0; j < 4; j++) {
                v0[j] += A[i + j];
                v1[j] += A[i + 4 + j];
            }
            i += 8;
        }
        for (int j = 0; j < 4; j++) v0[j] += v1[j];
    } else if (N >= 8) {
        for (int j = 0; j < 4; j++) v0[j] = A[j] + A[4 + j];
        i = 8;
    } else {
        for (int j = 0; j < 4; j++) v0[j] = A[j];
        i = 4;
    }

    while (N - i >= 4) {
        for (int j = 0; j < 4; j++) v0[j] += A[i + j];
        i += 4;
    }
    if (N - i >= 2) {
        v0[0] += A[i];
        v0[1] += A[i + 1];
        i += 2;
    }
    if (i < N) {
        v0[0] += A[i];
    }
    *C = (v0[0] + v0[1]) + (v0[2] + v0[3]);
}

int main(void) {
    // 1. vDSP_sve: -0.0f test across N = 0..260 (stride=1 and stride=2)
    printf("=== 1. vDSP_sve all -0.0f ===\n");
    float *nz = aligned_alloc(64, 1024 * sizeof(float));
    for (int i = 0; i < 1024; i++) nz[i] = -0.0f;
    int nz_diffs = 0;
    for (int st = 1; st <= 2; st++) {
        for (int N = 0; N <= 260; N++) {
            float oa = 0, oc = 0;
            vDSP_sve(nz, st, &oa, (vDSP_Length)N);
            cr_vDSP_sve(nz, st, &oc, (vDSP_Length)N);
            if (f2u(oa) != f2u(oc)) {
                if (nz_diffs < 15)
                    printf("  -0.0f DIFF st=%d N=%3d: apple=%08x cr=%08x\n", st, N, f2u(oa), f2u(oc));
                nz_diffs++;
            }
        }
    }
    printf("  sve -0.0f diffs: %d\n", nz_diffs);

    // 2. vDSP_sve: large N (4096, 8192, 16384, 65536) and negative stride (-1, -2) and stride=3
    printf("\n=== 2. vDSP_sve large N & strides (-1, -2, 3) ===\n");
    float *big = aligned_alloc(64, 70000 * sizeof(float));
    uint64_t rng = 0x55aa1234deadbeefULL;
    for (int i = 0; i < 70000; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        uint32_t u = (uint32_t)(rng >> 32);
        u = (u & 0x807fffffu) | ((120u + ((u >> 23) & 15u)) << 23);
        big[i] = u2f(u);
    }
    int lns[] = {2048, 4095, 4096, 4097, 8192, 16384, 65536};
    for (int i = 0; i < 7; i++) {
        float oa = 0, oc = 0;
        vDSP_sve(big, 1, &oa, (vDSP_Length)lns[i]);
        cr_vDSP_sve(big, 1, &oc, (vDSP_Length)lns[i]);
        if (f2u(oa) != f2u(oc))
            printf("  LARGE N=%d DIFF: apple=%08x cr=%08x\n", lns[i], f2u(oa), f2u(oc));
    }
    int st_list[] = {-1, -2, 3};
    for (int si = 0; si < 3; si++) {
        vDSP_Stride st = st_list[si];
        int sd = 0;
        for (int N = 0; N <= 200; N++) {
            const float *p = (st < 0) ? (big + 1000) : big;
            float oa = 0, oc = 0;
            vDSP_sve(p, st, &oa, (vDSP_Length)N);
            cr_vDSP_sve(p, st, &oc, (vDSP_Length)N);
            if (f2u(oa) != f2u(oc)) {
                if (sd < 5) printf("  st=%ld N=%d DIFF: apple=%08x cr=%08x\n", (long)st, N, f2u(oa), f2u(oc));
                sd++;
            }
        }
        printf("  sve st=%ld diffs (N=0..200): %d\n", (long)st, sd);
    }

    // 3. Small N=1..12 unaligned threshold test for vgen, vrampmul2, vrampmuladd2 using S=1.0, B=2^-25
    printf("\n=== 3. Small N=1..12 unaligned threshold (S=1.0, B=2^-25) ===\n");
    float *ones = aligned_alloc(64, 128 * sizeof(float));
    float *o0 = aligned_alloc(64, 128 * sizeof(float));
    float *o1 = aligned_alloc(64, 128 * sizeof(float));
    for (int i = 0; i < 128; i++) ones[i] = 1.0f;
    for (int off = 1; off <= 3; off++) {
        printf("  off=%d (pre=%d): ", off, 4 - off);
        for (int N = 4; N <= 10; N++) {
            float S = 1.0f, B = ldexpf(1.0f, -25), s1 = S, s2 = S;
            vDSP_vrampmul2(ones + off, ones + off, 1, &s1, &B, o0 + off, o1 + off, 1, (vDSP_Length)N);
            int u1 = (int)(f2u(o0[off + N - 1]) - 0x3f800000u);
            memset(o0 + off, 0, N * 4); memset(o1 + off, 0, N * 4);
            vDSP_vrampmuladd2(ones + off, ones + off, 1, &s2, &B, o0 + off, o1 + off, 1, (vDSP_Length)N);
            int u2 = (int)(f2u(o0[off + N - 1]) - 0x3f800000u);
            printf("N=%d(m2:%d,ma2:%d) ", N, u1, u2);
        }
        printf("\n");
    }

    // 4. vDSP_zvmul edge cases: -0.0f signs and Conjugate values (-2, -1, 0, 1, 2)
    printf("\n=== 4. vDSP_zvmul -0.0f & Conjugate values ===\n");
    float zvals[] = {0.0f, -0.0f, 1.0f, -1.0f};
    int z_diff_p = 0, z_diff_m = 0;
    float ar[16], ai[16], br[16], bi[16], cr[16], ci[16];
    DSPSplitComplex A = {ar, ai}, B = {br, bi}, C = {cr, ci};
    for (int i0 = 0; i0 < 4; i0++)
    for (int i1 = 0; i1 < 4; i1++)
    for (int i2 = 0; i2 < 4; i2++)
    for (int i3 = 0; i3 < 4; i3++) {
        for (int k = 0; k < 8; k++) {
            ar[k] = zvals[i0]; ai[k] = zvals[i1];
            br[k] = zvals[i2]; bi[k] = zvals[i3];
        }
        // Test N=1 and N=8 (scalar vs vector!)
        int nlist[2] = {1, 8};
        for (int ni = 0; ni < 2; ni++) {
            int N = nlist[ni];
            // Conj = +1
            vDSP_zvmul(&A, 1, &B, 1, &C, 1, (vDSP_Length)N, 1);
            float er = fmaf(-ai[0], bi[0], ar[0] * br[0]);
            float ei = fmaf(ai[0], br[0], ar[0] * bi[0]);
            if (f2u(cr[0]) != f2u(er) || f2u(ci[0]) != f2u(ei)) {
                if (z_diff_p < 10)
                    printf("  zvmul +1 N=%d (%g,%g)*(%g,%g): got=(%08x,%08x) exp=(%08x,%08x)\n",
                           N, ar[0], ai[0], br[0], bi[0], f2u(cr[0]), f2u(ci[0]), f2u(er), f2u(ei));
                z_diff_p++;
            }
            // Conj = -1
            vDSP_zvmul(&A, 1, &B, 1, &C, 1, (vDSP_Length)N, -1);
            float er2 = fmaf(ar[0], br[0], ai[0] * bi[0]);
            float ei2 = fmaf(ar[0], bi[0], -(ai[0] * br[0]));
            float ei2b = fmaf(ar[0], bi[0], (-ai[0]) * br[0]);
            if (f2u(cr[0]) != f2u(er2) || f2u(ci[0]) != f2u(ei2)) {
                if (z_diff_m < 10)
                    printf("  zvmul -1 N=%d (%g,%g)*(%g,%g): got=(%08x,%08x) exp=(%08x,%08x) alt_ei=%08x\n",
                           N, ar[0], ai[0], br[0], bi[0], f2u(cr[0]), f2u(ci[0]), f2u(er2), f2u(ei2), f2u(ei2b));
                z_diff_m++;
            }
        }
    }
    printf("  zvmul -0.0f diffs: conj+1=%d conj-1=%d\n", z_diff_p, z_diff_m);

    // Check Conjugate = 0, 2, -2
    ar[0] = 2.0f; ai[0] = 3.0f; br[0] = 5.0f; bi[0] = 7.0f;
    int cs[] = {-2, -1, 0, 1, 2};
    for (int k = 0; k < 5; k++) {
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, 1, cs[k]);
        printf("  zvmul Conj=%+d: (2+3i)*(5+7i) -> (%g, %g)\n", cs[k], cr[0], ci[0]);
    }

    // 5. Check vrampmul2 / vrampmuladd2 with mixed strides (IS=1, OS=2 and IS=2, OS=1) and negative stride -1
    printf("\n=== 5. vrampmul2 / vrampmuladd2 mixed & negative strides ===\n");
    {
        float S = 1.0f, B = ldexpf(1.0f, -25);
        int combos[][2] = {{1, 2}, {2, 1}, {-1, -1}, {-1, 1}, {1, -1}};
        for (int k = 0; k < 5; k++) {
            vDSP_Stride is = combos[k][0], os = combos[k][1];
            float s1 = S;
            float *pI = (is < 0) ? (ones + 100) : ones;
            float *pO0 = (os < 0) ? (o0 + 100) : o0;
            float *pO1 = (os < 0) ? (o1 + 100) : o1;
            vDSP_vrampmul2(pI, pI, is, &s1, &B, pO0, pO1, os, 64);
            // Check 2^-25 -> 4-wide gives *S=+16, scalar gives *S=0; also check 2^-28 -> 32-wide gives +2
            float s2 = S, B28 = ldexpf(1.0f, -28);
            vDSP_vrampmul2(pI, pI, is, &s2, &B28, pO0, pO1, os, 64);
            printf("  vrampmul2 IS=%+ld OS=%+ld N=64: 2^-25 *S=%+d | 2^-28 *S=%+d\n",
                   (long)is, (long)os, (int)(f2u(s1)-0x3f800000u), (int)(f2u(s2)-0x3f800000u));
        }
    }

    free(nz); free(big); free(ones); free(o0); free(o1);
    return 0;
}
