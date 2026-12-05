#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}
static float u2f(uint32_t u) {
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return (uint32_t)(x >> 16);
}
static float rand_f32(void) {
    // random float in [-10, 10] with diverse mantissas
    uint32_t r = xorshift32();
    int exp = 120 + (int)(r & 15); // 2^-7 .. 2^8
    uint32_t sign = (r >> 31) << 31;
    uint32_t mant = (xorshift32() & 0x7fffff);
    return u2f(sign | ((uint32_t)exp << 23) | mant);
}

static void probe_elem(void) {
    printf("=== PROBE ELEMENTWISE OPS ===\n");
    const size_t MAXN = 2048 + 64;
    float *bufA = aligned_alloc(64, MAXN * sizeof(float));
    float *bufB = aligned_alloc(64, MAXN * sizeof(float));
    float *bufC = aligned_alloc(64, MAXN * sizeof(float));
    float *refC = aligned_alloc(64, MAXN * sizeof(float));

    const size_t lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 63, 64, 512, 1024};
    const size_t n_lens = sizeof(lens) / sizeof(lens[0]);
    const size_t aligns[] = {0, 1, 4, 8, 12}; // in floats -> 0, 4, 16, 32, 48 bytes
    const size_t n_aligns = sizeof(aligns) / sizeof(aligns[0]);
    const vDSP_Stride strides[] = {1, 2};

    for (size_t i = 0; i < MAXN; i++) {
        bufA[i] = rand_f32();
        bufB[i] = rand_f32();
    }
    // Inject special values at low indices
    float specials[] = {
        0.0f, -0.0f, 1.0f, -1.0f,
        u2f(0x00000001), u2f(0x80000001), u2f(0x007fffff), u2f(0x807fffff),
        u2f(0x00800000), u2f(0x7f7fffff), u2f(0xff7fffff),
        INFINITY, -INFINITY, u2f(0x7fc00001), u2f(0xffc00001)
    };
    size_t n_spec = sizeof(specials) / sizeof(specials[0]);

    int diff_vsmul = 0, diff_vadd = 0, diff_vneg = 0, diff_vsadd = 0, diff_vmul = 0;
    int diff_vsdiv_div = 0, diff_vsdiv_rcp = 0;

    float scalars[] = {0.37f, -1.0f / 3.0f, 3.0f, 7.0f, 0.0f, -0.0f, 1.0f, -1.0f, u2f(0x3f000001), u2f(0x00000001)};
    size_t n_sc = sizeof(scalars) / sizeof(scalars[0]);

    for (size_t si = 0; si < 2; si++) {
        vDSP_Stride st = strides[si];
        for (size_t ai = 0; ai < n_aligns; ai++) {
            float *A = bufA + aligns[ai];
            float *B = bufB + aligns[(ai + 1) % n_aligns];
            float *C = bufC + aligns[(ai + 2) % n_aligns];
            for (size_t li = 0; li < n_lens; li++) {
                size_t N = lens[li];
                for (size_t k = 0; k < n_sc; k++) {
                    float s = scalars[k];

                    // vsmul
                    vDSP_vsmul(A, st, &s, C, st, N);
                    for (size_t i = 0; i < N; i++) {
                        float r = A[i * st] * s;
                        if (f2u(C[i * st]) != f2u(r)) {
                            if (diff_vsmul < 5)
                                printf("vsmul diff: N=%zu st=%ld ai=%zu i=%zu A=%08x s=%08x got=%08x ref=%08x\n",
                                       N, (long)st, ai, i, f2u(A[i*st]), f2u(s), f2u(C[i*st]), f2u(r));
                            diff_vsmul++;
                        }
                    }

                    // vsadd
                    vDSP_vsadd(A, st, &s, C, st, N);
                    for (size_t i = 0; i < N; i++) {
                        float r = A[i * st] + s;
                        if (f2u(C[i * st]) != f2u(r)) {
                            if (diff_vsadd < 5)
                                printf("vsadd diff: N=%zu st=%ld ai=%zu i=%zu A=%08x s=%08x got=%08x ref=%08x\n",
                                       N, (long)st, ai, i, f2u(A[i*st]), f2u(s), f2u(C[i*st]), f2u(r));
                            diff_vsadd++;
                        }
                    }

                    // vsdiv (skip 0 for now in main loop, test separately)
                    if (s != 0.0f) {
                        vDSP_vsdiv(A, st, &s, C, st, N);
                        float inv = 1.0f / s;
                        for (size_t i = 0; i < N; i++) {
                            float r_div = A[i * st] / s;
                            float r_rcp = A[i * st] * inv;
                            if (f2u(C[i * st]) != f2u(r_div)) {
                                if (diff_vsdiv_div < 5)
                                    printf("vsdiv(div) diff: N=%zu st=%ld ai=%zu i=%zu A=%08x s=%08x got=%08x div=%08x rcp=%08x\n",
                                           N, (long)st, ai, i, f2u(A[i*st]), f2u(s), f2u(C[i*st]), f2u(r_div), f2u(r_rcp));
                                diff_vsdiv_div++;
                            }
                            if (f2u(C[i * st]) != f2u(r_rcp)) {
                                diff_vsdiv_rcp++;
                            }
                        }
                    }
                }

                // vadd
                vDSP_vadd(A, st, B, st, C, st, N);
                for (size_t i = 0; i < N; i++) {
                    float r = A[i * st] + B[i * st];
                    if (f2u(C[i * st]) != f2u(r)) {
                        if (diff_vadd < 5)
                            printf("vadd diff: N=%zu st=%ld ai=%zu i=%zu got=%08x ref=%08x\n",
                                   N, (long)st, ai, i, f2u(C[i*st]), f2u(r));
                        diff_vadd++;
                    }
                }

                // vmul
                vDSP_vmul(A, st, B, st, C, st, N);
                for (size_t i = 0; i < N; i++) {
                    float r = A[i * st] * B[i * st];
                    if (f2u(C[i * st]) != f2u(r)) {
                        if (diff_vmul < 5)
                            printf("vmul diff: N=%zu st=%ld ai=%zu i=%zu got=%08x ref=%08x\n",
                                   N, (long)st, ai, i, f2u(C[i*st]), f2u(r));
                        diff_vmul++;
                    }
                }

                // vneg
                vDSP_vneg(A, st, C, st, N);
                for (size_t i = 0; i < N; i++) {
                    float r = -A[i * st];
                    if (f2u(C[i * st]) != f2u(r)) {
                        if (diff_vneg < 5)
                            printf("vneg diff: N=%zu st=%ld ai=%zu i=%zu A=%08x got=%08x ref=%08x\n",
                                   N, (long)st, ai, i, f2u(A[i*st]), f2u(C[i*st]), f2u(r));
                        diff_vneg++;
                    }
                }
            }
        }
    }

    printf("Random diffs: vsmul=%d vadd=%d vneg=%d vsadd=%d vmul=%d vsdiv_vs_div=%d vsdiv_vs_rcp=%d\n",
           diff_vsmul, diff_vadd, diff_vneg, diff_vsadd, diff_vmul, diff_vsdiv_div, diff_vsdiv_rcp);

    // Now test special values for all 6 elementwise ops
    printf("Testing specials (N=%zu):\n", n_spec);
    float s_test = 3.0f;
    vDSP_vneg(specials, 1, refC, 1, n_spec);
    for (size_t i = 0; i < n_spec; i++) {
        uint32_t got = f2u(refC[i]);
        uint32_t exp_neg = f2u(-specials[i]);
        uint32_t exp_xor = f2u(specials[i]) ^ 0x80000000u;
        if (got != exp_neg || got != exp_xor) {
            printf("  vneg special[%zu] in=%08x got=%08x -x=%08x xor=%08x\n",
                   i, f2u(specials[i]), got, exp_neg, exp_xor);
        }
    }
    // Also test vneg with N=1..16 on specials
    for (size_t N = 1; N <= n_spec; N++) {
        vDSP_vneg(specials, 1, refC, 1, N);
        for (size_t i = 0; i < N; i++) {
            uint32_t got = f2u(refC[i]);
            uint32_t exp_xor = f2u(specials[i]) ^ 0x80000000u;
            if (got != exp_xor) {
                printf("  vneg N=%zu special[%zu] in=%08x got=%08x xor=%08x\n",
                       N, i, f2u(specials[i]), got, exp_xor);
            }
        }
    }

    // Test vsdiv with various scalars including subnormals, large, 0, -0, 3.0, 0.37
    float div_scalars[] = {3.0f, 7.0f, 0.37f, 1e-38f, 1e38f, u2f(0x00000001), 0.0f, -0.0f, INFINITY, -INFINITY};
    for (size_t k = 0; k < sizeof(div_scalars)/sizeof(div_scalars[0]); k++) {
        float s = div_scalars[k];
        int d_div = 0, d_rcp = 0;
        for (size_t li = 0; li < n_lens; li++) {
            size_t N = lens[li];
            if (N == 0) continue;
            vDSP_vsdiv(bufA, 1, &s, refC, 1, N);
            float inv = 1.0f / s;
            for (size_t i = 0; i < N; i++) {
                uint32_t g = f2u(refC[i]);
                uint32_t rd = f2u(bufA[i] / s);
                uint32_t rr = f2u(bufA[i] * inv);
                if (g != rd) d_div++;
                if (g != rr) d_rcp++;
            }
        }
        printf("  vsdiv s=%g (%08x): diff_div=%d diff_rcp=%d\n", s, f2u(s), d_div, d_rcp);
    }

    // Test vsdiv on specials with s = 3.0f and s = 0.0f
    for (size_t k = 0; k < 2; k++) {
        float s = (k == 0) ? 3.0f : 0.0f;
        vDSP_vsdiv(specials, 1, &s, refC, 1, n_spec);
        for (size_t i = 0; i < n_spec; i++) {
            uint32_t g = f2u(refC[i]);
            uint32_t rd = f2u(specials[i] / s);
            if (g != rd) {
                printf("  vsdiv special s=%g [%zu] in=%08x got=%08x div=%08x\n",
                       s, i, f2u(specials[i]), g, rd);
            }
        }
    }

    free(bufA); free(bufB); free(bufC); free(refC);
}

static void probe_zvmul(void) {
    printf("\n=== PROBE vDSP_zvmul ===\n");
    const size_t MAXN = 2048 + 64;
    float *ar = aligned_alloc(64, MAXN * sizeof(float));
    float *ai = aligned_alloc(64, MAXN * sizeof(float));
    float *br = aligned_alloc(64, MAXN * sizeof(float));
    float *bi = aligned_alloc(64, MAXN * sizeof(float));
    float *cr = aligned_alloc(64, MAXN * sizeof(float));
    float *ci = aligned_alloc(64, MAXN * sizeof(float));

    for (size_t i = 0; i < MAXN; i++) {
        ar[i] = rand_f32(); ai[i] = rand_f32();
        br[i] = rand_f32(); bi[i] = rand_f32();
    }

    // Check sign convention for Conjugate = +1 and -1 at N=4
    DSPSplitComplex A = {ar, ai}, B = {br, bi}, C = {cr, ci};
    for (int conj = -1; conj <= 1; conj += 2) {
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, 4, conj);
        printf("Conjugate=%+d:\n", conj);
        printf("  got: Cr[0]=%.8g Ci[0]=%.8g\n", cr[0], ci[0]);
        printf("  A*B:       %.8g       %.8g\n", ar[0]*br[0]-ai[0]*bi[0], ar[0]*bi[0]+ai[0]*br[0]);
        printf("  conj(A)*B: %.8g       %.8g\n", ar[0]*br[0]+ai[0]*bi[0], ar[0]*bi[0]-ai[0]*br[0]);
        printf("  A*conj(B): %.8g       %.8g\n", ar[0]*br[0]+ai[0]*bi[0], -ar[0]*bi[0]+ai[0]*br[0]);
    }

    // Test exact rounding formulas for Conjugate = +1 and -1 across lengths & alignments & strides
    // Candidates for Conj=+1:
    //   0: non-FMA: (ar*br - ai*bi), (ar*bi + ai*br)
    //   1: FMA1:    fmaf(-ai, bi, ar*br), fmaf(ai, br, ar*bi)
    //   2: FMA2:    fmaf(ar, br, -(ai*bi)), fmaf(ar, bi, ai*br)
    //   3: FMA3:    -fmaf(ai, bi, -(ar*br)), fmaf(ar, bi, ai*br)
    //   4: FMA4:    fmaf(-ai, bi, ar*br), fmaf(ar, bi, ai*br)
    //   5: FMA5:    fmaf(ar, br, -ai*bi), fmaf(ai, br, ar*bi)
    const size_t lens[] = {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 63, 64, 320, 512, 1024};
    const size_t n_lens = sizeof(lens) / sizeof(lens[0]);
    const size_t aligns[] = {0, 1, 4, 8, 12};

    for (int conj = 1; conj >= -1; conj -= 2) {
        int cr_diffs[3] = {0}, ci_diffs[3] = {0};
        // Per-index breakdown by N
        printf("\nConjugate = %+d formula test (stride=1 & 2, all alignments):\n", conj);
        for (vDSP_Stride st = 1; st <= 2; st++) {
            memset(cr_diffs, 0, sizeof(cr_diffs));
            memset(ci_diffs, 0, sizeof(ci_diffs));
            for (size_t ali = 0; ali < 5; ali++) {
                DSPSplitComplex As = {ar + aligns[ali], ai + aligns[(ali+1)%5]};
                DSPSplitComplex Bs = {br + aligns[(ali+2)%5], bi + aligns[(ali+3)%5]};
                DSPSplitComplex Cs = {cr + aligns[(ali+4)%5], ci + aligns[ali]};
                for (size_t li = 0; li < n_lens; li++) {
                    size_t N = lens[li];
                    vDSP_zvmul(&As, st, &Bs, st, &Cs, st, N, conj);
                    for (size_t i = 0; i < N; i++) {
                        float a_r = As.realp[i*st], a_i = As.imagp[i*st];
                        float b_r = Bs.realp[i*st], b_i = Bs.imagp[i*st];
                        float gr = Cs.realp[i*st], gi = Cs.imagp[i*st];
                        float r0, r1, r2, i0, i1, i2;
                        if (conj == 1) {
                            r0 = a_r * b_r - a_i * b_i;
                            r1 = fmaf(-a_i, b_i, a_r * b_r);
                            r2 = fmaf(a_r, b_r, -(a_i * b_i));
                            i0 = a_r * b_i + a_i * b_r;
                            i1 = fmaf(a_i, b_r, a_r * b_i);
                            i2 = fmaf(a_r, b_i, a_i * b_r);
                        } else {
                            // conj(A) * B = (ar*br + ai*bi) + j*(ar*bi - ai*br)
                            r0 = a_r * b_r + a_i * b_i;
                            r1 = fmaf(a_i, b_i, a_r * b_r);
                            r2 = fmaf(a_r, b_r, a_i * b_i);
                            i0 = a_r * b_i - a_i * b_r;
                            i1 = fmaf(-a_i, b_r, a_r * b_i);
                            i2 = fmaf(a_r, b_i, -(a_i * b_r));
                        }
                        if (f2u(gr) != f2u(r0)) cr_diffs[0]++;
                        if (f2u(gr) != f2u(r1)) cr_diffs[1]++;
                        if (f2u(gr) != f2u(r2)) cr_diffs[2]++;
                        if (f2u(gi) != f2u(i0)) ci_diffs[0]++;
                        if (f2u(gi) != f2u(i1)) ci_diffs[1]++;
                        if (f2u(gi) != f2u(i2)) ci_diffs[2]++;
                    }
                }
            }
            printf("  stride=%ld: Cr diffs [nonFMA=%d, fma(ai,..,ar*br)=%d, fma(ar,br,..)=%d]\n",
                   (long)st, cr_diffs[0], cr_diffs[1], cr_diffs[2]);
            printf("  stride=%ld: Ci diffs [nonFMA=%d, fma(ai,..,ar*bi)=%d, fma(ar,bi,..)=%d]\n",
                   (long)st, ci_diffs[0], ci_diffs[1], ci_diffs[2]);
        }
    }

    free(ar); free(ai); free(br); free(bi); free(cr); free(ci);
}

int main(void) {
    probe_elem();
    probe_zvmul();
    return 0;
}
