/*
 * Bit-exact (0 ULP, memcmp == 0) verification test suite for vdsp_vec.c
 * against native macOS Accelerate.framework as a black-box oracle.
 */

#pragma STDC FP_CONTRACT OFF

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vdsp_vec.h"

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float u2f(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static uint64_t g_rng = 0x243f6a8885a308d3ULL;
static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x;
    return (uint32_t)(x >> 16);
}

static float rng_f32(void) {
    uint32_t r = rng_u32();
    uint32_t sign = (r >> 31) << 31;
    uint32_t exp = 118u + ((r >> 23) & 15u); /* 2^-9 .. 2^6 */
    uint32_t mant = rng_u32() & 0x007fffffu;
    return u2f(sign | (exp << 23) | mant);
}

static int memcmp_f32_strided(const float *a, const float *b,
                              vDSP_Stride stride, vDSP_Length N) {
    if (stride == 1) {
        return memcmp(a, b, N * sizeof(float));
    }
    for (vDSP_Length i = 0; i < N; i++) {
        vDSP_Stride idx = (vDSP_Stride)i * stride;
        if (memcmp(&a[idx], &b[idx], sizeof(float)) != 0) {
            return 1;
        }
    }
    return 0;
}

static uint64_t g_total_cases = 0;
static uint64_t g_total_fails = 0;

static void record_result(const char *name, uint64_t cases, uint64_t fails) {
    g_total_cases += cases;
    g_total_fails += fails;
    printf("  %-20s : %8llu cases, %llu diffs  [%s]\n",
           name, (unsigned long long)cases, (unsigned long long)fails,
           fails == 0 ? "PASS 0 ULP" : "FAIL");
}

/* ========================================================================= */
/* 1. Elementwise ops                                                        */
/* ========================================================================= */
static void test_elementwise(void) {
    const size_t MAXN = 4096;
    float *bufA = aligned_alloc(64, MAXN * sizeof(float));
    float *bufB = aligned_alloc(64, MAXN * sizeof(float));
    float *outA = aligned_alloc(64, MAXN * sizeof(float));
    float *outC = aligned_alloc(64, MAXN * sizeof(float));

    for (size_t i = 0; i < MAXN; i++) {
        bufA[i] = rng_f32();
        bufB[i] = rng_f32();
    }

    const size_t lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 63, 64, 512, 1024};
    const size_t n_lens = sizeof(lens) / sizeof(lens[0]);
    const size_t aligns[] = {0, 1, 4, 8, 12}; /* 0, 4, 16, 32, 48 bytes */
    const size_t n_aligns = sizeof(aligns) / sizeof(aligns[0]);
    const vDSP_Stride strides[] = {1, 2, -1};
    const size_t n_strides = sizeof(strides) / sizeof(strides[0]);

    const float scalars[] = {
        0.37f, -1.0f / 3.0f, 3.0f, 7.0f, 0.0f, -0.0f, 1.0f, -1.0f,
        1e-38f, 1e-40f, 1e38f, u2f(0x7f7fffff), u2f(0x00000001),
        u2f(0x80000001), INFINITY, -INFINITY
    };
    const size_t n_sc = sizeof(scalars) / sizeof(scalars[0]);

    const float specials[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 3.0f, -7.5f,
        u2f(0x00000001), u2f(0x80000001), u2f(0x007fffff), u2f(0x807fffff),
        u2f(0x00800000), u2f(0x7f7fffff), u2f(0xff7fffff),
        INFINITY, -INFINITY, u2f(0x7fc00001), u2f(0xffc00001)
    };
    const size_t n_sp = sizeof(specials) / sizeof(specials[0]);

    uint64_t c_vsmul = 0, f_vsmul = 0;
    uint64_t c_vadd = 0, f_vadd = 0;
    uint64_t c_vneg = 0, f_vneg = 0;
    uint64_t c_vsadd = 0, f_vsadd = 0;
    uint64_t c_vsdiv = 0, f_vsdiv = 0;
    uint64_t c_vmul = 0, f_vmul = 0;

    for (size_t si = 0; si < n_strides; si++) {
        vDSP_Stride st = strides[si];
        for (size_t ai = 0; ai < n_aligns; ai++) {
            size_t base = (st < 0) ? 2048 : 0;
            const float *A = bufA + base + aligns[ai];
            const float *B = bufB + base + aligns[(ai + 1) % n_aligns];
            float *OA = outA + base + aligns[(ai + 2) % n_aligns];
            float *OC = outC + base + aligns[(ai + 2) % n_aligns];

            for (size_t li = 0; li < n_lens; li++) {
                size_t N = lens[li];

                /* vadd */
                vDSP_vadd(A, st, B, st, OA, st, N);
                cr_vDSP_vadd(A, st, B, st, OC, st, N);
                c_vadd++;
                if (memcmp_f32_strided(OA, OC, st, N) != 0) f_vadd++;

                /* vmul */
                vDSP_vmul(A, st, B, st, OA, st, N);
                cr_vDSP_vmul(A, st, B, st, OC, st, N);
                c_vmul++;
                if (memcmp_f32_strided(OA, OC, st, N) != 0) f_vmul++;

                /* vneg */
                vDSP_vneg(A, st, OA, st, N);
                cr_vDSP_vneg(A, st, OC, st, N);
                c_vneg++;
                if (memcmp_f32_strided(OA, OC, st, N) != 0) f_vneg++;

                /* scalar ops */
                for (size_t k = 0; k < n_sc; k++) {
                    float s = scalars[k];

                    vDSP_vsmul(A, st, &s, OA, st, N);
                    cr_vDSP_vsmul(A, st, &s, OC, st, N);
                    c_vsmul++;
                    if (memcmp_f32_strided(OA, OC, st, N) != 0) f_vsmul++;

                    vDSP_vsadd(A, st, &s, OA, st, N);
                    cr_vDSP_vsadd(A, st, &s, OC, st, N);
                    c_vsadd++;
                    if (memcmp_f32_strided(OA, OC, st, N) != 0) f_vsadd++;

                    vDSP_vsdiv(A, st, &s, OA, st, N);
                    cr_vDSP_vsdiv(A, st, &s, OC, st, N);
                    c_vsdiv++;
                    if (memcmp_f32_strided(OA, OC, st, N) != 0) f_vsdiv++;
                }
            }
        }
    }

    /* Special values (subnormals, -0.0, inf, NaN) */
    for (size_t N = 1; N <= n_sp; N++) {
        vDSP_vneg(specials, 1, outA, 1, N);
        cr_vDSP_vneg(specials, 1, outC, 1, N);
        c_vneg++;
        if (memcmp(outA, outC, N * sizeof(float)) != 0) f_vneg++;

        vDSP_vadd(specials, 1, specials, 1, outA, 1, N);
        cr_vDSP_vadd(specials, 1, specials, 1, outC, 1, N);
        c_vadd++;
        if (memcmp(outA, outC, N * sizeof(float)) != 0) f_vadd++;

        vDSP_vmul(specials, 1, specials, 1, outA, 1, N);
        cr_vDSP_vmul(specials, 1, specials, 1, outC, 1, N);
        c_vmul++;
        if (memcmp(outA, outC, N * sizeof(float)) != 0) f_vmul++;

        for (size_t k = 0; k < n_sc; k++) {
            float s = scalars[k];
            vDSP_vsmul(specials, 1, &s, outA, 1, N);
            cr_vDSP_vsmul(specials, 1, &s, outC, 1, N);
            c_vsmul++;
            if (memcmp(outA, outC, N * sizeof(float)) != 0) f_vsmul++;

            vDSP_vsadd(specials, 1, &s, outA, 1, N);
            cr_vDSP_vsadd(specials, 1, &s, outC, 1, N);
            c_vsadd++;
            if (memcmp(outA, outC, N * sizeof(float)) != 0) f_vsadd++;

            vDSP_vsdiv(specials, 1, &s, outA, 1, N);
            cr_vDSP_vsdiv(specials, 1, &s, outC, 1, N);
            c_vsdiv++;
            if (memcmp(outA, outC, N * sizeof(float)) != 0) f_vsdiv++;
        }
    }

    record_result("vDSP_vsmul", c_vsmul, f_vsmul);
    record_result("vDSP_vadd", c_vadd, f_vadd);
    record_result("vDSP_vneg", c_vneg, f_vneg);
    record_result("vDSP_vsadd", c_vsadd, f_vsadd);
    record_result("vDSP_vsdiv", c_vsdiv, f_vsdiv);
    record_result("vDSP_vmul", c_vmul, f_vmul);

    free(bufA);
    free(bufB);
    free(outA);
    free(outC);
}

/* ========================================================================= */
/* 2. Linear ramps & crossfades                                              */
/* ========================================================================= */
static void test_vgen(void) {
    const size_t MAXN = 4096;
    float *outA = aligned_alloc(64, MAXN * sizeof(float));
    float *outC = aligned_alloc(64, MAXN * sizeof(float));

    const float pairs[][2] = {
        {1.0f, 0.501187265f},
        {0.501187265f, 1.0f},
        {0.37f, 0.75f},
        {-1.234567f, 9.876543f},
        {0.0f, 1.0f},
        {1.0f, 1e-7f},
        {-0.0f, -0.0f},
        {u2f(0x00000001), u2f(0x007fffff)}
    };
    const size_t n_pairs = sizeof(pairs) / sizeof(pairs[0]);
    const size_t aligns[] = {0, 1, 2, 3, 4, 8, 12};
    const size_t n_aligns = sizeof(aligns) / sizeof(aligns[0]);

    uint64_t cases = 0, fails = 0;

    /* Exhaustive N = 0..1024 for unit stride across key alignments & pairs */
    for (size_t pi = 0; pi < n_pairs; pi++) {
        float S = pairs[pi][0], E = pairs[pi][1];
        for (size_t ai = 0; ai < n_aligns; ai++) {
            size_t off = aligns[ai];
            for (size_t N = 0; N <= 1024; N++) {
                if (ai >= 4 && N > 128 && N != 256 && N != 512 && N != 1024) continue;
                vDSP_vgen(&S, &E, outA + off, 1, N);
                cr_vDSP_vgen(&S, &E, outC + off, 1, N);
                cases++;
                if (memcmp(outA + off, outC + off, N * sizeof(float)) != 0) {
                    if (fails < 5) {
                        printf("    vgen FAIL pi=%zu off=%zu N=%zu\n", pi, off, N);
                    }
                    fails++;
                }
            }
        }
    }

    /* Stride = 2 and Stride = -1 */
    const vDSP_Stride strides[] = {2, -1};
    for (size_t si = 0; si < 2; si++) {
        vDSP_Stride st = strides[si];
        size_t base = (st < 0) ? 2048 : 0;
        for (size_t pi = 0; pi < 4; pi++) {
            float S = pairs[pi][0], E = pairs[pi][1];
            for (size_t N = 0; N <= 200; N++) {
                vDSP_vgen(&S, &E, outA + base, st, N);
                cr_vDSP_vgen(&S, &E, outC + base, st, N);
                cases++;
                if (memcmp_f32_strided(outA + base, outC + base, st, N) != 0) {
                    fails++;
                }
            }
        }
    }

    record_result("vDSP_vgen", cases, fails);
    free(outA);
    free(outC);
}

static void test_vrampmul2_and_add2(void) {
    const size_t MAXN = 6144;
    float *in0 = aligned_alloc(64, MAXN * sizeof(float));
    float *in1 = aligned_alloc(64, MAXN * sizeof(float));
    float *init0 = aligned_alloc(64, MAXN * sizeof(float));
    float *init1 = aligned_alloc(64, MAXN * sizeof(float));
    float *a0 = aligned_alloc(64, MAXN * sizeof(float));
    float *a1 = aligned_alloc(64, MAXN * sizeof(float));
    float *c0 = aligned_alloc(64, MAXN * sizeof(float));
    float *c1 = aligned_alloc(64, MAXN * sizeof(float));

    for (size_t i = 0; i < MAXN; i++) {
        in0[i] = rng_f32();
        in1[i] = rng_f32();
        init0[i] = rng_f32();
        init1[i] = rng_f32();
    }

    const float rpairs[][2] = {
        {0.0f, u2f(0x395a740d)},
        {1.0f, -u2f(0x395a740d)},
        {0.3712345f, 0.00123456789f},
        {-2.7182818f, 0.031415926f},
        {1.0f, ldexpf(1.0f, -25)},
        {1.0f, ldexpf(1.0f, -27)},
        {1.0f, ldexpf(1.0f, -28)},
        {-0.0f, 0.0f}
    };
    const size_t n_rp = sizeof(rpairs) / sizeof(rpairs[0]);

    uint64_t c_m2 = 0, f_m2 = 0;
    uint64_t c_ma2 = 0, f_ma2 = 0;

    /* 1. All 16 (o0, o1) alignment combinations across N = 0..130, plus 256, 512, 1024 */
    for (size_t o0 = 0; o0 < 4; o0++) {
        for (size_t o1 = 0; o1 < 4; o1++) {
            for (size_t pi = 0; pi < n_rp; pi++) {
                float S = rpairs[pi][0], B = rpairs[pi][1];
                for (size_t N = 0; N <= 1024; N++) {
                    if (N > 130 && N != 256 && N != 512 && N != 1024) continue;
                    if ((o0 != o1) && N > 80 && N != 512) continue;

                    float sa = S, sc = S;
                    vDSP_vrampmul2(in0 + o0, in1 + o1, 1, &sa, &B, a0 + o0, a1 + o1, 1, N);
                    cr_vDSP_vrampmul2(in0 + o0, in1 + o1, 1, &sc, &B, c0 + o0, c1 + o1, 1, N);
                    c_m2++;
                    if (memcmp(&sa, &sc, 4) != 0 ||
                        memcmp(a0 + o0, c0 + o0, N * 4) != 0 ||
                        memcmp(a1 + o1, c1 + o1, N * 4) != 0) {
                        if (f_m2 < 5) printf("    vrampmul2 FAIL o0=%zu o1=%zu pi=%zu N=%zu\n", o0, o1, pi, N);
                        f_m2++;
                    }

                    memcpy(a0 + o0, init0 + o0, N * 4);
                    memcpy(a1 + o1, init1 + o1, N * 4);
                    memcpy(c0 + o0, init0 + o0, N * 4);
                    memcpy(c1 + o1, init1 + o1, N * 4);
                    sa = S; sc = S;
                    vDSP_vrampmuladd2(in0 + o0, in1 + o1, 1, &sa, &B, a0 + o0, a1 + o1, 1, N);
                    cr_vDSP_vrampmuladd2(in0 + o0, in1 + o1, 1, &sc, &B, c0 + o0, c1 + o1, 1, N);
                    c_ma2++;
                    if (memcmp(&sa, &sc, 4) != 0 ||
                        memcmp(a0 + o0, c0 + o0, N * 4) != 0 ||
                        memcmp(a1 + o1, c1 + o1, N * 4) != 0) {
                        if (f_ma2 < 5) printf("    vrampmuladd2 FAIL o0=%zu o1=%zu pi=%zu N=%zu\n", o0, o1, pi, N);
                        f_ma2++;
                    }
                }
            }
        }
    }

    /* 2. Strides: (2,2), (-1,-1), (1,2), (2,1) */
    const vDSP_Stride s_combos[][2] = {{2, 2}, {-1, -1}, {1, 2}, {2, 1}};
    for (size_t ci = 0; ci < 4; ci++) {
        vDSP_Stride is = s_combos[ci][0], os = s_combos[ci][1];
        size_t ibase = (is < 0) ? 2048 : 0;
        size_t obase = (os < 0) ? 2048 : 0;
        for (size_t pi = 0; pi < 4; pi++) {
            float S = rpairs[pi][0], B = rpairs[pi][1];
            for (size_t N = 0; N <= 100; N++) {
                float sa = S, sc = S;
                vDSP_vrampmul2(in0 + ibase, in1 + ibase, is, &sa, &B, a0 + obase, a1 + obase, os, N);
                cr_vDSP_vrampmul2(in0 + ibase, in1 + ibase, is, &sc, &B, c0 + obase, c1 + obase, os, N);
                c_m2++;
                if (memcmp(&sa, &sc, 4) != 0 ||
                    memcmp_f32_strided(a0 + obase, c0 + obase, os, N) != 0 ||
                    memcmp_f32_strided(a1 + obase, c1 + obase, os, N) != 0) {
                    f_m2++;
                }

                for (size_t i = 0; i < N; i++) {
                    vDSP_Stride idx = (vDSP_Stride)i * os;
                    a0[obase + idx] = init0[obase + idx];
                    a1[obase + idx] = init1[obase + idx];
                    c0[obase + idx] = init0[obase + idx];
                    c1[obase + idx] = init1[obase + idx];
                }
                sa = S; sc = S;
                vDSP_vrampmuladd2(in0 + ibase, in1 + ibase, is, &sa, &B, a0 + obase, a1 + obase, os, N);
                cr_vDSP_vrampmuladd2(in0 + ibase, in1 + ibase, is, &sc, &B, c0 + obase, c1 + obase, os, N);
                c_ma2++;
                if (memcmp(&sa, &sc, 4) != 0 ||
                    memcmp_f32_strided(a0 + obase, c0 + obase, os, N) != 0 ||
                    memcmp_f32_strided(a1 + obase, c1 + obase, os, N) != 0) {
                    f_ma2++;
                }
            }
        }
    }

    /* 3. Exact 04_XTC 4801-sample chunked crossfade stress test (bs = 64, 128, 256, 512, aligned & unaligned) */
    const size_t xtc_bs[] = {64, 128, 256, 512};
    const size_t xtc_offs[] = {0, 1, 2, 3, 4, 8, 12};
    const float xtc_step_up = u2f(0x395a740d);
    const float xtc_step_dn = -xtc_step_up;
    for (size_t bi = 0; bi < 4; bi++) {
        size_t bs = xtc_bs[bi];
        for (size_t oi = 0; oi < 7; oi++) {
            size_t off = xtc_offs[oi];
            float sa_dn = 1.0f, sc_dn = 1.0f;
            float sa_up = 0.0f, sc_up = 0.0f;
            size_t pos = 0;
            while (pos < 4801) {
                size_t chunk = (4801 - pos < bs) ? (4801 - pos) : bs;
                vDSP_vrampmul2(in0 + off + pos, in1 + off + pos, 1,
                               &sa_dn, &xtc_step_dn,
                               a0 + off + pos, a1 + off + pos, 1, chunk);
                cr_vDSP_vrampmul2(in0 + off + pos, in1 + off + pos, 1,
                                  &sc_dn, &xtc_step_dn,
                                  c0 + off + pos, c1 + off + pos, 1, chunk);
                c_m2++;
                if (memcmp(&sa_dn, &sc_dn, 4) != 0 ||
                    memcmp(a0 + off + pos, c0 + off + pos, chunk * 4) != 0 ||
                    memcmp(a1 + off + pos, c1 + off + pos, chunk * 4) != 0) {
                    f_m2++;
                }

                vDSP_vrampmuladd2(init0 + off + pos, init1 + off + pos, 1,
                                  &sa_up, &xtc_step_up,
                                  a0 + off + pos, a1 + off + pos, 1, chunk);
                cr_vDSP_vrampmuladd2(init0 + off + pos, init1 + off + pos, 1,
                                     &sc_up, &xtc_step_up,
                                     c0 + off + pos, c1 + off + pos, 1, chunk);
                c_ma2++;
                if (memcmp(&sa_up, &sc_up, 4) != 0 ||
                    memcmp(a0 + off + pos, c0 + off + pos, chunk * 4) != 0 ||
                    memcmp(a1 + off + pos, c1 + off + pos, chunk * 4) != 0) {
                    f_ma2++;
                }
                pos += chunk;
            }
        }
    }

    record_result("vDSP_vrampmul2", c_m2, f_m2);
    record_result("vDSP_vrampmuladd2", c_ma2, f_ma2);

    free(in0); free(in1); free(init0); free(init1);
    free(a0); free(a1); free(c0); free(c1);
}

/* ========================================================================= */
/* 3. Reduction op: vDSP_sve                                                 */
/* ========================================================================= */
static void test_sve(void) {
    const size_t MAXN = 16384 + 64;
    float *buf = aligned_alloc(64, MAXN * sizeof(float));
    float *nz = aligned_alloc(64, 2048 * sizeof(float));

    for (size_t i = 0; i < MAXN; i++) buf[i] = rng_f32();
    for (size_t i = 0; i < 2048; i++) nz[i] = -0.0f;

    uint64_t cases = 0, fails = 0;

    /* 1. Exhaustive N = 0..1024 across alignments 0, 1, 2, 3, 4, 8, 12 */
    const size_t aligns[] = {0, 1, 2, 3, 4, 8, 12};
    for (size_t ai = 0; ai < 7; ai++) {
        size_t off = aligns[ai];
        for (size_t N = 0; N <= 1024; N++) {
            if (ai > 0 && N > 160 && N != 256 && N != 512 && N != 1024) continue;
            float oa = 0, oc = 0;
            vDSP_sve(buf + off, 1, &oa, N);
            cr_vDSP_sve(buf + off, 1, &oc, N);
            cases++;
            if (memcmp(&oa, &oc, 4) != 0) {
                if (fails < 5) printf("    sve FAIL off=%zu N=%zu apple=%08x cr=%08x\n", off, N, f2u(oa), f2u(oc));
                fails++;
            }
        }
    }

    /* 2. Large lengths */
    const size_t big_ns[] = {2047, 2048, 2049, 4096, 8192, 16384};
    for (size_t i = 0; i < 6; i++) {
        float oa = 0, oc = 0;
        vDSP_sve(buf, 1, &oa, big_ns[i]);
        cr_vDSP_sve(buf, 1, &oc, big_ns[i]);
        cases++;
        if (memcmp(&oa, &oc, 4) != 0) fails++;
    }

    /* 3. Strides 1, -1, 2, -2, 3 for random & all -0.0f */
    const vDSP_Stride strides[] = {1, -1, 2, -2, 3};
    for (size_t si = 0; si < 5; si++) {
        vDSP_Stride st = strides[si];
        const float *p = (st < 0) ? (buf + 4096) : buf;
        const float *pnz = (st < 0) ? (nz + 1024) : nz;
        for (size_t N = 0; N <= 300; N++) {
            float oa = 0, oc = 0;
            vDSP_sve(p, st, &oa, N);
            cr_vDSP_sve(p, st, &oc, N);
            cases++;
            if (memcmp(&oa, &oc, 4) != 0) {
                if (fails < 5) printf("    sve rand FAIL st=%ld N=%zu apple=%08x cr=%08x\n", (long)st, N, f2u(oa), f2u(oc));
                fails++;
            }

            vDSP_sve(pnz, st, &oa, N);
            cr_vDSP_sve(pnz, st, &oc, N);
            cases++;
            if (memcmp(&oa, &oc, 4) != 0) {
                if (fails < 5) printf("    sve -0.0 FAIL st=%ld N=%zu apple=%08x cr=%08x\n", (long)st, N, f2u(oa), f2u(oc));
                fails++;
            }
        }
    }

    /* 4. Cancellation stress probes on key sizes (N = 48, 95, 128, 256, 512, 1024) */
    const size_t cancel_ns[] = {7, 15, 24, 32, 48, 64, 95, 96, 127, 128, 129, 256, 512, 1024};
    float *cbuf = aligned_alloc(64, 1024 * sizeof(float));
    const float M = 67108864.0f;
    for (size_t ni = 0; ni < sizeof(cancel_ns)/sizeof(cancel_ns[0]); ni++) {
        size_t N = cancel_ns[ni];
        for (int trial = 0; trial < 200; trial++) {
            memset(cbuf, 0, N * sizeof(float));
            size_t a = rng_u32() % N;
            size_t b = rng_u32() % N;
            size_t c = rng_u32() % N;
            if (a == b || a == c || b == c) continue;
            cbuf[a] = M;
            cbuf[b] = -M;
            cbuf[c] = 1.0f;
            float oa = 0, oc = 0;
            vDSP_sve(cbuf, 1, &oa, N);
            cr_vDSP_sve(cbuf, 1, &oc, N);
            cases++;
            if (memcmp(&oa, &oc, 4) != 0) {
                if (fails < 5) printf("    sve cancel FAIL N=%zu (%zu,%zu,%zu) apple=%08x cr=%08x\n", N, a, b, c, f2u(oa), f2u(oc));
                fails++;
            }
        }
    }

    record_result("vDSP_sve", cases, fails);
    free(buf); free(nz); free(cbuf);
}

/* ========================================================================= */
/* 4. Split-complex multiply: vDSP_zvmul                                     */
/* ========================================================================= */
static void test_zvmul(void) {
    const size_t MAXN = 4096;
    float *ar = aligned_alloc(64, MAXN * sizeof(float));
    float *ai = aligned_alloc(64, MAXN * sizeof(float));
    float *br = aligned_alloc(64, MAXN * sizeof(float));
    float *bi = aligned_alloc(64, MAXN * sizeof(float));
    float *crA = aligned_alloc(64, MAXN * sizeof(float));
    float *ciA = aligned_alloc(64, MAXN * sizeof(float));
    float *crC = aligned_alloc(64, MAXN * sizeof(float));
    float *ciC = aligned_alloc(64, MAXN * sizeof(float));

    for (size_t i = 0; i < MAXN; i++) {
        ar[i] = rng_f32(); ai[i] = rng_f32();
        br[i] = rng_f32(); bi[i] = rng_f32();
    }

    const size_t aligns[] = {0, 1, 4, 8, 12};
    const vDSP_Stride strides[] = {1, 2, -1};
    const int conjs[] = {1, -1, 0, 2, -2};
    uint64_t cases = 0, fails = 0;

    for (size_t ci = 0; ci < 5; ci++) {
        int conj = conjs[ci];
        for (size_t si = 0; si < 3; si++) {
            vDSP_Stride st = strides[si];
            if (ci >= 2 && si > 0) continue;
            size_t base = (st < 0) ? 2048 : 0;
            for (size_t ali = 0; ali < 5; ali++) {
                if (ci >= 2 && ali > 0) continue;
                DSPSplitComplex A = {ar + base + aligns[ali], ai + base + aligns[(ali + 1) % 5]};
                DSPSplitComplex B = {br + base + aligns[(ali + 2) % 5], bi + base + aligns[(ali + 3) % 5]};
                DSPSplitComplex CA = {crA + base + aligns[(ali + 4) % 5], ciA + base + aligns[ali]};
                cr_DSPSplitComplex A2 = {A.realp, A.imagp};
                cr_DSPSplitComplex B2 = {B.realp, B.imagp};
                cr_DSPSplitComplex CC = {crC + base + aligns[(ali + 4) % 5], ciC + base + aligns[ali]};

                for (size_t N = 0; N <= 1024; N++) {
                    if (N > 66 && N != 128 && N != 256 && N != 320 && N != 512 && N != 1024) continue;
                    vDSP_zvmul(&A, st, &B, st, &CA, st, N, conj);
                    cr_vDSP_zvmul(&A2, st, &B2, st, &CC, st, N, conj);
                    cases++;
                    if (memcmp_f32_strided(CA.realp, CC.realp, st, N) != 0 ||
                        memcmp_f32_strided(CA.imagp, CC.imagp, st, N) != 0) {
                        if (fails < 5) printf("    zvmul FAIL conj=%d st=%ld ali=%zu N=%zu\n", conj, (long)st, ali, N);
                        fails++;
                    }
                }
            }
        }
    }

    /* In-place aliasing (C == A) */
    for (int conj = -1; conj <= 1; conj += 2) {
        size_t N = 512;
        memcpy(crA, ar, N * 4); memcpy(ciA, ai, N * 4);
        memcpy(crC, ar, N * 4); memcpy(ciC, ai, N * 4);
        DSPSplitComplex CA = {crA, ciA}, B = {br, bi};
        cr_DSPSplitComplex CC = {crC, ciC}, B2 = {br, bi};
        vDSP_zvmul(&CA, 1, &B, 1, &CA, 1, N, conj);
        cr_vDSP_zvmul(&CC, 1, &B2, 1, &CC, 1, N, conj);
        cases++;
        if (memcmp(crA, crC, N * 4) != 0 || memcmp(ciA, ciC, N * 4) != 0) fails++;
    }

    /* All 256 signed-zero combinations */
    const float zvals[4] = {0.0f, -0.0f, 1.0f, -1.0f};
    for (int conj = -1; conj <= 1; conj += 2) {
        for (int i0 = 0; i0 < 4; i0++)
        for (int i1 = 0; i1 < 4; i1++)
        for (int i2 = 0; i2 < 4; i2++)
        for (int i3 = 0; i3 < 4; i3++) {
            float tar[8], tai[8], tbr[8], tbi[8], tcrA[8], tciA[8], tcrC[8], tciC[8];
            for (int k = 0; k < 8; k++) {
                tar[k] = zvals[i0]; tai[k] = zvals[i1];
                tbr[k] = zvals[i2]; tbi[k] = zvals[i3];
            }
            DSPSplitComplex A = {tar, tai}, B = {tbr, tbi}, CA = {tcrA, tciA};
            cr_DSPSplitComplex A2 = {tar, tai}, B2 = {tbr, tbi}, CC = {tcrC, tciC};
            vDSP_zvmul(&A, 1, &B, 1, &CA, 1, 8, conj);
            cr_vDSP_zvmul(&A2, 1, &B2, 1, &CC, 1, 8, conj);
            cases++;
            if (memcmp(tcrA, tcrC, 32) != 0 || memcmp(tciA, tciC, 32) != 0) fails++;
        }
    }

    record_result("vDSP_zvmul", cases, fails);
    free(ar); free(ai); free(br); free(bi);
    free(crA); free(ciA); free(crC); free(ciC);
}

/* ========================================================================= */
/* 5. Polynomial evaluation: vDSP_vpoly                                      */
/* ========================================================================= */
static void test_vpoly(void) {
    const size_t MAXN = 4096;
    float *coeffs = aligned_alloc(64, 64 * sizeof(float));
    float *x = aligned_alloc(64, MAXN * sizeof(float));
    float *yA = aligned_alloc(64, MAXN * sizeof(float));
    float *yC = aligned_alloc(64, MAXN * sizeof(float));

    for (size_t i = 0; i < 64; i++) coeffs[i] = rng_f32();
    for (size_t i = 0; i < MAXN; i++) x[i] = rng_f32();

    const size_t aligns[] = {0, 1, 4, 8, 12};
    const vDSP_Stride strides[] = {1, 2, -1};
    uint64_t cases = 0, fails = 0;

    for (size_t P = 0; P <= 8; P++) {
        for (size_t si = 0; si < 3; si++) {
            vDSP_Stride st = strides[si];
            size_t base = (st < 0) ? 2048 : 0;
            const float *cp = (st < 0) ? (coeffs + 32) : coeffs;
            for (size_t ai = 0; ai < 5; ai++) {
                if (P != 3 && ai > 0) continue;
                size_t off = aligns[ai];
                for (size_t N = 0; N <= 1024; N++) {
                    if (N > 66 && N != 128 && N != 256 && N != 320 && N != 512 && N != 1024) continue;
                    vDSP_vpoly(cp, st, x + base + off, st, yA + base + off, st, N, P);
                    cr_vDSP_vpoly(cp, st, x + base + off, st, yC + base + off, st, N, P);
                    cases++;
                    if (memcmp_f32_strided(yA + base + off, yC + base + off, st, N) != 0) {
                        if (fails < 5) printf("    vpoly FAIL P=%zu st=%ld off=%zu N=%zu\n", P, (long)st, off, N);
                        fails++;
                    }
                }
            }
        }
    }

    /* In-place C == B */
    memcpy(yA, x, 512 * 4);
    memcpy(yC, x, 512 * 4);
    vDSP_vpoly(coeffs, 1, yA, 1, yA, 1, 512, 3);
    cr_vDSP_vpoly(coeffs, 1, yC, 1, yC, 1, 512, 3);
    cases++;
    if (memcmp(yA, yC, 512 * 4) != 0) fails++;

    /* Special values (-0.0, subnormals, inf, NaN) */
    const float sp[] = {
        0.0f, -0.0f, 1.0f, -1.0f, u2f(0x00000001), u2f(0x80000001),
        u2f(0x007fffff), INFINITY, -INFINITY, u2f(0x7fc00001)
    };
    const float c0[] = {0.0f, -0.0f, 0.0f, -0.0f};
    vDSP_vpoly(c0, 1, sp, 1, yA, 1, 10, 3);
    cr_vDSP_vpoly(c0, 1, sp, 1, yC, 1, 10, 3);
    cases++;
    if (memcmp(yA, yC, 10 * 4) != 0) fails++;

    record_result("vDSP_vpoly", cases, fails);
    free(coeffs); free(x); free(yA); free(yC);
}

int main(void) {
    printf("=== Clean-Room vDSP Vector Primitives Bit-Exact Test Suite ===\n");
    test_elementwise();
    test_vgen();
    test_vrampmul2_and_add2();
    test_sve();
    test_zvmul();
    test_vpoly();
    printf("--------------------------------------------------------------\n");
    printf("TOTAL: %llu test cases, %llu diffs  [%s]\n",
           (unsigned long long)g_total_cases,
           (unsigned long long)g_total_fails,
           g_total_fails == 0 ? "ALL 0 ULP PASS" : "FAILED");
    return g_total_fails == 0 ? 0 : 1;
}
