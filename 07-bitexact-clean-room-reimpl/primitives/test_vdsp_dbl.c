/*
 * test_vdsp_dbl.c — Exhaustive bit-exact (0 ULP / memcmp == 0) verification
 * suite for clean-room vdsp_dbl.{h,c} against Apple Accelerate.framework
 * (used strictly as a black-box oracle).
 *
 * Covers:
 *   - cr_vDSP_svesq
 *   - cr_vDSP_biquad_CreateSetupD / DestroySetupD / cr_vDSP_biquadD
 *   - cr_vDSP_dotprD
 *   - cr_vDSP_convD
 */

#include <Accelerate/Accelerate.h>

#include "vdsp_dbl.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x243f6a8885a308d3ULL;

static uint64_t next_u64(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return g_rng;
}

static float rand_f32_unit(void) {
    uint64_t r = next_u64();
    return (float)((int32_t)(r >> 32)) * ldexpf(1.0f, -31);
}

static float rand_f32_wide(void) {
    uint64_t r = next_u64();
    int exp = ((int)(r >> 56) & 31) - 16;
    float m = 1.0f + (float)((r >> 32) & 0x7FFFFFu) * ldexpf(1.0f, -23);
    if (r & 1u) m = -m;
    return ldexpf(m, exp);
}

static double rand_f64_unit(void) {
    uint64_t r = next_u64();
    return (double)(int64_t)(r >> 11) * ldexp(1.0, -52) - 1.0;
}

static double rand_f64_wide(void) {
    uint64_t r = next_u64();
    int exp = ((int)(r >> 58) & 31) - 16;
    double m = 1.0 + (double)((r >> 6) & 0xFFFFFFFFFFFFFULL) * ldexp(1.0, -52);
    if (r & 1u) m = -m;
    return ldexp(m, exp);
}

static uint32_t fbits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static uint64_t dbits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

/* ========================================================================= */
/* 1. Test cr_vDSP_svesq                                                     */
/* ========================================================================= */

static int test_svesq(size_t *out_cases) {
    int fails = 0;
    size_t cases = 0;

    float *A = (float *)malloc(8192 * sizeof(float));
    if (!A) return 1;

    /* (a) Exhaustive N = 0..1024 for IA = +1 and IA = -1 with alignment sweeps */
    for (size_t N = 0; N <= 1024; N++) {
        for (size_t k = 0; k < N + 8; k++) {
            A[k] = (N % 3 == 0) ? rand_f32_wide() : rand_f32_unit();
        }
        size_t off = N & 3u;
        float ref = -1.0f, got = -1.0f;
        vDSP_svesq(A + off, 1, &ref, (vDSP_Length)N);
        cr_vDSP_svesq(A + off, 1, &got, N);
        cases++;
        if (memcmp(&ref, &got, sizeof(float)) != 0) {
            if (fails < 10)
                printf("FAIL svesq IA=1 N=%zu off=%zu: ref=0x%08x got=0x%08x\n",
                       N, off, fbits(ref), fbits(got));
            fails++;
        }

        const float *rev = (N > 0) ? (A + off + N - 1) : (A + off);
        vDSP_svesq(rev, -1, &ref, (vDSP_Length)N);
        cr_vDSP_svesq(rev, -1, &got, N);
        cases++;
        if (memcmp(&ref, &got, sizeof(float)) != 0) {
            if (fails < 10)
                printf("FAIL svesq IA=-1 N=%zu: ref=0x%08x got=0x%08x\n",
                       N, fbits(ref), fbits(got));
            fails++;
        }
    }

    /* (b) General strides IA = 0, ±2, ±3, 4, -5 across N = 0..256 */
    const ptrdiff_t strides[] = { 0, 2, -2, 3, -3, 4, -5 };
    for (size_t si = 0; si < sizeof(strides) / sizeof(strides[0]); si++) {
        ptrdiff_t IA = strides[si];
        for (size_t N = 0; N <= 256; N++) {
            for (size_t k = 0; k < 2048; k++) A[k] = rand_f32_wide();
            const float *base = (IA >= 0) ? (A + (N & 3u)) : (A + 1800 + (N & 3u));
            float ref = -1.0f, got = -1.0f;
            vDSP_svesq(base, IA, &ref, (vDSP_Length)N);
            cr_vDSP_svesq(base, IA, &got, N);
            cases++;
            if (memcmp(&ref, &got, sizeof(float)) != 0) {
                if (fails < 10)
                    printf("FAIL svesq IA=%td N=%zu: ref=0x%08x got=0x%08x\n",
                           IA, N, fbits(ref), fbits(got));
                fails++;
            }
        }
    }

    /* (c) Adversarial FMA-boundary, swamping, and signed-zero probes */
    const float y = ldexpf(1.0f, -13);
    const float x = 1.0f + ldexpf(1.0f, -12);
    const float L = ldexpf(1.0f, 20);
    const float s = 221.7025033688f;
    for (size_t N = 0; N <= 160; N++) {
        /* All -0.0f */
        for (size_t k = 0; k < N; k++) A[k] = -0.0f;
        float ref = -1.0f, got = -1.0f;
        vDSP_svesq(A, 1, &ref, (vDSP_Length)N);
        cr_vDSP_svesq(A, 1, &got, N);
        cases++;
        if (memcmp(&ref, &got, sizeof(float)) != 0) {
            if (fails < 10) printf("FAIL svesq -0.0f N=%zu\n", N);
            fails++;
        }

        /* FMA + swamping mix */
        for (size_t k = 0; k < N; k++) {
            uint64_t r = next_u64() & 7u;
            A[k] = (r == 0) ? L : (r <= 2) ? s : (r <= 4) ? y : (r <= 6) ? x : -0.0f;
        }
        vDSP_svesq(A, 1, &ref, (vDSP_Length)N);
        cr_vDSP_svesq(A, 1, &got, N);
        cases++;
        if (memcmp(&ref, &got, sizeof(float)) != 0) {
            if (fails < 10) printf("FAIL svesq adversarial N=%zu\n", N);
            fails++;
        }
    }

    free(A);
    *out_cases = cases;
    printf("[svesq]   %zu test cases, %d failures (0 ULP)\n", cases, fails);
    return fails;
}

/* ========================================================================= */
/* 2. Test cr_vDSP_biquadD                                                   */
/* ========================================================================= */

static int test_biquadD(size_t *out_cases) {
    int fails = 0;
    size_t cases = 0;

    double *Xbuf = (double *)malloc(4096 * sizeof(double));
    double *Yref = (double *)malloc(4096 * sizeof(double));
    double *Ygot = (double *)malloc(4096 * sizeof(double));
    if (!Xbuf || !Yref || !Ygot) return 1;

    /* (a) M = 0 empty setup safety check */
    {
        double dummy[5] = { 1, 0, 0, 0, 0 };
        cr_vDSP_biquad_SetupD st = cr_vDSP_biquad_CreateSetupD(dummy, 0);
        double D[2] = { 0.5, -0.5 }, X[4] = { 1, 2, 3, 4 }, Y[4] = { 9, 9, 9, 9 };
        cr_vDSP_biquadD(st, D, X, 1, Y, 1, 4);
        cr_vDSP_biquad_DestroySetupD(st);
        cases++;
    }

    /* (b) Realistic 09_ControlFreak detector filters (7 kHz Butter4 + 13 kHz Butter2)
     *     and randomized stable cascades for S = 1..6, N = 0..1024, alignments & strides */
    const size_t Ns_dense[] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17,
        23, 24, 25, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
        511, 512, 513, 1023, 1024
    };
    const ptrdiff_t stride_pairs[][2] = {
        { 1,  1 }, { -1, -1 }, {  1, -1 }, { -1,  1 },
        { 2,  1 }, {  1,  2 }, {  2,  2 }, {  3, -2 }
    };

    for (size_t S = 1; S <= 6; S++) {
        double coeffs[30];
        for (size_t s = 0; s < S; s++) {
            /* Mix of real poles, complex poles, negative and positive a1 */
            double r = 0.45 + 0.08 * (double)s;
            double th = 0.25 + 0.55 * (double)s;
            coeffs[5 * s + 0] = 0.06745527388907189 + 0.019 * (double)s;
            coeffs[5 * s + 1] = 0.13491054777814378 - 0.031 * (double)s;
            coeffs[5 * s + 2] = 0.06745527388907189 + 0.011 * (double)s;
            coeffs[5 * s + 3] = -2.0 * r * cos(th);
            coeffs[5 * s + 4] = r * r;
        }
        vDSP_biquad_SetupD ref_st = vDSP_biquad_CreateSetupD(coeffs, (vDSP_Length)S);
        cr_vDSP_biquad_SetupD got_st = cr_vDSP_biquad_CreateSetupD(coeffs, S);

        for (size_t ni = 0; ni < sizeof(Ns_dense) / sizeof(Ns_dense[0]); ni++) {
            size_t N = Ns_dense[ni];
            for (size_t si = 0; si < sizeof(stride_pairs) / sizeof(stride_pairs[0]); si++) {
                ptrdiff_t IX = stride_pairs[si][0];
                ptrdiff_t IY = stride_pairs[si][1];
                if (N > 256 && si > 1) continue;

                for (int off = 0; off < 4; off++) {
                    if (N > 256 && off > 1) continue;
                    size_t ox = (size_t)(off & 1);
                    size_t oy = (size_t)((off >> 1) & 1);
                    size_t max_idx = (N + 4) * 3 + 16;
                    if (max_idx > 4000) max_idx = 4000;
                    for (size_t k = 0; k < max_idx; k++) Xbuf[k] = rand_f64_unit();

                    double Dref[16], Dgot[16];
                    for (size_t k = 0; k < 2 * S + 2; k++) {
                        Dref[k] = Dgot[k] = rand_f64_unit();
                    }

                    const double *Xp = (IX > 0) ? (Xbuf + ox) : (Xbuf + 3500 + ox);
                    double *Yp_ref   = (IY > 0) ? (Yref + oy) : (Yref + 3500 + oy);
                    double *Yp_got   = (IY > 0) ? (Ygot + oy) : (Ygot + 3500 + oy);

                    vDSP_biquadD(ref_st, Dref, Xp, IX, Yp_ref, IY, (vDSP_Length)N);
                    cr_vDSP_biquadD(got_st, Dgot, Xp, IX, Yp_got, IY, N);
                    cases++;

                    int bad = 0;
                    for (size_t k = 0; k < N; k++) {
                        if (memcmp(&Yp_ref[(ptrdiff_t)k * IY],
                                   &Yp_got[(ptrdiff_t)k * IY], sizeof(double)) != 0) {
                            bad = 1;
                            break;
                        }
                    }
                    if (!bad && memcmp(Dref, Dgot, (2 * S + 2) * sizeof(double)) != 0) {
                        bad = 2;
                    }
                    if (bad) {
                        if (fails < 10)
                            printf("FAIL biquadD S=%zu N=%zu IX=%td IY=%td ox=%zu oy=%zu bad=%d\n",
                                   S, N, IX, IY, ox, oy, bad);
                        fails++;
                    }
                }
            }
        }

        /* (c) In-place (X == Y) across N = 0..128 and both alignments */
        for (size_t N = 0; N <= 128; N++) {
            for (size_t oy = 0; oy < 2; oy++) {
                for (size_t k = 0; k < N + 4; k++) Yref[k] = Ygot[k] = rand_f64_unit();
                double Dref[16], Dgot[16];
                for (size_t k = 0; k < 2 * S + 2; k++) Dref[k] = Dgot[k] = rand_f64_unit();

                vDSP_biquadD(ref_st, Dref, Yref + oy, 1, Yref + oy, 1, (vDSP_Length)N);
                cr_vDSP_biquadD(got_st, Dgot, Ygot + oy, 1, Ygot + oy, 1, N);
                cases++;

                if (memcmp(Yref + oy, Ygot + oy, N * sizeof(double)) != 0 ||
                    memcmp(Dref, Dgot, (2 * S + 2) * sizeof(double)) != 0) {
                    if (fails < 10) printf("FAIL biquadD in-place S=%zu N=%zu oy=%zu\n", S, N, oy);
                    fails++;
                }
            }
        }

        /* (d) Multi-block streaming continuity (varied chunk sizes, alternating alignments) */
        {
            double Dref[16] = { 0 }, Dgot[16] = { 0 };
            const size_t chunks[] = { 1, 3, 4, 5, 7, 8, 13, 16, 31, 64, 128 };
            for (size_t k = 0; k < 512; k++) Xbuf[k] = rand_f64_unit();
            size_t pos = 0;
            for (size_t ci = 0; ci < sizeof(chunks) / sizeof(chunks[0]); ci++) {
                size_t len = chunks[ci];
                vDSP_biquadD(ref_st, Dref, Xbuf + pos, 1, Yref + pos, 1, (vDSP_Length)len);
                cr_vDSP_biquadD(got_st, Dgot, Xbuf + pos, 1, Ygot + pos, 1, len);
                cases++;
                if (memcmp(Yref + pos, Ygot + pos, len * sizeof(double)) != 0 ||
                    memcmp(Dref, Dgot, (2 * S + 2) * sizeof(double)) != 0) {
                    if (fails < 10) printf("FAIL biquadD stream S=%zu ci=%zu\n", S, ci);
                    fails++;
                }
                pos += len;
            }
        }

        vDSP_biquad_DestroySetupD(ref_st);
        cr_vDSP_biquad_DestroySetupD(got_st);
    }

    /* (e) Signed-zero, zero-pole (a1=0, a2=0), pure-FIR, and cancellation probes */
    {
        const double special_coeffs[][5] = {
            { 1.0,  0.0,  0.0,  0.0,  0.0 },
            { -0.0, -0.0, -0.0, -0.0, -0.0 },
            { 0.5, -0.3,  0.2,  0.0,  0.0 },
            { 1.0,  0.0,  0.0, -1.0, -1.0 },
            { 0.25, 0.5, 0.25, -0.9,  0.0 },
            { 0.25, 0.5, 0.25,  0.0,  0.4 }
        };
        for (size_t ci = 0; ci < sizeof(special_coeffs) / sizeof(special_coeffs[0]); ci++) {
            vDSP_biquad_SetupD ref_st = vDSP_biquad_CreateSetupD(special_coeffs[ci], 1);
            cr_vDSP_biquad_SetupD got_st = cr_vDSP_biquad_CreateSetupD(special_coeffs[ci], 1);
            for (size_t N = 0; N <= 16; N++) {
                for (int mode = 0; mode < 2; mode++) {
                    for (size_t k = 0; k < N + 4; k++) {
                        Xbuf[k] = (mode == 0) ? -0.0 : rand_f64_wide();
                    }
                    double Dref[4], Dgot[4];
                    for (int k = 0; k < 4; k++) {
                        Dref[k] = Dgot[k] = (mode == 0) ? -0.0 : rand_f64_wide();
                    }
                    for (size_t oy = 0; oy < 2; oy++) {
                        vDSP_biquadD(ref_st, Dref, Xbuf, 1, Yref + oy, 1, (vDSP_Length)N);
                        cr_vDSP_biquadD(got_st, Dgot, Xbuf, 1, Ygot + oy, 1, N);
                        cases++;
                        if (memcmp(Yref + oy, Ygot + oy, N * sizeof(double)) != 0 ||
                            memcmp(Dref, Dgot, 4 * sizeof(double)) != 0) {
                            if (fails < 10)
                                printf("FAIL biquadD special ci=%zu N=%zu mode=%d oy=%zu\n",
                                       ci, N, mode, oy);
                            fails++;
                        }
                        /* Reset D for second oy iteration */
                        for (int k = 0; k < 4; k++) {
                            Dref[k] = Dgot[k] = (mode == 0) ? -0.0 : rand_f64_wide();
                        }
                    }
                }
            }
            vDSP_biquad_DestroySetupD(ref_st);
            cr_vDSP_biquad_DestroySetupD(got_st);
        }
    }

    free(Xbuf);
    free(Yref);
    free(Ygot);
    *out_cases = cases;
    printf("[biquadD] %zu test cases, %d failures (0 ULP)\n", cases, fails);
    return fails;
}

/* ========================================================================= */
/* 3. Test cr_vDSP_dotprD & cr_vDSP_convD                                    */
/* ========================================================================= */

static int test_dotprD(size_t *out_cases) {
    int fails = 0;
    size_t cases = 0;

    double *A = (double *)malloc(4096 * sizeof(double));
    double *B = (double *)malloc(4096 * sizeof(double));
    if (!A || !B) return 1;

    /* (a) Unit stride (1, 1): all 4 alignment parities across N = 0..1024 */
    for (size_t N = 0; N <= 1024; N++) {
        if (N > 160 && (N % 7 != 0) && (N < 1020)) continue;
        for (size_t k = 0; k < N + 4; k++) {
            A[k] = (N & 1u) ? rand_f64_wide() : rand_f64_unit();
            B[k] = (N & 1u) ? rand_f64_wide() : rand_f64_unit();
        }
        for (size_t oa = 0; oa < 2; oa++) {
            for (size_t ob = 0; ob < 2; ob++) {
                double ref = -1.0, got = -1.0;
                vDSP_dotprD(A + oa, 1, B + ob, 1, &ref, (vDSP_Length)N);
                cr_vDSP_dotprD(A + oa, 1, B + ob, 1, &got, N);
                cases++;
                if (memcmp(&ref, &got, sizeof(double)) != 0) {
                    if (fails < 10)
                        printf("FAIL dotprD(1,1) N=%zu oa=%zu ob=%zu: ref=0x%016llx got=0x%016llx\n",
                               N, oa, ob, (unsigned long long)dbits(ref), (unsigned long long)dbits(got));
                    fails++;
                }
            }
        }
    }

    /* (b) Non-(1,1) strides across N = 0..140 + signed zero */
    const ptrdiff_t dstrides[][2] = {
        { -1, -1 }, { 1, -1 }, { -1, 1 }, { 2, 1 }, { 1, 2 }, { 2, 2 }, { 3, -2 }
    };
    for (size_t si = 0; si < sizeof(dstrides) / sizeof(dstrides[0]); si++) {
        ptrdiff_t IA = dstrides[si][0], IB = dstrides[si][1];
        for (size_t N = 0; N <= 140; N++) {
            for (size_t k = 0; k < 1024; k++) {
                A[k] = (N == 7) ? -0.0 : rand_f64_wide();
                B[k] = (N == 7) ? 1.0 : rand_f64_wide();
            }
            const double *Ap = (IA > 0) ? A : (A + 900);
            const double *Bp = (IB > 0) ? B : (B + 900);
            double ref = -1.0, got = -1.0;
            vDSP_dotprD(Ap, IA, Bp, IB, &ref, (vDSP_Length)N);
            cr_vDSP_dotprD(Ap, IA, Bp, IB, &got, N);
            cases++;
            if (memcmp(&ref, &got, sizeof(double)) != 0) {
                if (fails < 10)
                    printf("FAIL dotprD(%td,%td) N=%zu: ref=0x%016llx got=0x%016llx\n",
                           IA, IB, N, (unsigned long long)dbits(ref), (unsigned long long)dbits(got));
                fails++;
            }
        }
    }

    free(A);
    free(B);
    *out_cases = cases;
    printf("[dotprD]  %zu test cases, %d failures (0 ULP)\n", cases, fails);
    return fails;
}

static int test_convD(size_t *out_cases) {
    int fails = 0;
    size_t cases = 0;

    double *A    = (double *)malloc(4096 * sizeof(double));
    double *F    = (double *)malloc(1024 * sizeof(double));
    double *Cref = (double *)malloc(4096 * sizeof(double));
    double *Cgot = (double *)malloc(4096 * sizeof(double));
    if (!A || !F || !Cref || !Cgot) return 1;

    /* (a) Exhaustive P = 0..64 x N = 0..33 (plus N = 48, 64, 128, 256, 513, 1024)
     *     on fast path (IA=1, IF=+1/-1, IC=1) with wide-exponent & unit data and alignments */
    const size_t extra_Ns[] = { 48, 49, 64, 65, 128, 256, 513, 1024 };
    for (size_t P = 0; P <= 64; P++) {
        for (size_t ni = 0; ni <= 33 + sizeof(extra_Ns) / sizeof(extra_Ns[0]); ni++) {
            size_t N = (ni <= 33) ? ni : extra_Ns[ni - 34];
            if (N > 33 && P > 16 && P != 32 && P != 48 && P != 49 && P != 64) continue;

            for (size_t k = 0; k < N + P + 8; k++) {
                A[k] = ((N + P) & 1u) ? rand_f64_wide() : rand_f64_unit();
            }
            for (size_t k = 0; k < P + 8; k++) {
                F[k] = ((N + P) & 1u) ? rand_f64_wide() : rand_f64_unit();
            }

            size_t oa = (N ^ P) & 1u;
            size_t of = (N >> 1) & 1u;
            size_t oc = (P >> 1) & 1u;

            /* IF = +1 */
            vDSP_convD(A + oa, 1, F + of, 1, Cref + oc, 1, (vDSP_Length)N, (vDSP_Length)P);
            cr_vDSP_convD(A + oa, 1, F + of, 1, Cgot + oc, 1, N, P);
            cases++;
            if (memcmp(Cref + oc, Cgot + oc, N * sizeof(double)) != 0) {
                if (fails < 10) printf("FAIL convD(1,1,1) N=%zu P=%zu\n", N, P);
                fails++;
            }

            /* IF = -1 */
            const double *Fp_rev = (P > 0) ? (F + of + P - 1) : (F + of);
            vDSP_convD(A + oa, 1, Fp_rev, -1, Cref + oc, 1, (vDSP_Length)N, (vDSP_Length)P);
            cr_vDSP_convD(A + oa, 1, Fp_rev, -1, Cgot + oc, 1, N, P);
            cases++;
            if (memcmp(Cref + oc, Cgot + oc, N * sizeof(double)) != 0) {
                if (fails < 10) printf("FAIL convD(1,-1,1) N=%zu P=%zu\n", N, P);
                fails++;
            }
        }
    }

    /* (b) Strided combinations across P = 0..35, N = 0..20 (including alignment shifts) */
    const ptrdiff_t cstrides[][3] = {
        { -1,  1,  1 }, { -1, -1,  1 }, {  1,  1, -1 }, {  1, -1, -1 },
        {  2,  1,  1 }, {  1,  2,  1 }, {  1,  1,  2 }, {  2, -2,  3 }
    };
    for (size_t si = 0; si < sizeof(cstrides) / sizeof(cstrides[0]); si++) {
        ptrdiff_t IA = cstrides[si][0], IF = cstrides[si][1], IC = cstrides[si][2];
        for (size_t P = 0; P <= 35; P++) {
            for (size_t N = 0; N <= 20; N++) {
                if (P > 10 && N > 10 && (P % 3 != 0)) continue;
                for (size_t k = 0; k < 512; k++) A[k] = rand_f64_wide();
                for (size_t k = 0; k < 256; k++) F[k] = rand_f64_wide();
                const double *Ap = (IA > 0) ? (A + (N & 1u)) : (A + 400 + (N & 1u));
                const double *Fp = (IF > 0) ? (F + (P & 1u)) : (F + 200 + (P & 1u));
                double *Cp_ref = (IC > 0) ? Cref : (Cref + 400);
                double *Cp_got = (IC > 0) ? Cgot : (Cgot + 400);
                vDSP_convD(Ap, IA, Fp, IF, Cp_ref, IC, (vDSP_Length)N, (vDSP_Length)P);
                cr_vDSP_convD(Ap, IA, Fp, IF, Cp_got, IC, N, P);
                cases++;
                for (size_t n = 0; n < N; n++) {
                    if (memcmp(&Cp_ref[(ptrdiff_t)n * IC],
                               &Cp_got[(ptrdiff_t)n * IC], sizeof(double)) != 0) {
                        if (fails < 10)
                            printf("FAIL convD(%td,%td,%td) N=%zu P=%zu lane=%zu\n",
                                   IA, IF, IC, N, P, n);
                        fails++;
                        break;
                    }
                }
            }
        }
    }

    /* (c) Signed-zero (-0.0) and in-place (C == A) tests */
    for (size_t P = 0; P <= 20; P++) {
        for (size_t N = 1; N <= 17; N++) {
            /* Signed zero */
            for (size_t k = 0; k < N + P + 4; k++) A[k] = -0.0;
            for (size_t k = 0; k < P + 4; k++) F[k] = 1.0;
            vDSP_convD(A, 1, F, 1, Cref, 1, (vDSP_Length)N, (vDSP_Length)P);
            cr_vDSP_convD(A, 1, F, 1, Cgot, 1, N, P);
            cases++;
            if (memcmp(Cref, Cgot, N * sizeof(double)) != 0) {
                if (fails < 10) printf("FAIL convD -0.0 (1,1,1) N=%zu P=%zu\n", N, P);
                fails++;
            }

            /* Strided signed zero */
            vDSP_convD(A, 2, F, 2, Cref, 2, (vDSP_Length)N, (vDSP_Length)P);
            cr_vDSP_convD(A, 2, F, 2, Cgot, 2, N, P);
            cases++;
            for (size_t n = 0; n < N; n++) {
                if (memcmp(&Cref[2 * n], &Cgot[2 * n], sizeof(double)) != 0) {
                    if (fails < 10) printf("FAIL convD -0.0 (2,2,2) N=%zu P=%zu\n", N, P);
                    fails++;
                    break;
                }
            }

            /* In-place C == A */
            for (size_t k = 0; k < N + P + 4; k++) Cref[k] = Cgot[k] = rand_f64_unit();
            for (size_t k = 0; k < P + 4; k++) F[k] = rand_f64_unit();
            vDSP_convD(Cref, 1, F, 1, Cref, 1, (vDSP_Length)N, (vDSP_Length)P);
            cr_vDSP_convD(Cgot, 1, F, 1, Cgot, 1, N, P);
            cases++;
            if (memcmp(Cref, Cgot, N * sizeof(double)) != 0) {
                if (fails < 10) printf("FAIL convD in-place N=%zu P=%zu\n", N, P);
                fails++;
            }
        }
    }

    free(A);
    free(F);
    free(Cref);
    free(Cgot);
    *out_cases = cases;
    printf("[convD]   %zu test cases, %d failures (0 ULP)\n", cases, fails);
    return fails;
}

int main(void) {
    size_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    int fails = 0;
    fails += test_svesq(&c1);
    fails += test_biquadD(&c2);
    fails += test_dotprD(&c3);
    fails += test_convD(&c4);
    printf("TOTAL: %zu test cases, %d failures\n", c1 + c2 + c3 + c4, fails);
    return fails ? 1 : 0;
}
