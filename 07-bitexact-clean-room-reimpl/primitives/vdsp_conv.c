/*
 * vdsp_conv.c — Clean-room bit-exact portable C reimplementation of
 * Apple Accelerate's vDSP_dotpr and vDSP_conv (arm64 / macOS).
 *
 * All algorithmic structure (accumulator lane counts, FMA ordering,
 * reduction trees, block sizes, and stride dispatch) was determined
 * strictly via black-box mathematical probing (FMA-rounding adjacency
 * DAGs and 3-term cancellation trees) against the public Accelerate API.
 *
 * ZERO Accelerate.framework includes; portable ISO C99 + explicit fmaf().
 */

#pragma STDC FP_CONTRACT OFF

#include "vdsp_conv.h"
#include <math.h>

/* -------------------------------------------------------------------------
 * cr_vDSP_dotpr
 *
 * Discovered black-box structure (all accumulators zero-initialized with
 * +0.0f and updated via FMA):
 *
 * 1) Unit positive strides (IA == 1 && IB == 1):
 *    - N == 0: returns +0.0f.
 *    - N < 4:  scalar sequential FMA (0 -> 1 -> ... -> N-1).
 *    - 4 <= N < 8:
 *        4-lane vector v[0..3] via FMA, pairwise reduce to 2 lanes
 *        d = [v0+v1, v2+v3], optional 2-lane FMA tail, scalar s = d0+d1,
 *        optional 1-element FMA tail.
 *    - 8 <= N < 32:
 *        Two 4-lane vectors (acc0, acc1) = 8 lanes, looping by 8,
 *        then v = acc0 + acc1, cascading 4 -> 2 -> 1 FMA tails.
 *    - N >= 32:
 *        Eight 4-lane vectors (v0..v7) = 32 lanes, looping by 32.
 *        Reduction 32 -> 8:
 *          t01 = v0 + v1, t23 = v2 + v3, t45 = v4 + v5, t67 = v6 + v7
 *          acc0 = t23 + t45
 *          acc1 = t01 + t67
 *        Then enters the same 8-wide loop -> 4 -> 2 -> 1 FMA tail cascade.
 *
 * 2) Unit negative strides (IA == -1 && IB == -1):
 *    - N < 4:  scalar sequential FMA in logical order.
 *    - N >= 4: delegates to unit positive strides over reversed arrays
 *              (A - (N - 1), +1, B - (N - 1), +1, N).
 *
 * 3) Opposite unit strides ((IA == -1 && IB == 1) || (IA == 1 && IB == -1)):
 *    - N < 4:  scalar sequential FMA.
 *    - N >= 4:
 *        If N >= 32: 8x4 = 32 lanes looping by 32, balanced reduction
 *        v = ((v0+v1)+(v2+v3)) + ((v4+v5)+(v6+v7)); else v = {0}.
 *        Then 4-lane loop (no 8-lane loop) -> 2-lane FMA tail -> 1-elem tail.
 *
 * 4) All other strides (|IA| != 1 || |IB| != 1):
 *    - Pure scalar sequential FMA.
 * ------------------------------------------------------------------------- */

static float dotpr_unit_pos(const float *A, const float *B, size_t N) {
    if (N == 0) {
        return 0.0f;
    }
    if (N < 4) {
        float s = 0.0f;
        for (size_t i = 0; i < N; i++) {
            s = fmaf(A[i], B[i], s);
        }
        return s;
    }

    size_t i = 0;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (N >= 8) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (N >= 32) {
            float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v5[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v6[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float v7[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (; i + 32 <= N; i += 32) {
                for (int k = 0; k < 4; k++) {
                    v0[k] = fmaf(A[i +  0 + k], B[i +  0 + k], v0[k]);
                    v1[k] = fmaf(A[i +  4 + k], B[i +  4 + k], v1[k]);
                    v2[k] = fmaf(A[i +  8 + k], B[i +  8 + k], v2[k]);
                    v3[k] = fmaf(A[i + 12 + k], B[i + 12 + k], v3[k]);
                    v4[k] = fmaf(A[i + 16 + k], B[i + 16 + k], v4[k]);
                    v5[k] = fmaf(A[i + 20 + k], B[i + 20 + k], v5[k]);
                    v6[k] = fmaf(A[i + 24 + k], B[i + 24 + k], v6[k]);
                    v7[k] = fmaf(A[i + 28 + k], B[i + 28 + k], v7[k]);
                }
            }
            for (int k = 0; k < 4; k++) {
                float t01 = v0[k] + v1[k];
                float t23 = v2[k] + v3[k];
                float t45 = v4[k] + v5[k];
                float t67 = v6[k] + v7[k];
                acc0[k] = t23 + t45;
                acc1[k] = t01 + t67;
            }
        }

        for (; i + 8 <= N; i += 8) {
            for (int k = 0; k < 4; k++) {
                acc0[k] = fmaf(A[i +     k], B[i +     k], acc0[k]);
                acc1[k] = fmaf(A[i + 4 + k], B[i + 4 + k], acc1[k]);
            }
        }
        for (int k = 0; k < 4; k++) {
            v[k] = acc0[k] + acc1[k];
        }
        if (i + 4 <= N) {
            for (int k = 0; k < 4; k++) {
                v[k] = fmaf(A[i + k], B[i + k], v[k]);
            }
            i += 4;
        }
    } else {
        for (int k = 0; k < 4; k++) {
            v[k] = fmaf(A[k], B[k], v[k]);
        }
        i = 4;
    }

    float d0 = v[0] + v[1];
    float d1 = v[2] + v[3];
    if (i + 2 <= N) {
        d0 = fmaf(A[i],     B[i],     d0);
        d1 = fmaf(A[i + 1], B[i + 1], d1);
        i += 2;
    }
    float s = d0 + d1;
    if (i < N) {
        s = fmaf(A[i], B[i], s);
    }
    return s;
}

static float dotpr_unit_opp(const float *A, ptrdiff_t IA,
                            const float *B, ptrdiff_t IB,
                            size_t N) {
    if (N == 0) {
        return 0.0f;
    }
    if (N < 4) {
        float s = 0.0f;
        for (size_t i = 0; i < N; i++) {
            s = fmaf(A[(ptrdiff_t)i * IA], B[(ptrdiff_t)i * IB], s);
        }
        return s;
    }

    size_t i = 0;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (N >= 32) {
        float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v5[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v6[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v7[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (; i + 32 <= N; i += 32) {
            for (int k = 0; k < 4; k++) {
                v0[k] = fmaf(A[(ptrdiff_t)(i +  0 + k) * IA], B[(ptrdiff_t)(i +  0 + k) * IB], v0[k]);
                v1[k] = fmaf(A[(ptrdiff_t)(i +  4 + k) * IA], B[(ptrdiff_t)(i +  4 + k) * IB], v1[k]);
                v2[k] = fmaf(A[(ptrdiff_t)(i +  8 + k) * IA], B[(ptrdiff_t)(i +  8 + k) * IB], v2[k]);
                v3[k] = fmaf(A[(ptrdiff_t)(i + 12 + k) * IA], B[(ptrdiff_t)(i + 12 + k) * IB], v3[k]);
                v4[k] = fmaf(A[(ptrdiff_t)(i + 16 + k) * IA], B[(ptrdiff_t)(i + 16 + k) * IB], v4[k]);
                v5[k] = fmaf(A[(ptrdiff_t)(i + 20 + k) * IA], B[(ptrdiff_t)(i + 20 + k) * IB], v5[k]);
                v6[k] = fmaf(A[(ptrdiff_t)(i + 24 + k) * IA], B[(ptrdiff_t)(i + 24 + k) * IB], v6[k]);
                v7[k] = fmaf(A[(ptrdiff_t)(i + 28 + k) * IA], B[(ptrdiff_t)(i + 28 + k) * IB], v7[k]);
            }
        }
        for (int k = 0; k < 4; k++) {
            float t01 = v0[k] + v1[k];
            float t23 = v2[k] + v3[k];
            float t45 = v4[k] + v5[k];
            float t67 = v6[k] + v7[k];
            v[k] = (t01 + t23) + (t45 + t67);
        }
    }

    for (; i + 4 <= N; i += 4) {
        for (int k = 0; k < 4; k++) {
            v[k] = fmaf(A[(ptrdiff_t)(i + k) * IA], B[(ptrdiff_t)(i + k) * IB], v[k]);
        }
    }

    float d0 = v[0] + v[1];
    float d1 = v[2] + v[3];
    if (i + 2 <= N) {
        d0 = fmaf(A[(ptrdiff_t)i * IA],       B[(ptrdiff_t)i * IB],       d0);
        d1 = fmaf(A[(ptrdiff_t)(i + 1) * IA], B[(ptrdiff_t)(i + 1) * IB], d1);
        i += 2;
    }
    float s = d0 + d1;
    if (i < N) {
        s = fmaf(A[(ptrdiff_t)i * IA], B[(ptrdiff_t)i * IB], s);
    }
    return s;
}

void cr_vDSP_dotpr(const float *A, ptrdiff_t IA,
                   const float *B, ptrdiff_t IB,
                   float *C, size_t N) {
    if (IA == 1 && IB == 1) {
        *C = dotpr_unit_pos(A, B, N);
        return;
    }
    if (IA == -1 && IB == -1) {
        if (N >= 4) {
            *C = dotpr_unit_pos(A - (ptrdiff_t)(N - 1), B - (ptrdiff_t)(N - 1), N);
        } else {
            float s = 0.0f;
            for (size_t i = 0; i < N; i++) {
                s = fmaf(A[-(ptrdiff_t)i], B[-(ptrdiff_t)i], s);
            }
            *C = s;
        }
        return;
    }
    if ((IA == -1 && IB == 1) || (IA == 1 && IB == -1)) {
        *C = dotpr_unit_opp(A, IA, B, IB, N);
        return;
    }

    float s = 0.0f;
    for (size_t i = 0; i < N; i++) {
        s = fmaf(A[(ptrdiff_t)i * IA], B[(ptrdiff_t)i * IB], s);
    }
    *C = s;
}

/* -------------------------------------------------------------------------
 * cr_vDSP_conv
 *
 * Discovered black-box structure:
 *
 * 1) Fast path (IA == 1 && (IF == +1 || IF == -1) && IC == 1):
 *    - IF == -1 is bit-identical to indexing F[-p] in the exact same tap
 *      order p = 0 .. P - 1.
 *    - P == 0: writes +0.0f to C[0..N-1].
 *    - P < 4:  per-output sequential FMA starting with mul (A[n] * F[0]).
 *    - P >= 4: output-blocked into 16 -> 4 -> 1 outputs:
 *      (a) 16-output block (lanes 0..15, 3 accumulators s0, s1, s2 per lane):
 *          - Note the period-16 lane split: lanes {0..3, 8..11, 12..15}
 *            (12 outputs) vs lanes {4..7} (4 outputs) use distinct 8-tap
 *            FMA schedules (explaining the 12x/4x period-16 signature):
 *            * Prologue (k = 0..7, when P >= 8), mul-initialized:
 *              - outer 12 lanes: s0: 0->3->6, s1: 1->4->7, s2: 2->5
 *              - middle 4 lanes: s0: 0->4->7, s1: 1->5->3, s2: 2->6
 *            * Main 8-tap loop (k = 8, 16, ... while k + 8 <= P):
 *              - outer 12 lanes: s2: +0->+3->+6, s0: +1->+4->+7, s1: +2->+5
 *              - middle 4 lanes: s2: +0->+4->+7, s0: +1->+5->+3, s1: +2->+6
 *            * Optional 4-tap block (if k + 4 <= P; mul-init if k == 0):
 *              - all 16 lanes:   s1: +0->+2, s2: +1, s0: +3
 *            * Scalar 1-tap tail (while k < P):
 *              - all 16 lanes:   s0 = fmaf(a[k], F[k], s0)
 *            * Reduction:        C[lane] = (s1 + s2) + s0
 *      (b) 4-output block (lanes 0..3):
 *          - If P >= 8: 8-lane (acc0[4], acc1[4]) mul-init + 8-tap FMA loop,
 *            v = acc0 + acc1; else v = a[0..3] * F[0..3] (k = 4).
 *          - Optional 4-tap FMA into v[0..3].
 *          - Remaining 1..3 taps accumulate sequentially into lane 0 (v[0])
 *            BEFORE horizontal sum.
 *          - Reduction: (v[0] + v[1]) + (v[2] + v[3]).
 *      (c) 1-output tail:
 *          - Zero-initialized (+0.0f): if P >= 8, 8-lane FMA loop ->
 *            v = acc0 + acc1 -> s = (v0+v1)+(v2+v3); then scalar FMA tail
 *            for remaining P % 8 taps (or all P taps when P < 8).
 *
 * 2) General strided path (any other (IA, IF, IC)):
 *    - Delegates per output to cr_vDSP_dotpr(A + n * IA, IA, F, IF, &C[n * IC], P).
 * ------------------------------------------------------------------------- */

static inline float conv_tap(const float *F, ptrdiff_t IF, size_t k) {
    return F[(ptrdiff_t)k * IF];
}

static void conv_block16(const float *A, const float *F, ptrdiff_t IF,
                         float *C, size_t P) {
    float out[16];
    for (int lane = 0; lane < 16; lane++) {
        int is_mid = (lane >= 4 && lane < 8);
        const float *a = A + lane;
        float s0, s1, s2;
        size_t k = 0;

        if (P >= 8) {
            if (!is_mid) {
                s0 = a[0] * conv_tap(F, IF, 0);
                s1 = a[1] * conv_tap(F, IF, 1);
                s2 = a[2] * conv_tap(F, IF, 2);
                s0 = fmaf(a[3], conv_tap(F, IF, 3), s0);
                s1 = fmaf(a[4], conv_tap(F, IF, 4), s1);
                s2 = fmaf(a[5], conv_tap(F, IF, 5), s2);
                s0 = fmaf(a[6], conv_tap(F, IF, 6), s0);
                s1 = fmaf(a[7], conv_tap(F, IF, 7), s1);
            } else {
                s0 = a[0] * conv_tap(F, IF, 0);
                s1 = a[1] * conv_tap(F, IF, 1);
                s2 = a[2] * conv_tap(F, IF, 2);
                s0 = fmaf(a[4], conv_tap(F, IF, 4), s0);
                s1 = fmaf(a[5], conv_tap(F, IF, 5), s1);
                s2 = fmaf(a[6], conv_tap(F, IF, 6), s2);
                s0 = fmaf(a[7], conv_tap(F, IF, 7), s0);
                s1 = fmaf(a[3], conv_tap(F, IF, 3), s1);
            }
            k = 8;
            while (k + 8 <= P) {
                if (!is_mid) {
                    s2 = fmaf(a[k + 0], conv_tap(F, IF, k + 0), s2);
                    s0 = fmaf(a[k + 1], conv_tap(F, IF, k + 1), s0);
                    s1 = fmaf(a[k + 2], conv_tap(F, IF, k + 2), s1);
                    s2 = fmaf(a[k + 3], conv_tap(F, IF, k + 3), s2);
                    s0 = fmaf(a[k + 4], conv_tap(F, IF, k + 4), s0);
                    s1 = fmaf(a[k + 5], conv_tap(F, IF, k + 5), s1);
                    s2 = fmaf(a[k + 6], conv_tap(F, IF, k + 6), s2);
                    s0 = fmaf(a[k + 7], conv_tap(F, IF, k + 7), s0);
                } else {
                    s2 = fmaf(a[k + 0], conv_tap(F, IF, k + 0), s2);
                    s0 = fmaf(a[k + 1], conv_tap(F, IF, k + 1), s0);
                    s1 = fmaf(a[k + 2], conv_tap(F, IF, k + 2), s1);
                    s2 = fmaf(a[k + 4], conv_tap(F, IF, k + 4), s2);
                    s0 = fmaf(a[k + 5], conv_tap(F, IF, k + 5), s0);
                    s1 = fmaf(a[k + 6], conv_tap(F, IF, k + 6), s1);
                    s2 = fmaf(a[k + 7], conv_tap(F, IF, k + 7), s2);
                    s0 = fmaf(a[k + 3], conv_tap(F, IF, k + 3), s0);
                }
                k += 8;
            }
            if (k + 4 <= P) {
                s1 = fmaf(a[k + 0], conv_tap(F, IF, k + 0), s1);
                s2 = fmaf(a[k + 1], conv_tap(F, IF, k + 1), s2);
                s1 = fmaf(a[k + 2], conv_tap(F, IF, k + 2), s1);
                s0 = fmaf(a[k + 3], conv_tap(F, IF, k + 3), s0);
                k += 4;
            }
        } else {
            /* 4 <= P < 8: mul-initialize all 3 accumulators */
            s1 = a[0] * conv_tap(F, IF, 0);
            s2 = a[1] * conv_tap(F, IF, 1);
            s1 = fmaf(a[2], conv_tap(F, IF, 2), s1);
            s0 = a[3] * conv_tap(F, IF, 3);
            k = 4;
        }

        while (k < P) {
            s0 = fmaf(a[k], conv_tap(F, IF, k), s0);
            k++;
        }
        out[lane] = (s1 + s2) + s0;
    }
    for (int lane = 0; lane < 16; lane++) {
        C[lane] = out[lane];
    }
}

static void conv_block4(const float *A, const float *F, ptrdiff_t IF,
                        float *C, size_t P) {
    float out[4];
    for (int lane = 0; lane < 4; lane++) {
        const float *a = A + lane;
        float v[4];
        size_t k = 0;

        if (P >= 8) {
            float acc0[4], acc1[4];
            for (int j = 0; j < 4; j++) {
                acc0[j] = a[j]     * conv_tap(F, IF, (size_t)j);
                acc1[j] = a[4 + j] * conv_tap(F, IF, (size_t)(4 + j));
            }
            k = 8;
            for (; k + 8 <= P; k += 8) {
                for (int j = 0; j < 4; j++) {
                    acc0[j] = fmaf(a[k +     j], conv_tap(F, IF, k +     (size_t)j), acc0[j]);
                    acc1[j] = fmaf(a[k + 4 + j], conv_tap(F, IF, k + 4 + (size_t)j), acc1[j]);
                }
            }
            for (int j = 0; j < 4; j++) {
                v[j] = acc0[j] + acc1[j];
            }
            if (k + 4 <= P) {
                for (int j = 0; j < 4; j++) {
                    v[j] = fmaf(a[k + j], conv_tap(F, IF, k + (size_t)j), v[j]);
                }
                k += 4;
            }
        } else {
            for (int j = 0; j < 4; j++) {
                v[j] = a[j] * conv_tap(F, IF, (size_t)j);
            }
            k = 4;
        }

        while (k < P) {
            v[0] = fmaf(a[k], conv_tap(F, IF, k), v[0]);
            k++;
        }
        out[lane] = (v[0] + v[1]) + (v[2] + v[3]);
    }
    for (int lane = 0; lane < 4; lane++) {
        C[lane] = out[lane];
    }
}

static float conv_block1(const float *a, const float *F, ptrdiff_t IF, size_t P) {
    float s = 0.0f;
    size_t k = 0;
    if (P >= 8) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (; k + 8 <= P; k += 8) {
            for (int j = 0; j < 4; j++) {
                acc0[j] = fmaf(a[k +     j], conv_tap(F, IF, k +     (size_t)j), acc0[j]);
                acc1[j] = fmaf(a[k + 4 + j], conv_tap(F, IF, k + 4 + (size_t)j), acc1[j]);
            }
        }
        float v[4];
        for (int j = 0; j < 4; j++) {
            v[j] = acc0[j] + acc1[j];
        }
        s = (v[0] + v[1]) + (v[2] + v[3]);
    }
    while (k < P) {
        s = fmaf(a[k], conv_tap(F, IF, k), s);
        k++;
    }
    return s;
}

void cr_vDSP_conv(const float *A, ptrdiff_t IA,
                  const float *F, ptrdiff_t IF,
                  float *C, ptrdiff_t IC,
                  size_t N, size_t P) {
    if (N == 0) {
        return;
    }
    if (P == 0) {
        for (size_t n = 0; n < N; n++) {
            C[(ptrdiff_t)n * IC] = 0.0f;
        }
        return;
    }

    if (IA == 1 && (IF == 1 || IF == -1) && IC == 1) {
        if (P < 4) {
            for (size_t n = 0; n < N; n++) {
                float s = A[n] * conv_tap(F, IF, 0);
                for (size_t k = 1; k < P; k++) {
                    s = fmaf(A[n + k], conv_tap(F, IF, k), s);
                }
                C[n] = s;
            }
            return;
        }

        size_t n = 0;
        for (; n + 16 <= N; n += 16) {
            conv_block16(A + n, F, IF, C + n, P);
        }
        for (; n + 4 <= N; n += 4) {
            conv_block4(A + n, F, IF, C + n, P);
        }
        for (; n < N; n++) {
            C[n] = conv_block1(A + n, F, IF, P);
        }
        return;
    }

    for (size_t n = 0; n < N; n++) {
        cr_vDSP_dotpr(A + (ptrdiff_t)n * IA, IA, F, IF, &C[(ptrdiff_t)n * IC], P);
    }
}
