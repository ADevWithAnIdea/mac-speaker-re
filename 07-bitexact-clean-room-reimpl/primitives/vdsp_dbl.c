/*
 * vdsp_dbl.c — Clean-room, portable, zero-Accelerate-dependency ISO C99
 * reimplementation of Apple Accelerate / vDSP primitives:
 *   - cr_vDSP_svesq
 *   - cr_vDSP_biquad_CreateSetupD / DestroySetupD / cr_vDSP_biquadD
 *   - cr_vDSP_dotprD
 *   - cr_vDSP_convD
 *
 * All algorithmic structures (accumulator lane widths, FMA ordering,
 * reduction trees, lookahead coefficients, block sizes, alignment prologues,
 * and stride dispatch) were determined strictly via black-box mathematical
 * probing against public Accelerate APIs.
 *
 * ZERO Accelerate.framework includes; portable ISO C99 + explicit fmaf()/fma()
 * with `#pragma STDC FP_CONTRACT OFF`.
 */

#pragma STDC FP_CONTRACT OFF

#include "vdsp_dbl.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* ========================================================================= */
/* 1. cr_vDSP_svesq                                                          */
/*                                                                           */
/* Discovered black-box structure:                                           */
/*   - N == 0: *C = +0.0f.                                                   */
/*   - IA == -1: reverses pointer (A -= N - 1; IA = 1) and enters unit path. */
/*   - IA != 1:  4-lane zero-init FMA loop, pairwise reduction               */
/*               (v[0] + v[1]) + (v[2] + v[3]), scalar FMA tail.             */
/*   - IA == 1 (alignment-independent):                                      */
/*     * N >= 64: dual 16-lane accumulators a[0..15] = A[0..15]^2,           */
/*                b[0..15] = A[16..31]^2, i = 32;                            */
/*                while (N - i >= 64): FMA A[i..i+15]^2 -> a,                */
/*                A[i+16..i+31]^2 -> b, i += 32;                             */
/*                epilogue 32: FMA A[i..i+15]^2 -> a, then a += b,           */
/*                then FMA A[i+16..i+31]^2 -> a, i += 32;                    */
/*                reduce 16 -> 4 via (a[j]+a[8+j]) + (a[4+j]+a[12+j]).       */
/*     * 32 <= N < 64: single 16-lane a[0..15] = A[0..15]^2,                 */
/*                FMA A[16..31]^2 -> a, i = 32, same 16 -> 4 reduction.      */
/*     * 16 <= N < 32: non-FMA (A[j]^2+A[8+j]^2) + (A[4+j]^2+A[12+j]^2).     */
/*     * 8  <= N < 16: non-FMA A[j]^2 + A[4+j]^2.                            */
/*     * 4  <= N < 8:  v0[j] = A[j]^2.                                       */
/*     * Tail: 4-lane FMA loop into v0[0..3], optional 2-lane FMA into       */
/*             v0[0..1], optional 1-lane FMA into v0[0],                     */
/*             final *C = (v0[0] + v0[1]) + (v0[2] + v0[3]).                 */
/* ========================================================================= */

void cr_vDSP_svesq(const float *A, ptrdiff_t IA,
                   float *C, size_t N) {
    if (N == 0) {
        *C = 0.0f;
        return;
    }

    if (IA == -1) {
        A = A - (ptrdiff_t)(N - 1);
        IA = 1;
    }

    if (IA != 1) {
        float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        size_t i = 0;
        while (i + 4 <= N) {
            const float a0 = A[(ptrdiff_t)(i + 0) * IA];
            const float a1 = A[(ptrdiff_t)(i + 1) * IA];
            const float a2 = A[(ptrdiff_t)(i + 2) * IA];
            const float a3 = A[(ptrdiff_t)(i + 3) * IA];
            v[0] = fmaf(a0, a0, v[0]);
            v[1] = fmaf(a1, a1, v[1]);
            v[2] = fmaf(a2, a2, v[2]);
            v[3] = fmaf(a3, a3, v[3]);
            i += 4;
        }
        float s = (v[0] + v[1]) + (v[2] + v[3]);
        while (i < N) {
            const float a = A[(ptrdiff_t)i * IA];
            s = fmaf(a, a, s);
            i++;
        }
        *C = s;
        return;
    }

    float v0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    size_t i = 0;

    if (N >= 32) {
        float a[16];
        for (int k = 0; k < 16; k++) {
            a[k] = A[k] * A[k];
        }
        if (N >= 64) {
            float b[16];
            for (int k = 0; k < 16; k++) {
                b[k] = A[16 + k] * A[16 + k];
            }
            i = 32;
            while (N - i >= 64) {
                for (int k = 0; k < 16; k++) {
                    const float x = A[i + (size_t)k];
                    const float y = A[i + 16 + (size_t)k];
                    a[k] = fmaf(x, x, a[k]);
                    b[k] = fmaf(y, y, b[k]);
                }
                i += 32;
            }
            for (int k = 0; k < 16; k++) {
                const float x = A[i + (size_t)k];
                a[k] = fmaf(x, x, a[k]);
            }
            for (int k = 0; k < 16; k++) {
                a[k] += b[k];
            }
            for (int k = 0; k < 16; k++) {
                const float y = A[i + 16 + (size_t)k];
                a[k] = fmaf(y, y, a[k]);
            }
            i += 32;
        } else {
            for (int k = 0; k < 16; k++) {
                const float y = A[16 + k];
                a[k] = fmaf(y, y, a[k]);
            }
            i = 32;
        }

        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = a[j] + a[8 + j];
            v1[j] = a[4 + j] + a[12 + j];
        }
        for (int j = 0; j < 4; j++) {
            v0[j] += v1[j];
        }
    } else if (N >= 16) {
        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] * A[j] + A[8 + j] * A[8 + j];
            v1[j] = A[4 + j] * A[4 + j] + A[12 + j] * A[12 + j];
        }
        for (int j = 0; j < 4; j++) {
            v0[j] += v1[j];
        }
        i = 16;
    } else if (N >= 8) {
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] * A[j] + A[4 + j] * A[4 + j];
        }
        i = 8;
    } else if (N >= 4) {
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] * A[j];
        }
        i = 4;
    }

    while (N - i >= 4) {
        for (int j = 0; j < 4; j++) {
            const float x = A[i + (size_t)j];
            v0[j] = fmaf(x, x, v0[j]);
        }
        i += 4;
    }
    if (N - i >= 2) {
        v0[0] = fmaf(A[i],     A[i],     v0[0]);
        v0[1] = fmaf(A[i + 1], A[i + 1], v0[1]);
        i += 2;
    }
    if (i < N) {
        v0[0] = fmaf(A[i], A[i], v0[0]);
    }

    *C = (v0[0] + v0[1]) + (v0[2] + v0[3]);
}

/* ========================================================================= */
/* 2. cr_vDSP_biquadD                                                        */
/*                                                                           */
/* Discovered black-box structure:                                           */
/*   - Section-by-section DF-I cascade using Delay[2*m..2*m+1] = (x2, x1)    */
/*     for section m and Delay[2*M..2*M+1] = (y2, y1) of the final section.  */
/*   - Global stride dispatch: fast path enabled iff IX == 1 && IY == 1.     */
/*   - Setup precomputes 4-sample lookahead pole-response constants from     */
/*     (a1, a2) using pow(a1, 3.0) and pow(a1, 4.0):                         */
/*       c1[0] = -a1                                                         */
/*       c1[1] = a1*a1 - a2                                                  */
/*       c1[2] = fma(2*a1, a2, -pow(a1, 3.0))                                */
/*       c1[3] = fma(-3*a1*a1, a2, pow(a1, 4.0) + a2*a2)                     */
/*       c2[0] = -a2                                                         */
/*       c2[1] = a1*a2                                                       */
/*       c2[2] = fma(-a1*a1, a2, a2*a2)                                      */
/*       c2[3] = fma(pow(a1, 3.0), a2, -2*a1*a2*a2)                          */
/*   - Scalar DF-I step (used for N < 4, non-unit strides, alignment         */
/*     prologue, and N % 4 tail):                                            */
/*       y = fma(-a2, y2, fma(-a1, y1, fma(b2, x2, fma(b0, x0, b1*x1))))     */
/*   - Fast path (IX == 1 && IY == 1 && N >= 4):                             */
/*     * 16-byte alignment prologue on Y: if ((uintptr_t)Y & 15) != 0, run   */
/*       1 scalar DF-I sample first.                                         */
/*     * 4-sample lookahead block loop (while i + 4 <= N):                   */
/*       - Non-FMA FIR: ff[k] = (b1*x[k-1] + b2*x[k-2]) + b0*x[k]            */
/*       - Even/odd FMA state-propagation + feedforward lookahead:           */
/*         Y[0] = fma(c2[0], y2, ff0)                 + fma(c1[0], y1, 0.0)  */
/*         Y[1] = fma(c2[1], y2, c1[0]*ff0)           + fma(c1[1], y1, ff1)  */
/*         Y[2] = (fma(c2[2], y2, c1[1]*ff0) + ff2)   + (fma(c1[2], y1,      */
/*                                                           c1[0]*ff1)+0.0) */
/*         Y[3] = (fma(c2[3], y2, c1[2]*ff0) + c1[0]*ff2)                    */
/*              + (fma(c1[3], y1, c1[1]*ff1) + ff3)                          */
/*     * Scalar DF-I tail for remaining 0..3 samples.                        */
/* ========================================================================= */

typedef struct {
    double b0, b1, b2, a1, a2;
    double c1[4];
    double c2[4];
} cr_BiquadSecD;

struct cr_vDSP_biquad_SetupStructD {
    size_t         num_sections;
    cr_BiquadSecD *secs;
};

cr_vDSP_biquad_SetupD cr_vDSP_biquad_CreateSetupD(
    const double *Coefficients,
    size_t        M)
{
    if (M > 0 && !Coefficients) {
        return NULL;
    }
    struct cr_vDSP_biquad_SetupStructD *st =
        (struct cr_vDSP_biquad_SetupStructD *)calloc(1, sizeof(*st));
    if (!st) {
        return NULL;
    }
    st->num_sections = M;
    if (M == 0) {
        st->secs = NULL;
        return st;
    }
    st->secs = (cr_BiquadSecD *)calloc(M, sizeof(cr_BiquadSecD));
    if (!st->secs) {
        free(st);
        return NULL;
    }
    for (size_t m = 0; m < M; m++) {
        const double *p = Coefficients + m * 5;
        cr_BiquadSecD *s = &st->secs[m];
        const double a1 = p[3];
        const double a2 = p[4];
        const double a1_2 = a1 * a1;
        const double a2_2 = a2 * a2;
        const double p3 = pow(a1, 3.0);
        const double p4 = pow(a1, 4.0);

        s->b0 = p[0];
        s->b1 = p[1];
        s->b2 = p[2];
        s->a1 = a1;
        s->a2 = a2;

        s->c1[0] = -a1;
        s->c1[1] = a1_2 - a2;
        s->c1[2] = fma(2.0 * a1, a2, -p3);
        s->c1[3] = fma(-3.0 * a1_2, a2, p4 + a2_2);

        s->c2[0] = -a2;
        s->c2[1] = a1 * a2;
        s->c2[2] = fma(-a1_2, a2, a2_2);
        s->c2[3] = fma(p3, a2, -2.0 * a1 * a2_2);
    }
    return st;
}

void cr_vDSP_biquad_DestroySetupD(cr_vDSP_biquad_SetupD Setup) {
    if (!Setup) {
        return;
    }
    free(Setup->secs);
    free(Setup);
}

static inline double cr_biquadD_scalar_step(
    const cr_BiquadSecD *s,
    double x0, double x1, double x2,
    double y1, double y2)
{
    double y = s->b1 * x1;
    y = fma(s->b0, x0, y);
    y = fma(s->b2, x2, y);
    y = fma(-s->a1, y1, y);
    y = fma(-s->a2, y2, y);
    return y;
}

static void cr_biquadD_section(
    const cr_BiquadSecD *s,
    double *dx2, double *dx1, double *dy2, double *dy1,
    const double *X, ptrdiff_t IX,
    double *Y, ptrdiff_t IY,
    size_t N, int allow_vec)
{
    double x2 = *dx2;
    double x1 = *dx1;
    double y2 = *dy2;
    double y1 = *dy1;
    size_t i = 0;

    if (allow_vec && N >= 4) {
        if ((((uintptr_t)Y) & 15u) != 0) {
            const double x0 = X[0];
            const double y0 = cr_biquadD_scalar_step(s, x0, x1, x2, y1, y2);
            Y[0] = y0;
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = y0;
            i = 1;
        }

        const double b0 = s->b0;
        const double b1 = s->b1;
        const double b2 = s->b2;
        const double *c1 = s->c1;
        const double *c2 = s->c2;

        while (i + 4 <= N) {
            const double xb0 = X[i + 0];
            const double xb1 = X[i + 1];
            const double xb2 = X[i + 2];
            const double xb3 = X[i + 3];

            const double ff0 = (b1 * x1  + b2 * x2)  + b0 * xb0;
            const double ff1 = (b1 * xb0 + b2 * x1)  + b0 * xb1;
            const double ff2 = (b1 * xb1 + b2 * xb0) + b0 * xb2;
            const double ff3 = (b1 * xb2 + b2 * xb1) + b0 * xb3;

            const double o0 = fma(c1[0], y1, 0.0);
            const double e0 = fma(c2[0], y2, ff0);
            const double o1 = fma(c1[1], y1, ff1);
            const double e1 = fma(c2[1], y2, c1[0] * ff0);
            const double o2 = fma(c1[2], y1, c1[0] * ff1) + 0.0;
            const double e2 = fma(c2[2], y2, c1[1] * ff0) + ff2;
            const double o3 = fma(c1[3], y1, c1[1] * ff1) + ff3;
            const double e3 = fma(c2[3], y2, c1[2] * ff0) + c1[0] * ff2;

            const double yb0 = e0 + o0;
            const double yb1 = e1 + o1;
            const double yb2 = e2 + o2;
            const double yb3 = e3 + o3;

            Y[i + 0] = yb0;
            Y[i + 1] = yb1;
            Y[i + 2] = yb2;
            Y[i + 3] = yb3;

            x2 = xb2;
            x1 = xb3;
            y2 = yb2;
            y1 = yb3;
            i += 4;
        }
    }

    for (; i < N; i++) {
        const double x0 = X[(ptrdiff_t)i * IX];
        const double y0 = cr_biquadD_scalar_step(s, x0, x1, x2, y1, y2);
        Y[(ptrdiff_t)i * IY] = y0;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
    }

    *dx2 = x2;
    *dx1 = x1;
    *dy2 = y2;
    *dy1 = y1;
}

void cr_vDSP_biquadD(
    cr_vDSP_biquad_SetupD Setup,
    double               *Delay,
    const double         *X,
    ptrdiff_t             IX,
    double               *Y,
    ptrdiff_t             IY,
    size_t                N)
{
    if (!Setup || !Delay || !X || !Y || N == 0 || Setup->num_sections == 0) {
        return;
    }

    const size_t M = Setup->num_sections;
    const int allow_vec = (IX == 1 && IY == 1);

    double prev_y2 = Delay[0];
    double prev_y1 = Delay[1];

    for (size_t m = 0; m < M; m++) {
        double x2 = prev_y2;
        double x1 = prev_y1;
        double y2 = Delay[2 * m + 2];
        double y1 = Delay[2 * m + 3];
        prev_y2 = y2;
        prev_y1 = y1;

        const double *src = (m == 0) ? X : Y;
        const ptrdiff_t src_stride = (m == 0) ? IX : IY;

        cr_biquadD_section(&Setup->secs[m], &x2, &x1, &y2, &y1,
                           src, src_stride, Y, IY, N, allow_vec);

        Delay[2 * m + 0] = x2;
        Delay[2 * m + 1] = x1;
        if (m + 1 == M) {
            Delay[2 * m + 2] = y2;
            Delay[2 * m + 3] = y1;
        }
    }
}

/* ========================================================================= */
/* 3. cr_vDSP_dotprD & cr_vDSP_convD                                         */
/*                                                                           */
/* Discovered black-box structure:                                           */
/*                                                                           */
/* A) cr_vDSP_dotprD(A, IA, B, IB, C, N):                                    */
/*   - N == 0: *C = +0.0.                                                    */
/*   - Fast path iff IA == 1 && IB == 1 && (((uintptr_t)A ^ (uintptr_t)B)    */
/*     & 15) == 0 (same 16-byte alignment parity):                           */
/*     * N >= 16: 8x2 = 16 lanes (v0..v7), loop by 16 -> pairwise reduce to  */
/*       4x2 = 8 lanes (w0..w3) -> optional 8-elem FMA into w0..w3 ->        */
/*       reduce to 2x2 (acc0 = w0+w1, acc1 = w2+w3).                         */
/*     * 8 <= N < 16: 4x2 = 8 lanes (w0..w3), 8-elem FMA -> acc0, acc1.      */
/*     * 2-elem loop FMA into acc0[0..1], then                               */
/*       s = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1]), optional 1-elem FMA. */
/*   - General path (all other strides or mismatched 16-byte parity):        */
/*     * 4-lane zero-init FMA loop (v[0..3]), reduce (v[0]+v[2])+(v[1]+v[3]),*/
/*       scalar FMA tail for remaining N % 4 elements.                       */
/*                                                                           */
/* B) cr_vDSP_convD(A, IA, F, IF, C, IC, N, P):                              */
/*   - N == 0: no-op. P == 0: fills C[n*IC] = +0.0.                          */
/*   - P == 1 (ALL strides): C[n*IC] = A[n*IA] * F[0].                       */
/*   - P == 2 (ALL strides): C[n*IC] = fma(a[0], F[0], a[IA] * F[IF]).       */
/*   - Fast path (IA == 1 && (IF == 1 || IF == -1) && IC == 1):              */
/*     * P == 3: zero-init sequential FMA (0 -> 1 -> 2).                     */
/*     * P >= 4: output-blocked into 8 -> 2 -> 1 outputs:                    */
/*       - block8 (8 outputs): 4 mul-init accumulators v[0..3], 4-tap FMA    */
/*         loop, reduce s = (v[0]+v[1])+(v[2]+v[3]), scalar FMA tail.        */
/*       - block2 (2 outputs): if P >= 8, 8 mul-init acc0[4], acc1[4],       */
/*         8-tap FMA loop -> v = acc0 + acc1 -> optional 4-tap FMA; else     */
/*         4 mul-init v[0..3]; remaining 1..3 taps FMA into v[0] BEFORE      */
/*         horizontal sum (v[0]+v[1])+(v[2]+v[3]).                           */
/*       - block1 (1 output): 4 zero-init accumulators v[0..3], 4-tap FMA    */
/*         loop, reduce s = (v[0]+v[2])+(v[1]+v[3]), scalar FMA tail.        */
/*   - General strided path (all other (IA, IF, IC) with P != 2):            */
/*     * Delegates per output to cr_vDSP_dotprD.                             */
/* ========================================================================= */

static double dotprD_unit_pos_same_align(const double *A, const double *B, size_t N) {
    if (N == 0) {
        return 0.0;
    }

    size_t i = 0;
    double acc0[2] = { 0.0, 0.0 };
    double acc1[2] = { 0.0, 0.0 };

    if (N >= 8) {
        double w0[2] = { 0.0, 0.0 };
        double w1[2] = { 0.0, 0.0 };
        double w2[2] = { 0.0, 0.0 };
        double w3[2] = { 0.0, 0.0 };

        if (N >= 16) {
            double v0[2] = { 0.0, 0.0 };
            double v1[2] = { 0.0, 0.0 };
            double v2[2] = { 0.0, 0.0 };
            double v3[2] = { 0.0, 0.0 };
            double v4[2] = { 0.0, 0.0 };
            double v5[2] = { 0.0, 0.0 };
            double v6[2] = { 0.0, 0.0 };
            double v7[2] = { 0.0, 0.0 };

            for (; i + 16 <= N; i += 16) {
                for (int k = 0; k < 2; k++) {
                    v0[k] = fma(A[i +  0 + (size_t)k], B[i +  0 + (size_t)k], v0[k]);
                    v1[k] = fma(A[i +  2 + (size_t)k], B[i +  2 + (size_t)k], v1[k]);
                    v2[k] = fma(A[i +  4 + (size_t)k], B[i +  4 + (size_t)k], v2[k]);
                    v3[k] = fma(A[i +  6 + (size_t)k], B[i +  6 + (size_t)k], v3[k]);
                    v4[k] = fma(A[i +  8 + (size_t)k], B[i +  8 + (size_t)k], v4[k]);
                    v5[k] = fma(A[i + 10 + (size_t)k], B[i + 10 + (size_t)k], v5[k]);
                    v6[k] = fma(A[i + 12 + (size_t)k], B[i + 12 + (size_t)k], v6[k]);
                    v7[k] = fma(A[i + 14 + (size_t)k], B[i + 14 + (size_t)k], v7[k]);
                }
            }
            for (int k = 0; k < 2; k++) {
                w0[k] = v0[k] + v1[k];
                w1[k] = v2[k] + v3[k];
                w2[k] = v4[k] + v5[k];
                w3[k] = v6[k] + v7[k];
            }
        }

        if (i + 8 <= N) {
            for (int k = 0; k < 2; k++) {
                w0[k] = fma(A[i + 0 + (size_t)k], B[i + 0 + (size_t)k], w0[k]);
                w1[k] = fma(A[i + 2 + (size_t)k], B[i + 2 + (size_t)k], w1[k]);
                w2[k] = fma(A[i + 4 + (size_t)k], B[i + 4 + (size_t)k], w2[k]);
                w3[k] = fma(A[i + 6 + (size_t)k], B[i + 6 + (size_t)k], w3[k]);
            }
            i += 8;
        }

        for (int k = 0; k < 2; k++) {
            acc0[k] = w0[k] + w1[k];
            acc1[k] = w2[k] + w3[k];
        }
    }

    for (; i + 2 <= N; i += 2) {
        acc0[0] = fma(A[i + 0], B[i + 0], acc0[0]);
        acc0[1] = fma(A[i + 1], B[i + 1], acc0[1]);
    }

    double s = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1]);
    if (i < N) {
        s = fma(A[i], B[i], s);
    }
    return s;
}

void cr_vDSP_dotprD(const double *A, ptrdiff_t IA,
                    const double *B, ptrdiff_t IB,
                    double *C, size_t N) {
    if (N == 0) {
        *C = 0.0;
        return;
    }

    if (IA == 1 && IB == 1 && ((((uintptr_t)A ^ (uintptr_t)B) & 15u) == 0)) {
        *C = dotprD_unit_pos_same_align(A, B, N);
        return;
    }

    double v[4] = { 0.0, 0.0, 0.0, 0.0 };
    size_t i = 0;
    for (; i + 4 <= N; i += 4) {
        for (int k = 0; k < 4; k++) {
            v[k] = fma(A[(ptrdiff_t)(i + (size_t)k) * IA],
                       B[(ptrdiff_t)(i + (size_t)k) * IB],
                       v[k]);
        }
    }
    double s = (v[0] + v[2]) + (v[1] + v[3]);
    for (; i < N; i++) {
        s = fma(A[(ptrdiff_t)i * IA], B[(ptrdiff_t)i * IB], s);
    }
    *C = s;
}

static inline double convD_tap(const double *F, ptrdiff_t IF, size_t k) {
    return F[(ptrdiff_t)k * IF];
}

static void convD_block8(const double *A, const double *F, ptrdiff_t IF,
                         double *C, size_t P) {
    double out[8];
    for (int lane = 0; lane < 8; lane++) {
        const double *a = A + lane;
        double v[4];
        for (int j = 0; j < 4; j++) {
            v[j] = a[j] * convD_tap(F, IF, (size_t)j);
        }
        size_t k = 4;
        for (; k + 4 <= P; k += 4) {
            for (int j = 0; j < 4; j++) {
                v[j] = fma(a[k + (size_t)j], convD_tap(F, IF, k + (size_t)j), v[j]);
            }
        }
        double s = (v[0] + v[1]) + (v[2] + v[3]);
        for (; k < P; k++) {
            s = fma(a[k], convD_tap(F, IF, k), s);
        }
        out[lane] = s;
    }
    for (int lane = 0; lane < 8; lane++) {
        C[lane] = out[lane];
    }
}

static void convD_block2(const double *A, const double *F, ptrdiff_t IF,
                         double *C, size_t P) {
    double out[2];
    for (int lane = 0; lane < 2; lane++) {
        const double *a = A + lane;
        double v[4];
        size_t k = 0;

        if (P >= 8) {
            double acc0[4], acc1[4];
            for (int j = 0; j < 4; j++) {
                acc0[j] = a[j]     * convD_tap(F, IF, (size_t)j);
                acc1[j] = a[4 + j] * convD_tap(F, IF, (size_t)(4 + j));
            }
            k = 8;
            for (; k + 8 <= P; k += 8) {
                for (int j = 0; j < 4; j++) {
                    acc0[j] = fma(a[k +     (size_t)j], convD_tap(F, IF, k +     (size_t)j), acc0[j]);
                    acc1[j] = fma(a[k + 4 + (size_t)j], convD_tap(F, IF, k + 4 + (size_t)j), acc1[j]);
                }
            }
            for (int j = 0; j < 4; j++) {
                v[j] = acc0[j] + acc1[j];
            }
            if (k + 4 <= P) {
                for (int j = 0; j < 4; j++) {
                    v[j] = fma(a[k + (size_t)j], convD_tap(F, IF, k + (size_t)j), v[j]);
                }
                k += 4;
            }
        } else {
            for (int j = 0; j < 4; j++) {
                v[j] = a[j] * convD_tap(F, IF, (size_t)j);
            }
            k = 4;
        }

        while (k < P) {
            v[0] = fma(a[k], convD_tap(F, IF, k), v[0]);
            k++;
        }
        out[lane] = (v[0] + v[1]) + (v[2] + v[3]);
    }
    C[0] = out[0];
    C[1] = out[1];
}

static double convD_block1(const double *a, const double *F, ptrdiff_t IF, size_t P) {
    double v[4] = { 0.0, 0.0, 0.0, 0.0 };
    size_t k = 0;
    for (; k + 4 <= P; k += 4) {
        for (int j = 0; j < 4; j++) {
            v[j] = fma(a[k + (size_t)j], convD_tap(F, IF, k + (size_t)j), v[j]);
        }
    }
    double s = (v[0] + v[2]) + (v[1] + v[3]);
    for (; k < P; k++) {
        s = fma(a[k], convD_tap(F, IF, k), s);
    }
    return s;
}

void cr_vDSP_convD(const double *A, ptrdiff_t IA,
                   const double *F, ptrdiff_t IF,
                   double *C, ptrdiff_t IC,
                   size_t N, size_t P) {
    if (N == 0) {
        return;
    }
    if (P == 0) {
        for (size_t n = 0; n < N; n++) {
            C[(ptrdiff_t)n * IC] = 0.0;
        }
        return;
    }
    if (P == 1) {
        const double f0 = F[0];
        for (size_t n = 0; n < N; n++) {
            C[(ptrdiff_t)n * IC] = A[(ptrdiff_t)n * IA] * f0;
        }
        return;
    }
    if (P == 2) {
        for (size_t n = 0; n < N; n++) {
            const double *a = A + (ptrdiff_t)n * IA;
            C[(ptrdiff_t)n * IC] = fma(a[0], F[0], a[IA] * F[IF]);
        }
        return;
    }

    if (IA == 1 && (IF == 1 || IF == -1) && IC == 1) {
        if (P == 3) {
            const double f0 = convD_tap(F, IF, 0);
            const double f1 = convD_tap(F, IF, 1);
            const double f2 = convD_tap(F, IF, 2);
            for (size_t n = 0; n < N; n++) {
                double s = 0.0;
                s = fma(A[n + 0], f0, s);
                s = fma(A[n + 1], f1, s);
                s = fma(A[n + 2], f2, s);
                C[n] = s;
            }
            return;
        }

        size_t n = 0;
        for (; n + 8 <= N; n += 8) {
            convD_block8(A + n, F, IF, C + n, P);
        }
        for (; n + 2 <= N; n += 2) {
            convD_block2(A + n, F, IF, C + n, P);
        }
        if (n < N) {
            C[n] = convD_block1(A + n, F, IF, P);
        }
        return;
    }

    for (size_t n = 0; n < N; n++) {
        cr_vDSP_dotprD(A + (ptrdiff_t)n * IA, IA, F, IF, &C[(ptrdiff_t)n * IC], P);
    }
}
