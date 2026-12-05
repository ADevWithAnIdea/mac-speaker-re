/*
 * Clean-room, portable, zero-Accelerate-dependency C implementation of macOS
 * vDSP vector/ramp/reduction/complex/polynomial primitives, bit-exact (0 ULP,
 * memcmp == 0) against native macOS arm64 Accelerate.framework.
 */

#pragma STDC FP_CONTRACT OFF

#include "vdsp_vec.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/* ========================================================================= */
/* 1. Elementwise vector operations                                          */
/* ========================================================================= */

void cr_vDSP_vsmul(const float *A, cr_vDSP_Stride IA,
                   const float *B,
                   float *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N) {
    const float s = *B;
    for (cr_vDSP_Length i = 0; i < N; i++) {
        C[(cr_vDSP_Stride)i * IC] = A[(cr_vDSP_Stride)i * IA] * s;
    }
}

void cr_vDSP_vadd(const float *A, cr_vDSP_Stride IA,
                  const float *B, cr_vDSP_Stride IB,
                  float *C, cr_vDSP_Stride IC,
                  cr_vDSP_Length N) {
    for (cr_vDSP_Length i = 0; i < N; i++) {
        C[(cr_vDSP_Stride)i * IC] = A[(cr_vDSP_Stride)i * IA] + B[(cr_vDSP_Stride)i * IB];
    }
}

void cr_vDSP_vneg(const float *A, cr_vDSP_Stride IA,
                  float *C, cr_vDSP_Stride IC,
                  cr_vDSP_Length N) {
    for (cr_vDSP_Length i = 0; i < N; i++) {
        uint32_t bits;
        float val = A[(cr_vDSP_Stride)i * IA];
        memcpy(&bits, &val, sizeof(bits));
        bits ^= 0x80000000u;
        memcpy(&val, &bits, sizeof(val));
        C[(cr_vDSP_Stride)i * IC] = val;
    }
}

void cr_vDSP_vsadd(const float *A, cr_vDSP_Stride IA,
                   const float *B,
                   float *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N) {
    const float s = *B;
    for (cr_vDSP_Length i = 0; i < N; i++) {
        C[(cr_vDSP_Stride)i * IC] = A[(cr_vDSP_Stride)i * IA] + s;
    }
}

void cr_vDSP_vsdiv(const float *A, cr_vDSP_Stride IA,
                   const float *B,
                   float *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N) {
    /* Always multiplies by the IEEE-754 float32 reciprocal 1.0f / (*B). */
    const float inv = 1.0f / (*B);
    for (cr_vDSP_Length i = 0; i < N; i++) {
        C[(cr_vDSP_Stride)i * IC] = A[(cr_vDSP_Stride)i * IA] * inv;
    }
}

void cr_vDSP_vmul(const float *A, cr_vDSP_Stride IA,
                  const float *B, cr_vDSP_Stride IB,
                  float *C, cr_vDSP_Stride IC,
                  cr_vDSP_Length N) {
    for (cr_vDSP_Length i = 0; i < N; i++) {
        C[(cr_vDSP_Stride)i * IC] = A[(cr_vDSP_Stride)i * IA] * B[(cr_vDSP_Stride)i * IB];
    }
}

/* ========================================================================= */
/* 2. Linear ramp and crossfade operations                                   */
/* ========================================================================= */

void cr_vDSP_vgen(const float *A, const float *B,
                  float *C, cr_vDSP_Stride IC,
                  cr_vDSP_Length N) {
    if (N == 0) {
        return;
    }
    const float start = *A;
    if (N == 1) {
        C[0] = start;
        return;
    }
    const float end = *B;
    const float step = (end - start) / (float)(N - 1);

    cr_vDSP_Length idx = 0;
    cr_vDSP_Length rem = N;
    float r = start;

    /* 16-byte alignment prologue on C when |IC| == 1 */
    if (IC == 1 && rem >= 4) {
        uintptr_t mis = ((uintptr_t)C) & 15u;
        if (mis != 0) {
            cr_vDSP_Length pre = (16u - mis) / 4u;
            if (pre > rem) {
                pre = rem;
            }
            for (cr_vDSP_Length k = 0; k < pre; k++) {
                C[idx++] = r;
                r += step;
            }
            rem -= pre;
        }
    } else if (IC == -1 && rem >= 4) {
        while (rem > 0 && ((((uintptr_t)(C - (ptrdiff_t)idx + 1)) & 15u) != 0)) {
            C[-(cr_vDSP_Stride)idx] = r;
            r += step;
            idx++;
            rem--;
        }
    }

    if (rem >= 4) {
        float v0[4] = {
            fmaf(0.0f, step, r),
            fmaf(1.0f, step, r),
            fmaf(2.0f, step, r),
            fmaf(3.0f, step, r)
        };
        const float s4 = 4.0f * step;

        if ((IC == 1 || IC == -1) && rem >= 32) {
            float v[8][4];
            const float s8 = 8.0f * step;
            const float s16 = 16.0f * step;
            const float s32 = 32.0f * step;

            for (int j = 0; j < 4; j++) {
                v[0][j] = v0[j];
                v[1][j] = v[0][j] + s4;
                v[2][j] = v[0][j] + s8;
                v[3][j] = v[2][j] + s4;
            }
            for (int k = 0; k < 4; k++) {
                for (int j = 0; j < 4; j++) {
                    v[k + 4][j] = v[k][j] + s16;
                }
            }

            while (rem >= 32) {
                for (int k = 0; k < 8; k++) {
                    for (int j = 0; j < 4; j++) {
                        C[(cr_vDSP_Stride)(idx + (cr_vDSP_Length)(k * 4 + j)) * IC] = v[k][j];
                        v[k][j] += s32;
                    }
                }
                idx += 32;
                rem -= 32;
            }
            for (int j = 0; j < 4; j++) {
                v0[j] = v[0][j];
            }
        }

        while (rem >= 4) {
            for (int j = 0; j < 4; j++) {
                C[(cr_vDSP_Stride)(idx + (cr_vDSP_Length)j) * IC] = v0[j];
                v0[j] += s4;
            }
            idx += 4;
            rem -= 4;
        }
        r = v0[0];
    }

    while (rem > 0) {
        C[(cr_vDSP_Stride)idx * IC] = r;
        r += step;
        idx++;
        rem--;
    }
}

void cr_vDSP_vrampmul2(const float *I0, const float *I1, cr_vDSP_Stride IS,
                       float *Start, const float *Step,
                       float *O0, float *O1, cr_vDSP_Stride OS,
                       cr_vDSP_Length N) {
    const float step = *Step;
    float r = *Start;

    cr_vDSP_Length idx = 0;
    cr_vDSP_Length rem = N;

    /* 16-byte alignment prologue driven by O0 when unit-stride */
    if (IS == 1 && OS == 1) {
        while (rem > 0 && ((((uintptr_t)(O0 + idx)) & 15u) != 0)) {
            O0[idx] = I0[idx] * r;
            O1[idx] = I1[idx] * r;
            r += step;
            idx++;
            rem--;
        }
    }

    {
        float v0[4] = {
            fmaf(0.0f, step, r),
            fmaf(1.0f, step, r),
            fmaf(2.0f, step, r),
            fmaf(3.0f, step, r)
        };
        const float s4 = 4.0f * step;

        if (IS == 1 && OS == 1 && rem >= 32) {
            float v[8][4];
            const float s32 = 32.0f * step;

            for (int j = 0; j < 4; j++) {
                v[0][j] = v0[j];
            }
            for (int k = 1; k < 8; k++) {
                for (int j = 0; j < 4; j++) {
                    v[k][j] = v[k - 1][j] + s4;
                }
            }

            while (rem >= 32) {
                for (int k = 0; k < 8; k++) {
                    for (int j = 0; j < 4; j++) {
                        cr_vDSP_Length pos = idx + (cr_vDSP_Length)(k * 4 + j);
                        O0[pos] = I0[pos] * v[k][j];
                        O1[pos] = I1[pos] * v[k][j];
                        v[k][j] += s32;
                    }
                }
                idx += 32;
                rem -= 32;
            }
            for (int j = 0; j < 4; j++) {
                v0[j] = v[0][j];
            }
        }

        while (rem >= 4) {
            for (int j = 0; j < 4; j++) {
                cr_vDSP_Stride i_off = (cr_vDSP_Stride)(idx + (cr_vDSP_Length)j) * IS;
                cr_vDSP_Stride o_off = (cr_vDSP_Stride)(idx + (cr_vDSP_Length)j) * OS;
                O0[o_off] = I0[i_off] * v0[j];
                O1[o_off] = I1[i_off] * v0[j];
                v0[j] += s4;
            }
            idx += 4;
            rem -= 4;
        }
        r = v0[0];
    }

    while (rem > 0) {
        cr_vDSP_Stride i_off = (cr_vDSP_Stride)idx * IS;
        cr_vDSP_Stride o_off = (cr_vDSP_Stride)idx * OS;
        O0[o_off] = I0[i_off] * r;
        O1[o_off] = I1[i_off] * r;
        r += step;
        idx++;
        rem--;
    }
    *Start = r;
}

void cr_vDSP_vrampmuladd2(const float *I0, const float *I1, cr_vDSP_Stride IS,
                          float *Start, const float *Step,
                          float *O0, float *O1, cr_vDSP_Stride OS,
                          cr_vDSP_Length N) {
    const float step = *Step;
    float r = *Start;

    cr_vDSP_Length idx = 0;
    cr_vDSP_Length rem = N;

    /* Scalar FMA prologue while BOTH O0 and O1 are not 16-byte aligned */
    if (IS == 1 && OS == 1) {
        while (rem > 0 &&
               ((((uintptr_t)(O0 + idx)) & 15u) != 0) &&
               ((((uintptr_t)(O1 + idx)) & 15u) != 0)) {
            O0[idx] = fmaf(I0[idx], r, O0[idx]);
            O1[idx] = fmaf(I1[idx], r, O1[idx]);
            r += step;
            idx++;
            rem--;
        }
    }

    {
        float v0[4] = {
            fmaf(0.0f, step, r),
            fmaf(1.0f, step, r),
            fmaf(2.0f, step, r),
            fmaf(3.0f, step, r)
        };
        const float s4 = 4.0f * step;

        if (IS == 1 && OS == 1 && rem >= 16) {
            float v[4][4];
            const float s16 = 16.0f * step;

            for (int j = 0; j < 4; j++) {
                v[0][j] = v0[j];
            }
            for (int k = 1; k < 4; k++) {
                for (int j = 0; j < 4; j++) {
                    v[k][j] = v[k - 1][j] + s4;
                }
            }

            while (rem >= 16) {
                for (int k = 0; k < 4; k++) {
                    for (int j = 0; j < 4; j++) {
                        cr_vDSP_Length pos = idx + (cr_vDSP_Length)(k * 4 + j);
                        /* Vector loop uses separate mul + add (non-FMA) */
                        O0[pos] = I0[pos] * v[k][j] + O0[pos];
                        O1[pos] = I1[pos] * v[k][j] + O1[pos];
                        v[k][j] += s16;
                    }
                }
                idx += 16;
                rem -= 16;
            }
            for (int j = 0; j < 4; j++) {
                v0[j] = v[0][j];
            }
        }

        while (rem >= 4) {
            for (int j = 0; j < 4; j++) {
                cr_vDSP_Stride i_off = (cr_vDSP_Stride)(idx + (cr_vDSP_Length)j) * IS;
                cr_vDSP_Stride o_off = (cr_vDSP_Stride)(idx + (cr_vDSP_Length)j) * OS;
                if (IS == 1 && OS == 1) {
                    O0[o_off] = I0[i_off] * v0[j] + O0[o_off];
                    O1[o_off] = I1[i_off] * v0[j] + O1[o_off];
                } else {
                    O0[o_off] = fmaf(I0[i_off], v0[j], O0[o_off]);
                    O1[o_off] = fmaf(I1[i_off], v0[j], O1[o_off]);
                }
                v0[j] += s4;
            }
            idx += 4;
            rem -= 4;
        }
        r = v0[0];
    }

    /* Scalar tail uses FMA */
    while (rem > 0) {
        cr_vDSP_Stride i_off = (cr_vDSP_Stride)idx * IS;
        cr_vDSP_Stride o_off = (cr_vDSP_Stride)idx * OS;
        O0[o_off] = fmaf(I0[i_off], r, O0[o_off]);
        O1[o_off] = fmaf(I1[i_off], r, O1[o_off]);
        r += step;
        idx++;
        rem--;
    }
    *Start = r;
}

/* ========================================================================= */
/* 3. Reduction operation                                                    */
/* ========================================================================= */

void cr_vDSP_sve(const float *A, cr_vDSP_Stride IA,
                 float *C, cr_vDSP_Length N) {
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
        cr_vDSP_Length i = 0;
        while (i + 4 <= N) {
            v[0] += A[(cr_vDSP_Stride)(i + 0) * IA];
            v[1] += A[(cr_vDSP_Stride)(i + 1) * IA];
            v[2] += A[(cr_vDSP_Stride)(i + 2) * IA];
            v[3] += A[(cr_vDSP_Stride)(i + 3) * IA];
            i += 4;
        }
        float s = (v[0] + v[1]) + (v[2] + v[3]);
        while (i < N) {
            s += A[(cr_vDSP_Stride)i * IA];
            i++;
        }
        *C = s;
        return;
    }

    float v0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    cr_vDSP_Length i = 0;

    if (N >= 32) {
        float a[16];
        for (int k = 0; k < 16; k++) {
            a[k] = A[k] + A[16 + k];
        }
        i = 32;

        if (N >= 96) {
            float b[16] = {
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
            };
            if (N >= 128) {
                for (int k = 0; k < 16; k++) {
                    a[k] += A[i + k];
                    b[k] += A[i + 16 + k];
                }
                i += 32;
                while (N - i >= 64) {
                    for (int k = 0; k < 16; k++) {
                        a[k] += A[i + k];
                        b[k] += A[i + 16 + k];
                    }
                    i += 32;
                }
            }
            for (int k = 0; k < 16; k++) {
                a[k] += b[k];
            }
        }

        while (N - i >= 32) {
            for (int k = 0; k < 16; k++) {
                a[k] += A[i + k];
            }
            for (int k = 0; k < 16; k++) {
                a[k] += A[i + 16 + k];
            }
            i += 32;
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
            v0[j] = A[j] + A[8 + j];
            v1[j] = A[4 + j] + A[12 + j];
        }
        for (int j = 0; j < 4; j++) {
            v0[j] += v1[j];
        }
        i = 16;
    } else if (N >= 8) {
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] + A[4 + j];
        }
        i = 8;
    } else if (N >= 4) {
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j];
        }
        i = 4;
    }

    while (N - i >= 4) {
        for (int j = 0; j < 4; j++) {
            v0[j] += A[i + j];
        }
        i += 4;
    }
    if (N - i >= 2) {
        v0[0] += A[i];
        v0[1] += A[i + 1];
        v0[2] += 0.0f;
        v0[3] += 0.0f;
        i += 2;
    }
    if (i < N) {
        v0[0] += A[i];
        v0[1] += 0.0f;
        v0[2] += 0.0f;
        v0[3] += 0.0f;
    }

    *C = (v0[0] + v0[1]) + (v0[2] + v0[3]);
}

/* ========================================================================= */
/* 4. Split-complex vector multiply                                          */
/* ========================================================================= */

void cr_vDSP_zvmul(const cr_DSPSplitComplex *A, cr_vDSP_Stride IA,
                   const cr_DSPSplitComplex *B, cr_vDSP_Stride IB,
                   const cr_DSPSplitComplex *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N, int Conjugate) {
    if (Conjugate >= 0) {
        /* C = A * B */
        for (cr_vDSP_Length i = 0; i < N; i++) {
            const cr_vDSP_Stride ia = (cr_vDSP_Stride)i * IA;
            const cr_vDSP_Stride ib = (cr_vDSP_Stride)i * IB;
            const cr_vDSP_Stride ic = (cr_vDSP_Stride)i * IC;
            const float ar = A->realp[ia];
            const float ai = A->imagp[ia];
            const float br = B->realp[ib];
            const float bi = B->imagp[ib];
            C->realp[ic] = fmaf(-ai, bi, ar * br);
            C->imagp[ic] = fmaf(ai, br, ar * bi);
        }
    } else {
        /* C = conj(A) * B */
        for (cr_vDSP_Length i = 0; i < N; i++) {
            const cr_vDSP_Stride ia = (cr_vDSP_Stride)i * IA;
            const cr_vDSP_Stride ib = (cr_vDSP_Stride)i * IB;
            const cr_vDSP_Stride ic = (cr_vDSP_Stride)i * IC;
            const float ar = A->realp[ia];
            const float ai = A->imagp[ia];
            const float br = B->realp[ib];
            const float bi = B->imagp[ib];
            C->realp[ic] = fmaf(ar, br, ai * bi);
            C->imagp[ic] = fmaf(ar, bi, -(ai * br));
        }
    }
}

/* ========================================================================= */
/* 5. Polynomial evaluation                                                  */
/* ========================================================================= */

static inline float cr_vpoly_eval(const float *A, cr_vDSP_Stride IA,
                                  float x, cr_vDSP_Length P) {
    float acc = A[0];
    for (cr_vDSP_Length k = 1; k <= P; k++) {
        acc = fmaf(acc, x, A[(cr_vDSP_Stride)k * IA]);
    }
    return acc;
}

void cr_vDSP_vpoly(const float *A, cr_vDSP_Stride IA,
                   const float *B, cr_vDSP_Stride IB,
                   float *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N, cr_vDSP_Length P) {
    /* On ARM64 macOS Accelerate, unit-stride in-place vDSP_vpoly with P >= 2,
     * N > 4, and (N & 3) != 0 evaluates [0 .. N&~3) in 4-wide vectors and
     * finishes the tail via an overlapping 4-wide load/store at offset N - 4,
     * re-evaluating P(P(x)) on the 4 - (N & 3) overlapped elements.
     * (P == 0 is constant fill, P == 1 dispatches to linear vsmsa without overlap.) */
    if (B == C && IB == 1 && IC == 1 && P >= 2 && N > 4 && (N & 3) != 0) {
        const cr_vDSP_Length n4 = N & ~(cr_vDSP_Length)3;
        for (cr_vDSP_Length i = 0; i < n4; i++) {
            C[i] = cr_vpoly_eval(A, IA, B[i], P);
        }
        for (cr_vDSP_Length i = N - 4; i < N; i++) {
            C[i] = cr_vpoly_eval(A, IA, B[i], P);
        }
        return;
    }
    for (cr_vDSP_Length i = 0; i < N; i++) {
        const float x = B[(cr_vDSP_Stride)i * IB];
        C[(cr_vDSP_Stride)i * IC] = cr_vpoly_eval(A, IA, x, P);
    }
}
