/*
 * Clean-room, portable, zero-Accelerate-dependency C implementation of macOS
 * vDSP vector/ramp/reduction/complex/polynomial primitives, bit-exact (0 ULP,
 * memcmp == 0) against native macOS arm64 Accelerate.framework.
 */

#ifndef CR_VDSP_VEC_H
#define CR_VDSP_VEC_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef ptrdiff_t cr_vDSP_Stride;
typedef size_t    cr_vDSP_Length;

typedef struct cr_DSPSplitComplex {
    float *realp;
    float *imagp;
} cr_DSPSplitComplex;

/* Elementwise vector operations */
void cr_vDSP_vsmul(const float *A, cr_vDSP_Stride IA,
                   const float *B,
                   float *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N);

void cr_vDSP_vadd(const float *A, cr_vDSP_Stride IA,
                  const float *B, cr_vDSP_Stride IB,
                  float *C, cr_vDSP_Stride IC,
                  cr_vDSP_Length N);

void cr_vDSP_vneg(const float *A, cr_vDSP_Stride IA,
                  float *C, cr_vDSP_Stride IC,
                  cr_vDSP_Length N);

void cr_vDSP_vsadd(const float *A, cr_vDSP_Stride IA,
                   const float *B,
                   float *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N);

void cr_vDSP_vsdiv(const float *A, cr_vDSP_Stride IA,
                   const float *B,
                   float *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N);

void cr_vDSP_vmul(const float *A, cr_vDSP_Stride IA,
                  const float *B, cr_vDSP_Stride IB,
                  float *C, cr_vDSP_Stride IC,
                  cr_vDSP_Length N);

/* Linear ramp and crossfade operations */
void cr_vDSP_vgen(const float *A, const float *B,
                  float *C, cr_vDSP_Stride IC,
                  cr_vDSP_Length N);

void cr_vDSP_vrampmul2(const float *I0, const float *I1, cr_vDSP_Stride IS,
                       float *Start, const float *Step,
                       float *O0, float *O1, cr_vDSP_Stride OS,
                       cr_vDSP_Length N);

void cr_vDSP_vrampmuladd2(const float *I0, const float *I1, cr_vDSP_Stride IS,
                          float *Start, const float *Step,
                          float *O0, float *O1, cr_vDSP_Stride OS,
                          cr_vDSP_Length N);

/* Reduction operation */
void cr_vDSP_sve(const float *A, cr_vDSP_Stride IA,
                 float *C, cr_vDSP_Length N);

/* Split-complex vector multiply */
void cr_vDSP_zvmul(const cr_DSPSplitComplex *A, cr_vDSP_Stride IA,
                   const cr_DSPSplitComplex *B, cr_vDSP_Stride IB,
                   const cr_DSPSplitComplex *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N, int Conjugate);

/* Polynomial evaluation (Horner's method with FMA) */
void cr_vDSP_vpoly(const float *A, cr_vDSP_Stride IA,
                   const float *B, cr_vDSP_Stride IB,
                   float *C, cr_vDSP_Stride IC,
                   cr_vDSP_Length N, cr_vDSP_Length P);

#ifdef __cplusplus
}
#endif

#endif /* CR_VDSP_VEC_H */
