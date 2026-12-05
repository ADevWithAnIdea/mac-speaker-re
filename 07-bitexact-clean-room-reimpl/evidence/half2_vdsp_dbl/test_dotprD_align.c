#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t dbits(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

static double dotprD_unit_pos_same_align(const double *A, const double *B, size_t N) {
    if (N == 0) return 0.0;
    size_t i = 0;
    double acc0[2] = {0.0, 0.0};
    double acc1[2] = {0.0, 0.0};
    if (N >= 8) {
        double w0[2] = {0,0}, w1[2] = {0,0}, w2[2] = {0,0}, w3[2] = {0,0};
        if (N >= 16) {
            double v0[2]={0,0}, v1[2]={0,0}, v2[2]={0,0}, v3[2]={0,0};
            double v4[2]={0,0}, v5[2]={0,0}, v6[2]={0,0}, v7[2]={0,0};
            for (; i + 16 <= N; i += 16) {
                for (int k = 0; k < 2; k++) {
                    v0[k] = fma(A[i +  0 + k], B[i +  0 + k], v0[k]);
                    v1[k] = fma(A[i +  2 + k], B[i +  2 + k], v1[k]);
                    v2[k] = fma(A[i +  4 + k], B[i +  4 + k], v2[k]);
                    v3[k] = fma(A[i +  6 + k], B[i +  6 + k], v3[k]);
                    v4[k] = fma(A[i +  8 + k], B[i +  8 + k], v4[k]);
                    v5[k] = fma(A[i + 10 + k], B[i + 10 + k], v5[k]);
                    v6[k] = fma(A[i + 12 + k], B[i + 12 + k], v6[k]);
                    v7[k] = fma(A[i + 14 + k], B[i + 14 + k], v7[k]);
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
                w0[k] = fma(A[i + 0 + k], B[i + 0 + k], w0[k]);
                w1[k] = fma(A[i + 2 + k], B[i + 2 + k], w1[k]);
                w2[k] = fma(A[i + 4 + k], B[i + 4 + k], w2[k]);
                w3[k] = fma(A[i + 6 + k], B[i + 6 + k], w3[k]);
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
    if (i < N) s = fma(A[i], B[i], s);
    return s;
}

static double cand_dotprD(const double *A, ptrdiff_t IA, const double *B, ptrdiff_t IB, size_t N) {
    if (N == 0) return 0.0;
    if (IA == 1 && IB == 1 && ((((uintptr_t)A ^ (uintptr_t)B) & 15u) == 0)) {
        return dotprD_unit_pos_same_align(A, B, N);
    }
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    size_t i = 0;
    for (; i + 4 <= N; i += 4) {
        for (int k = 0; k < 4; k++) {
            v[k] = fma(A[(ptrdiff_t)(i + (size_t)k) * IA], B[(ptrdiff_t)(i + (size_t)k) * IB], v[k]);
        }
    }
    double s = (v[0] + v[2]) + (v[1] + v[3]);
    for (; i < N; i++) {
        s = fma(A[(ptrdiff_t)i * IA], B[(ptrdiff_t)i * IB], s);
    }
    return s;
}

int main(void) {
    uint64_t rng = 0x123456789abcdefULL;
    __attribute__((aligned(16))) double A[256], B[256];
    int mism[4] = {0, 0, 0, 0};
    for (int N = 0; N <= 140; N++) {
        for (int t = 0; t < 10; t++) {
            for (int k = 0; k < N + 4; k++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                // Wide exponent range to trigger rounding differences easily!
                int exp = ((int)(rng >> 58) & 31) - 16;
                double m = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
                A[k] = ldexp(m, exp);
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                exp = ((int)(rng >> 58) & 31) - 16;
                m = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
                B[k] = ldexp(m, exp);
            }
            for (int oa = 0; oa < 2; oa++) {
                for (int ob = 0; ob < 2; ob++) {
                    double ref = 0;
                    vDSP_dotprD(A + oa, 1, B + ob, 1, &ref, (vDSP_Length)N);
                    double got = cand_dotprD(A + oa, 1, B + ob, 1, (size_t)N);
                    if (dbits(ref) != dbits(got)) {
                        int idx = oa * 2 + ob;
                        if (mism[idx] < 5) printf("MISM oa=%d ob=%d N=%d: ref=0x%016llx got=0x%016llx\n",
                                                  oa, ob, N, (unsigned long long)dbits(ref), (unsigned long long)dbits(got));
                        mism[idx]++;
                    }
                }
            }
        }
    }
    printf("dotprD alignment mismatches: (0,0)=%d (0,1)=%d (1,0)=%d (1,1)=%d\n",
           mism[0], mism[1], mism[2], mism[3]);
    return 0;
}
