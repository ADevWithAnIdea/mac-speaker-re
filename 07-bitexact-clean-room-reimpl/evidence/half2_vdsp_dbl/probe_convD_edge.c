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

static double cand_dotprD_unit_pos(const double *A, const double *B, size_t N) {
    if (N == 0) return 0.0;
    size_t i = 0;
    double acc0[2] = {0.0, 0.0};
    double acc1[2] = {0.0, 0.0};

    if (N >= 8) {
        double w0[2] = {0.0, 0.0};
        double w1[2] = {0.0, 0.0};
        double w2[2] = {0.0, 0.0};
        double w3[2] = {0.0, 0.0};

        if (N >= 16) {
            double v0[2] = {0.0, 0.0}, v1[2] = {0.0, 0.0};
            double v2[2] = {0.0, 0.0}, v3[2] = {0.0, 0.0};
            double v4[2] = {0.0, 0.0}, v5[2] = {0.0, 0.0};
            double v6[2] = {0.0, 0.0}, v7[2] = {0.0, 0.0};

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
    double v0 = acc0[0] + acc1[0];
    double v1 = acc0[1] + acc1[1];
    double s = v0 + v1;
    if (i < N) {
        s = fma(A[i], B[i], s);
    }
    return s;
}

static double cand_dotprD(const double *A, ptrdiff_t IA, const double *B, ptrdiff_t IB, size_t N) {
    if (N == 0) return 0.0;
    if (IA == 1 && IB == 1) {
        return cand_dotprD_unit_pos(A, B, N);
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

static inline double tapD(const double *F, ptrdiff_t IF, size_t k) {
    return F[(ptrdiff_t)k * IF];
}

static double convD_blk1(const double *a, const double *F, ptrdiff_t IF, size_t P) {
    if (P == 1) return a[0] * tapD(F, IF, 0);
    if (P == 2) return fma(a[0], tapD(F, IF, 0), a[1] * tapD(F, IF, 1));
    if (P == 3) return fma(a[2], tapD(F, IF, 2), fma(a[1], tapD(F, IF, 1), a[0] * tapD(F, IF, 0)));
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    size_t k = 0;
    for (; k + 4 <= P; k += 4) {
        for (int j = 0; j < 4; j++) {
            v[j] = fma(a[k + (size_t)j], tapD(F, IF, k + (size_t)j), v[j]);
        }
    }
    double s = (v[0] + v[2]) + (v[1] + v[3]);
    for (; k < P; k++) {
        s = fma(a[k], tapD(F, IF, k), s);
    }
    return s;
}

static void convD_blk2(const double *A, const double *F, ptrdiff_t IF, double *C, size_t P) {
    double out[2];
    for (int lane = 0; lane < 2; lane++) {
        const double *a = A + lane;
        double v[4];
        size_t k = 0;
        if (P >= 8) {
            double acc0[4], acc1[4];
            for (int j = 0; j < 4; j++) {
                acc0[j] = a[j]     * tapD(F, IF, (size_t)j);
                acc1[j] = a[4 + j] * tapD(F, IF, (size_t)(4 + j));
            }
            k = 8;
            for (; k + 8 <= P; k += 8) {
                for (int j = 0; j < 4; j++) {
                    acc0[j] = fma(a[k +     (size_t)j], tapD(F, IF, k +     (size_t)j), acc0[j]);
                    acc1[j] = fma(a[k + 4 + (size_t)j], tapD(F, IF, k + 4 + (size_t)j), acc1[j]);
                }
            }
            for (int j = 0; j < 4; j++) v[j] = acc0[j] + acc1[j];
            if (k + 4 <= P) {
                for (int j = 0; j < 4; j++) {
                    v[j] = fma(a[k + (size_t)j], tapD(F, IF, k + (size_t)j), v[j]);
                }
                k += 4;
            }
        } else {
            for (int j = 0; j < 4; j++) v[j] = a[j] * tapD(F, IF, (size_t)j);
            k = 4;
        }
        while (k < P) {
            v[0] = fma(a[k], tapD(F, IF, k), v[0]);
            k++;
        }
        out[lane] = (v[0] + v[1]) + (v[2] + v[3]);
    }
    C[0] = out[0];
    C[1] = out[1];
}

static void convD_blk8(const double *A, const double *F, ptrdiff_t IF, double *C, size_t P) {
    double out[8];
    for (int lane = 0; lane < 8; lane++) {
        const double *a = A + lane;
        double v[4];
        for (int j = 0; j < 4; j++) v[j] = a[j] * tapD(F, IF, (size_t)j);
        size_t k = 4;
        for (; k + 4 <= P; k += 4) {
            for (int j = 0; j < 4; j++) {
                v[j] = fma(a[k + (size_t)j], tapD(F, IF, k + (size_t)j), v[j]);
            }
        }
        double s = (v[0] + v[1]) + (v[2] + v[3]);
        for (; k < P; k++) {
            s = fma(a[k], tapD(F, IF, k), s);
        }
        out[lane] = s;
    }
    for (int lane = 0; lane < 8; lane++) C[lane] = out[lane];
}

static void cand_convD(const double *A, ptrdiff_t IA, const double *F, ptrdiff_t IF,
                       double *C, ptrdiff_t IC, size_t N, size_t P) {
    if (N == 0) return;
    if (P == 0) {
        for (size_t n = 0; n < N; n++) C[(ptrdiff_t)n * IC] = 0.0;
        return;
    }
    if (IA == 1 && (IF == 1 || IF == -1) && IC == 1) {
        if (P < 4) {
            for (size_t n = 0; n < N; n++) C[n] = convD_blk1(A + n, F, IF, P);
            return;
        }
        size_t n = 0;
        for (; n + 8 <= N; n += 8) convD_blk8(A + n, F, IF, C + n, P);
        for (; n + 2 <= N; n += 2) convD_blk2(A + n, F, IF, C + n, P);
        if (n < N) C[n] = convD_blk1(A + n, F, IF, P);
        return;
    }
    for (size_t n = 0; n < N; n++) {
        C[(ptrdiff_t)n * IC] = cand_dotprD(A + (ptrdiff_t)n * IA, IA, F, IF, P);
    }
}

int main(void) {
    uint64_t rng = 0x123456789abcdef0ULL;
    double *A = malloc(4096 * sizeof(double));
    double *F = malloc(1024 * sizeof(double));
    double *Cref = malloc(4096 * sizeof(double));
    double *Cgot = malloc(4096 * sizeof(double));

    // 1. Test cand_dotprD for N=0..256 across all stride combos
    int dot_mism = 0;
    int dstrides[][2] = {{1,1}, {-1,-1}, {1,-1}, {-1,1}, {2,1}, {1,2}, {2,2}, {3,-2}};
    for (int si = 0; si < 8; si++) {
        int IA = dstrides[si][0], IB = dstrides[si][1];
        for (int N = 0; N <= 140; N++) {
            for (int k = 0; k < 1024; k++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                A[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                F[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
            }
            const double *Ap = (IA > 0) ? A : (A + 900);
            const double *Fp = (IB > 0) ? F : (F + 900);
            double ref = 0;
            vDSP_dotprD(Ap, IA, Fp, IB, &ref, (vDSP_Length)N);
            double got = cand_dotprD(Ap, IA, Fp, IB, (size_t)N);
            if (dbits(ref) != dbits(got)) {
                if (dot_mism < 15) printf("DOTPR MISM IA=%d IB=%d N=%d: ref=0x%016llx got=0x%016llx\n",
                                          IA, IB, N, (unsigned long long)dbits(ref), (unsigned long long)dbits(got));
                dot_mism++;
            }
        }
    }
    printf("dotprD mismatches (8 strides, N=0..140): %d\n", dot_mism);

    // 2. Test cand_convD for N=0..65, P=0..65 on fast path (IF=+1 and IF=-1) and strided!
    int conv_mism = 0;
    int cstrides[][3] = {{1,1,1}, {1,-1,1}, {-1,1,1}, {1,1,-1}, {2,1,1}, {1,2,1}, {1,1,2}, {2,-2,3}};
    for (int si = 0; si < 8; si++) {
        int IA = cstrides[si][0], IF = cstrides[si][1], IC = cstrides[si][2];
        int maxN = (si < 2) ? 65 : 20;
        int maxP = (si < 2) ? 65 : 35;
        for (int P = 0; P <= maxP; P++) {
            for (int N = 0; N <= maxN; N++) {
                if (si < 2 && P > 20 && N > 20 && (P != 49) && (N % 5 != 0 || P % 5 != 0)) continue;
                for (int k = 0; k < 512; k++) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    A[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
                }
                for (int k = 0; k < 256; k++) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    F[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
                }
                const double *Ap = (IA > 0) ? A : (A + 400);
                const double *Fp = (IF > 0) ? F : (F + 200);
                double *Cp_ref = (IC > 0) ? Cref : (Cref + 400);
                double *Cp_got = (IC > 0) ? Cgot : (Cgot + 400);
                vDSP_convD(Ap, IA, Fp, IF, Cp_ref, IC, (vDSP_Length)N, (vDSP_Length)P);
                cand_convD(Ap, IA, Fp, IF, Cp_got, IC, (size_t)N, (size_t)P);
                for (int n = 0; n < N; n++) {
                    if (dbits(Cp_ref[(ptrdiff_t)n*IC]) != dbits(Cp_got[(ptrdiff_t)n*IC])) {
                        if (conv_mism < 20) printf("CONV MISM IA=%d IF=%d IC=%d N=%d P=%d lane=%d: ref=0x%016llx got=0x%016llx\n",
                                                   IA, IF, IC, N, P, n,
                                                   (unsigned long long)dbits(Cp_ref[(ptrdiff_t)n*IC]),
                                                   (unsigned long long)dbits(Cp_got[(ptrdiff_t)n*IC]));
                        conv_mism++;
                        break;
                    }
                }
            }
        }
    }
    printf("convD mismatches: %d\n", conv_mism);

    free(A); free(F); free(Cref); free(Cgot);
    return 0;
}
