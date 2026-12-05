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
    if (IA == 1 && IB == 1) return cand_dotprD_unit_pos(A, B, N);
    double v[4] = {0,0,0,0};
    size_t i = 0;
    for (; i + 4 <= N; i += 4)
        for (int k = 0; k < 4; k++)
            v[k] = fma(A[(ptrdiff_t)(i+(size_t)k)*IA], B[(ptrdiff_t)(i+(size_t)k)*IB], v[k]);
    double s = (v[0] + v[2]) + (v[1] + v[3]);
    for (; i < N; i++) s = fma(A[(ptrdiff_t)i*IA], B[(ptrdiff_t)i*IB], s);
    return s;
}

static inline double tapD(const double *F, ptrdiff_t IF, size_t k) { return F[(ptrdiff_t)k * IF]; }

static double convD_blk1(const double *a, const double *F, ptrdiff_t IF, size_t P) {
    if (P == 1) return a[0] * tapD(F, IF, 0);
    if (P == 2) return fma(a[0], tapD(F, IF, 0), a[1] * tapD(F, IF, 1));
    if (P == 3) return fma(a[2], tapD(F, IF, 2), fma(a[1], tapD(F, IF, 1), a[0] * tapD(F, IF, 0)));
    double v[4] = {0,0,0,0};
    size_t k = 0;
    for (; k + 4 <= P; k += 4)
        for (int j = 0; j < 4; j++)
            v[j] = fma(a[k + (size_t)j], tapD(F, IF, k + (size_t)j), v[j]);
    double s = (v[0] + v[2]) + (v[1] + v[3]);
    for (; k < P; k++) s = fma(a[k], tapD(F, IF, k), s);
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
                for (int j = 0; j < 4; j++) v[j] = fma(a[k + (size_t)j], tapD(F, IF, k + (size_t)j), v[j]);
                k += 4;
            }
        } else {
            for (int j = 0; j < 4; j++) v[j] = a[j] * tapD(F, IF, (size_t)j);
            k = 4;
        }
        while (k < P) { v[0] = fma(a[k], tapD(F, IF, k), v[0]); k++; }
        out[lane] = (v[0] + v[1]) + (v[2] + v[3]);
    }
    C[0] = out[0]; C[1] = out[1];
}

static void convD_blk8(const double *A, const double *F, ptrdiff_t IF, double *C, size_t P) {
    double out[8];
    for (int lane = 0; lane < 8; lane++) {
        const double *a = A + lane;
        double v[4];
        for (int j = 0; j < 4; j++) v[j] = a[j] * tapD(F, IF, (size_t)j);
        size_t k = 4;
        for (; k + 4 <= P; k += 4)
            for (int j = 0; j < 4; j++)
                v[j] = fma(a[k + (size_t)j], tapD(F, IF, k + (size_t)j), v[j]);
        double s = (v[0] + v[1]) + (v[2] + v[3]);
        for (; k < P; k++) s = fma(a[k], tapD(F, IF, k), s);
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
    if (P == 2) {
        for (size_t n = 0; n < N; n++) {
            const double *a = A + (ptrdiff_t)n * IA;
            C[(ptrdiff_t)n * IC] = fma(a[0], F[0], a[IA] * F[IF]);
        }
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
    uint64_t rng = 0xabcdef9876543210ULL;
    double *A = malloc(4096 * sizeof(double));
    double *F = malloc(1024 * sizeof(double));
    double *Cref = malloc(4096 * sizeof(double));
    double *Cgot = malloc(4096 * sizeof(double));
    for (int i = 0; i < 4096; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        A[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
    }
    for (int i = 0; i < 1024; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        F[i] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
    }

    // 1. Check P=3 with (1, 1, -1) across 100 trials (does it use dotprD(1,1) or 0->1->2?)
    {
        int m_dot = 0, m_seq = 0;
        for (int t = 0; t < 100; t++) {
            double a[16], f[4], cr[16];
            for (int k = 0; k < 16; k++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                a[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
            }
            for (int k = 0; k < 4; k++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                f[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53) - 0.5;
            }
            vDSP_convD(a, 1, f, 1, cr + 10, -1, 8, 3);
            for (int n = 0; n < 8; n++) {
                double ref = cr[10 - n];
                double d = cand_dotprD(a + n, 1, f, 1, 3);
                double s = fma(a[n+2], f[2], fma(a[n+1], f[1], a[n]*f[0]));
                if (dbits(ref) != dbits(d)) m_dot++;
                if (dbits(ref) != dbits(s)) m_seq++;
            }
        }
        printf("P=3 (1,1,-1) 800 outputs: dotprD_mism=%d seq_mism=%d\n", m_dot, m_seq);
    }

    // 2. Check large N (up to 1024) and large P (up to 128)
    int large_mism = 0;
    int Ns[] = {1, 2, 7, 8, 9, 15, 16, 17, 32, 64, 128, 256, 513, 1024};
    int Ps[] = {1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 48, 49, 50, 64, 65, 96, 128};
    for (int ni = 0; ni < 14; ni++) {
        for (int pi = 0; pi < 17; pi++) {
            int N = Ns[ni], P = Ps[pi];
            vDSP_convD(A, 1, F, 1, Cref, 1, (vDSP_Length)N, (vDSP_Length)P);
            cand_convD(A, 1, F, 1, Cgot, 1, (size_t)N, (size_t)P);
            for (int n = 0; n < N; n++) {
                if (dbits(Cref[n]) != dbits(Cgot[n])) {
                    if (large_mism < 15) printf("LARGE MISM N=%d P=%d lane=%d\n", N, P, n);
                    large_mism++;
                    break;
                }
            }
            // Also IF = -1
            vDSP_convD(A, 1, F + P - 1, -1, Cref, 1, (vDSP_Length)N, (vDSP_Length)P);
            cand_convD(A, 1, F + P - 1, -1, Cgot, 1, (size_t)N, (size_t)P);
            for (int n = 0; n < N; n++) {
                if (dbits(Cref[n]) != dbits(Cgot[n])) {
                    if (large_mism < 15) printf("LARGE MISM(IF=-1) N=%d P=%d lane=%d\n", N, P, n);
                    large_mism++;
                    break;
                }
            }
        }
    }
    printf("Large N/P mismatches: %d\n", large_mism);

    // 3. Signed-zero (-0.0) checks across all blocks!
    int sz_mism = 0;
    double Az[128], Fz[64];
    for (int i = 0; i < 128; i++) Az[i] = -0.0;
    for (int i = 0; i < 64; i++) Fz[i] = 1.0; // (-0.0) * 1.0 = -0.0!
    for (int P = 0; P <= 20; P++) {
        for (int N = 1; N <= 17; N++) {
            vDSP_convD(Az, 1, Fz, 1, Cref, 1, (vDSP_Length)N, (vDSP_Length)P);
            cand_convD(Az, 1, Fz, 1, Cgot, 1, (size_t)N, (size_t)P);
            for (int n = 0; n < N; n++) {
                if (dbits(Cref[n]) != dbits(Cgot[n])) {
                    if (sz_mism < 20) printf("SZ MISM (1,1,1) N=%d P=%d lane=%d: ref=0x%016llx got=0x%016llx\n",
                                             N, P, n, (unsigned long long)dbits(Cref[n]), (unsigned long long)dbits(Cgot[n]));
                    sz_mism++;
                    break;
                }
            }
            // Also check dotprD(1,1) and dotprD(2,2) with -0.0
            double dref = 0, dgot = 0;
            vDSP_dotprD(Az, 1, Fz, 1, &dref, (vDSP_Length)P);
            dgot = cand_dotprD(Az, 1, Fz, 1, (size_t)P);
            if (N == 1 && dbits(dref) != dbits(dgot)) {
                printf("SZ MISM dotprD(1,1) P=%d: ref=0x%016llx got=0x%016llx\n",
                       P, (unsigned long long)dbits(dref), (unsigned long long)dbits(dgot));
                sz_mism++;
            }
            vDSP_dotprD(Az, 2, Fz, 2, &dref, (vDSP_Length)P);
            dgot = cand_dotprD(Az, 2, Fz, 2, (size_t)P);
            if (N == 1 && dbits(dref) != dbits(dgot)) {
                printf("SZ MISM dotprD(2,2) P=%d: ref=0x%016llx got=0x%016llx\n",
                       P, (unsigned long long)dbits(dref), (unsigned long long)dbits(dgot));
                sz_mism++;
            }
        }
    }
    printf("Signed-zero mismatches: %d\n", sz_mism);

    free(A); free(F); free(Cref); free(Cgot);
    return 0;
}
