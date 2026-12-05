#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint64_t dbits(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

int main(void) {
    uint64_t rng = 0x123456789abcdefULL;
    double A[64], B[64];
    for (int i = 0; i < 64; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        A[i] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53) - 0.5;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        B[i] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53) - 0.5;
    }

    int Ns[] = {2, 3, 4, 5, 8, 9, 16, 17, 25, 32, 33};
    for (int ni = 0; ni < 11; ni++) {
        int N = Ns[ni];
        printf("N=%2d: ", N);
        uint64_t base_val = 0;
        for (int oa = 0; oa < 2; oa++) {
            for (int ob = 0; ob < 2; ob++) {
                __attribute__((aligned(16))) double Ab[64], Bb[64];
                memcpy(Ab + oa, A, (size_t)N * sizeof(double));
                memcpy(Bb + ob, B, (size_t)N * sizeof(double));
                double out = 0;
                vDSP_dotprD(Ab + oa, 1, Bb + ob, 1, &out, (vDSP_Length)N);
                if (oa == 0 && ob == 0) base_val = dbits(out);
                printf("(%d,%d):%s ", oa, ob, dbits(out) == base_val ? "EQ" : "DIFF");
            }
        }
        printf("\n");
    }

    // For N=3 with (oa=1, ob=0), (oa=0, ob=1), (oa=1, ob=1): check which formula matches!
    for (int oa = 0; oa < 2; oa++) {
        for (int ob = 0; ob < 2; ob++) {
            int m_add01_2 = 0, m_add12_0 = 0, m_012 = 0, m_120 = 0, m_add02_1 = 0, m_0_12 = 0;
            for (int t = 0; t < 200; t++) {
                __attribute__((aligned(16))) double Ab[8], Bb[8];
                double a[3], b[3];
                for (int k = 0; k < 3; k++) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    a[k] = Ab[oa + k] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53) - 0.5;
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    b[k] = Bb[ob + k] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53) - 0.5;
                }
                double ref = 0;
                vDSP_dotprD(Ab + oa, 1, Bb + ob, 1, &ref, 3);
                if (dbits(ref) != dbits(fma(a[2], b[2], a[0]*b[0] + a[1]*b[1]))) m_add01_2++;
                if (dbits(ref) != dbits(fma(a[0], b[0], a[1]*b[1] + a[2]*b[2]))) m_add12_0++;
                if (dbits(ref) != dbits(fma(a[2], b[2], fma(a[1], b[1], a[0]*b[0])))) m_012++;
                if (dbits(ref) != dbits(fma(a[0], b[0], fma(a[2], b[2], a[1]*b[1])))) m_120++;
                if (dbits(ref) != dbits(fma(a[1], b[1], a[0]*b[0] + a[2]*b[2]))) m_add02_1++;
                if (dbits(ref) != dbits(a[0]*b[0] + (a[1]*b[1] + a[2]*b[2]))) m_0_12++;
                // Check: scalar prologue for element 0, then 2-lane vector (1, 2):
                // acc0[0] = fma(a[1], b[1], a[0]*b[0])? OR s = a[0]*b[0]; v0 = a[1]*b[1]; v1 = a[2]*b[2]; s + (v0+v1)?
            }
            printf("N=3 (oa=%d,ob=%d): add01_2=%d add12_0=%d 012=%d 120=%d add02_1=%d 0_12=%d\n",
                   oa, ob, m_add01_2, m_add12_0, m_012, m_120, m_add02_1, m_0_12);
        }
    }

    // Also check N=17 alignment prologue on (oa=1, ob=0) vs (oa=0, ob=1) vs (oa=1, ob=1)!
    // Specifically: does vDSP_dotprD(1,1) do a 1-element prologue when (uintptr_t)A & 15 != 0,
    // OR when (uintptr_t)B & 15 != 0, OR when BOTH?
    // Test FMA edges at N=17 for (oa=1, ob=0) and (oa=0, ob=1)!
    double fa = 1.0 + ldexp(1.0, -27);
    double fb = 1.0 + ldexp(1.0, -26);
    double tiny = ldexp(1.0, -55);
    uint64_t rf = dbits(fma(fa, fb, tiny));
    for (int oa = 0; oa < 2; oa++) {
        for (int ob = 0; ob < 2; ob++) {
            printf("N=17 (oa=%d,ob=%d) FMA edges into 16 (and 0->*): ", oa, ob);
            for (int i = 0; i < 17; i++) {
                for (int j = 0; j < 17; j++) {
                    if (i == j) continue;
                    __attribute__((aligned(16))) double Ab[32]={0}, Bb[32]={0};
                    Ab[oa + i] = 1.0; Bb[ob + i] = tiny;
                    Ab[oa + j] = fa;  Bb[ob + j] = fb;
                    double out = 0;
                    vDSP_dotprD(Ab + oa, 1, Bb + ob, 1, &out, 17);
                    if (dbits(out) == rf && (i == 0 || j == 16 || j == 1 || j == 2))
                        printf("(%d->%d) ", i, j);
                }
            }
            printf("\n");
        }
    }

    return 0;
}
