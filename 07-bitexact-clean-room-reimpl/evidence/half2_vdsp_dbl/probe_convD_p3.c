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

int main(void) {
    // Probe exact FMA DAG for P=3 on (1,1,1), (1,1,-1), (1,-1,-1), (2,1,1), (1,1,2), (-1,1,1)
    int combos[][3] = {{1,1,1}, {1,-1,1}, {1,1,-1}, {1,-1,-1}, {-1,1,1}, {2,1,1}, {1,1,2}, {2,-2,3}};
    double fa = 1.0 + ldexp(1.0, -27);
    double fb = 1.0 + ldexp(1.0, -26);
    double tiny = ldexp(1.0, -55);
    uint64_t rf = dbits(fma(fa, fb, tiny));

    for (int ci = 0; ci < 8; ci++) {
        int IA = combos[ci][0], IF = combos[ci][1], IC = combos[ci][2];
        printf("P=3 (%2d,%2d,%2d) FMA pairs: ", IA, IF, IC);
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                if (i == j) continue;
                double Ab[64]={0}, Fb[64]={0}, Cb[64]={0};
                double *Ap = (IA > 0) ? Ab : (Ab + 32);
                double *Fp = (IF > 0) ? Fb : (Fb + 32);
                double *Cp = (IC > 0) ? Cb : (Cb + 32);
                Ap[i * IA] = 1.0; Fp[i * IF] = tiny;
                Ap[j * IA] = fa;  Fp[j * IF] = fb;
                vDSP_convD(Ap, IA, Fp, IF, Cp, IC, 1, 3);
                if (dbits(Cp[0]) == rf) printf("(%d->%d) ", i, j);
            }
        }
        // Also test N=8 lane 0 and lane 7!
        printf(" | N=8 lane0: ");
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                if (i == j) continue;
                double Ab[128]={0}, Fb[64]={0}, Cb[128]={0};
                double *Ap = (IA > 0) ? Ab : (Ab + 64);
                double *Fp = (IF > 0) ? Fb : (Fb + 32);
                double *Cp = (IC > 0) ? Cb : (Cb + 64);
                Ap[i * IA] = 1.0; Fp[i * IF] = tiny;
                Ap[j * IA] = fa;  Fp[j * IF] = fb;
                vDSP_convD(Ap, IA, Fp, IF, Cp, IC, 8, 3);
                if (dbits(Cp[0]) == rf) printf("(%d->%d) ", i, j);
            }
        }
        printf("\n");
    }

    // Also test P=3 with (1,1,-1) N=8 lane 0..7 against dotprD(1,1) and all 6 sequential orders!
    uint64_t rng = 0x123456789abcdefULL;
    int m_dot = 0, m_012 = 0, m_210 = 0, m_102 = 0, m_021 = 0, m_120 = 0, m_201 = 0, m_add01_2 = 0;
    for (int t = 0; t < 200; t++) {
        double a[16], f[4], cr[16];
        for (int k = 0; k < 16; k++) { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; a[k] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53)-0.5; }
        for (int k = 0; k < 4; k++) { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; f[k] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53)-0.5; }
        vDSP_convD(a, 1, f, 1, cr + 10, -1, 8, 3);
        for (int n = 0; n < 8; n++) {
            double ref = cr[10 - n];
            double d = 0; vDSP_dotprD(a + n, 1, f, 1, &d, 3);
            if (dbits(ref) != dbits(d)) m_dot++;
            if (dbits(ref) != dbits(fma(a[n+2], f[2], fma(a[n+1], f[1], a[n]*f[0])))) m_012++;
            if (dbits(ref) != dbits(fma(a[n],   f[0], fma(a[n+1], f[1], a[n+2]*f[2])))) m_210++;
            if (dbits(ref) != dbits(fma(a[n+2], f[2], fma(a[n],   f[0], a[n+1]*f[1])))) m_102++;
            if (dbits(ref) != dbits(fma(a[n+1], f[1], fma(a[n+2], f[2], a[n]*f[0])))) m_021++;
            if (dbits(ref) != dbits(fma(a[n],   f[0], fma(a[n+2], f[2], a[n+1]*f[1])))) m_120++;
            if (dbits(ref) != dbits(fma(a[n+1], f[1], fma(a[n],   f[0], a[n+2]*f[2])))) m_201++;
            if (dbits(ref) != dbits(fma(a[n+2], f[2], a[n]*f[0] + a[n+1]*f[1]))) m_add01_2++;
        }
    }
    printf("P=3 (1,1,-1) 1600 outputs: dotprD=%d 012=%d 210=%d 102=%d 021=%d 120=%d 201=%d add01_2=%d\n",
           m_dot, m_012, m_210, m_102, m_021, m_120, m_201, m_add01_2);
    return 0;
}
