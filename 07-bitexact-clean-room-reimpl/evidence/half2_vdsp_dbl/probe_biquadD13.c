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
    double c[5] = { 1.0, 0.0, 0.0, -0.7123456789012345, 0.3456789012345678 };
    double X[4] = { 0.5678901234567890, -0.1234567890123456, 0.2345678901234567, -0.3456789012345678 };
    double y2 = 0.8765432109876543, y1 = -0.6543210987654321;
    double D[4] = { 0, 0, y2, y1 };
    double Y[4] = {0};
    vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
    vDSP_biquadD(st, D, X, 1, Y, 1, 4);

    // Check if Y[0] changes when X[1..3] are zeroed!
    double X0only[4] = { X[0], 0, 0, 0 };
    double D0[4] = { 0, 0, y2, y1 }, Y0only[4] = {0};
    vDSP_biquadD(st, D0, X0only, 1, Y0only, 1, 4);

    printf("Y[0] full   = 0x%016llx\n", (unsigned long long)dbits(Y[0]));
    printf("Y[0] X0only = 0x%016llx\n", (unsigned long long)dbits(Y0only[0]));

    double x0 = X[0], m1 = -c[3], m2 = -c[4];
    printf("  fma(m2, y2, x0) + m1*y1      = 0x%016llx\n", (unsigned long long)dbits(fma(m2, y2, x0) + m1*y1));
    printf("  fma(m1, y1, fma(m2, y2, x0)) = 0x%016llx\n", (unsigned long long)dbits(fma(m1, y1, fma(m2, y2, x0))));
    printf("  (x0 + m2*y2) + m1*y1         = 0x%016llx\n", (unsigned long long)dbits((x0 + m2*y2) + m1*y1));
    printf("  fma(m2, y2, x0 + m1*y1)      = 0x%016llx\n", (unsigned long long)dbits(fma(m2, y2, x0 + m1*y1)));
    printf("  fma(m2, y2, fma(m1, y1, x0)) = 0x%016llx\n", (unsigned long long)dbits(fma(m2, y2, fma(m1, y1, x0))));
    printf("  x0 + fma(m2, y2, m1*y1)      = 0x%016llx\n", (unsigned long long)dbits(x0 + fma(m2, y2, m1*y1)));
    printf("  x0 + fma(m1, y1, m2*y2)      = 0x%016llx\n", (unsigned long long)dbits(x0 + fma(m1, y1, m2*y2)));
    printf("  x0 + (m1*y1 + m2*y2)         = 0x%016llx\n", (unsigned long long)dbits(x0 + (m1*y1 + m2*y2)));

    // Wait: test ALL 2-term combinations (x0=0, y1=0, y2=0)!
    double Da[4] = {0,0,y2,0}, Ya[4]; vDSP_biquadD(st, Da, X0only, 1, Ya, 1, 4);
    double Db[4] = {0,0,0,y1}, Yb[4]; vDSP_biquadD(st, Db, X0only, 1, Yb, 1, 4);
    double Dc[4] = {0,0,y2,y1}, Xz[4]={0}, Yc[4]; vDSP_biquadD(st, Dc, Xz, 1, Yc, 1, 4);
    printf("\n2-term checks:\n");
    printf("  x0+m2*y2: ref=0x%016llx fma=0x%016llx add=0x%016llx\n",
           (unsigned long long)dbits(Ya[0]), (unsigned long long)dbits(fma(m2, y2, x0)), (unsigned long long)dbits(x0 + m2*y2));
    printf("  x0+m1*y1: ref=0x%016llx fma=0x%016llx add=0x%016llx\n",
           (unsigned long long)dbits(Yb[0]), (unsigned long long)dbits(fma(m1, y1, x0)), (unsigned long long)dbits(x0 + m1*y1));
    printf("  m1*y1+m2*y2: ref=0x%016llx fma(m2,y2,m1*y1)=0x%016llx fma(m1,y1,m2*y2)=0x%016llx add=0x%016llx\n",
           (unsigned long long)dbits(Yc[0]), (unsigned long long)dbits(fma(m2, y2, m1*y1)),
           (unsigned long long)dbits(fma(m1, y1, m2*y2)), (unsigned long long)dbits(m1*y1 + m2*y2));

    // Also test across 1000 random trials for 2-term cases!
    uint64_t rng = 0x9999999999ULL;
    int m_a_fma=0, m_a_add=0, m_b_fma=0, m_b_add=0, m_c_f1=0, m_c_f2=0, m_c_add=0;
    for (int t = 0; t < 1000; t++) {
        double cc[5] = {1, 0, 0, 0, 0};
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; cc[3] = (double)(int64_t)(rng>>11)*ldexp(1.0,-52);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; cc[4] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; double tx = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; double ty2 = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; double ty1 = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cc, 1);
        double xx[4]={tx,0,0,0}, xz[4]={0}, yy[4];
        double da[4]={0,0,ty2,0}; vDSP_biquadD(s, da, xx, 1, yy, 1, 4);
        if (dbits(yy[0]) != dbits(fma(-cc[4], ty2, tx))) m_a_fma++;
        if (dbits(yy[0]) != dbits(tx + (-cc[4])*ty2)) m_a_add++;
        double db[4]={0,0,0,ty1}; vDSP_biquadD(s, db, xx, 1, yy, 1, 4);
        if (dbits(yy[0]) != dbits(fma(-cc[3], ty1, tx))) m_b_fma++;
        if (dbits(yy[0]) != dbits(tx + (-cc[3])*ty1)) m_b_add++;
        double dc[4]={0,0,ty2,ty1}; vDSP_biquadD(s, dc, xz, 1, yy, 1, 4);
        if (dbits(yy[0]) != dbits(fma(-cc[4], ty2, (-cc[3])*ty1))) m_c_f1++;
        if (dbits(yy[0]) != dbits(fma(-cc[3], ty1, (-cc[4])*ty2))) m_c_f2++;
        if (dbits(yy[0]) != dbits((-cc[3])*ty1 + (-cc[4])*ty2)) m_c_add++;
        vDSP_biquad_DestroySetupD(s);
    }
    printf("1000 trials:\n");
    printf("  x0+m2*y2: fma_mism=%d add_mism=%d\n", m_a_fma, m_a_add);
    printf("  x0+m1*y1: fma_mism=%d add_mism=%d\n", m_b_fma, m_b_add);
    printf("  m1*y1+m2*y2: fma(m2,y2,m1*y1)=%d fma(m1,y1,m2*y2)=%d add=%d\n", m_c_f1, m_c_f2, m_c_add);

    vDSP_biquad_DestroySetupD(st);
    return 0;
}
