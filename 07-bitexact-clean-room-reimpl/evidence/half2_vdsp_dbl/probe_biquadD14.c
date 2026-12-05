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
    uint64_t rng = 0x9999999999ULL;
    for (int t = 0; t < 20; t++) {
        double cc[5] = {1, 0, 0, 0, 0};
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; cc[3] = (double)(int64_t)(rng>>11)*ldexp(1.0,-52);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; cc[4] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; double tx = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; double ty2 = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; double ty1 = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cc, 1);
        double xx[4]={tx,0,0,0}, yy[4], d[4]={0,0,ty2,ty1};
        vDSP_biquadD(s, d, xx, 1, yy, 1, 4);
        double m1 = -cc[3], m2 = -cc[4];
        double cand = fma(m2, ty2, tx) + m1 * ty1;
        if (dbits(yy[0]) != dbits(cand)) {
            printf("MISM t=%d:\n", t);
            printf("  a1=%.17g a2=%.17g x0=%.17g y2=%.17g y1=%.17g\n", cc[3], cc[4], tx, ty2, ty1);
            printf("  ref  = 0x%016llx\n", (unsigned long long)dbits(yy[0]));
            printf("  cand = 0x%016llx\n", (unsigned long long)dbits(cand));
            printf("  fma(m2,y2,tx+m1*y1)   = 0x%016llx\n", (unsigned long long)dbits(fma(m2, ty2, tx + m1*ty1)));
            printf("  fma(m1,y1,fma(m2,y2,tx))=0x%016llx\n", (unsigned long long)dbits(fma(m1, ty1, fma(m2, ty2, tx))));
            printf("  (tx+m2*y2)+m1*y1      = 0x%016llx\n", (unsigned long long)dbits((tx + m2*ty2) + m1*ty1));
            printf("  tx+(m1*y1+m2*y2)      = 0x%016llx\n", (unsigned long long)dbits(tx + (m1*ty1 + m2*ty2)));
            printf("  tx+fma(m2,y2,m1*y1)   = 0x%016llx\n", (unsigned long long)dbits(tx + fma(m2, ty2, m1*ty1)));
            printf("  tx+fma(m1,y1,m2*y2)   = 0x%016llx\n", (unsigned long long)dbits(tx + fma(m1, ty1, m2*ty2)));
            // Wait: what if m1 = -a1 is subtracted? (-a1)*y1 == -(a1*y1) ALWAYS.
            // What if Y[0] = (tx + m1*y1) + m2*y2?
            printf("  (tx+m1*y1)+m2*y2      = 0x%016llx\n", (unsigned long long)dbits((tx + m1*ty1) + m2*ty2));
        }
        vDSP_biquad_DestroySetupD(s);
    }
    return 0;
}
