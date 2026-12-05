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
    for (int t = 0; t <= 16; t++) {
        double cc[5] = {1, 0, 0, 0, 0};
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; cc[3] = (double)(int64_t)(rng>>11)*ldexp(1.0,-52);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; cc[4] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; double tx = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; double ty2 = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; double ty1 = (double)(int64_t)(rng>>11)*ldexp(1.0,-53);
        if (t != 16) continue;

        printf("Exact bits: a1=0x%016llx a2=0x%016llx x0=0x%016llx y2=0x%016llx y1=0x%016llx\n",
               (unsigned long long)dbits(cc[3]), (unsigned long long)dbits(cc[4]),
               (unsigned long long)dbits(tx), (unsigned long long)dbits(ty2), (unsigned long long)dbits(ty1));

        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cc, 1);
        double xx[16]={0}, yy[16]={0}, dd[16]={0};
        for (int ox = 0; ox < 4; ox++) {
            for (int oy = 0; oy < 4; oy++) {
                for (int od = 0; od < 4; od++) {
                    memset(xx, 0, sizeof(xx));
                    memset(yy, 0, sizeof(yy));
                    memset(dd, 0, sizeof(dd));
                    xx[ox] = tx;
                    dd[od+2] = ty2;
                    dd[od+3] = ty1;
                    vDSP_biquadD(s, dd + od, xx + ox, 1, yy + oy, 1, 4);
                    if (ox == 0 && oy == 0 && od == 0)
                        printf("ox=0 oy=0 od=0: 0x%016llx\n", (unsigned long long)dbits(yy[oy]));
                    else if (dbits(yy[oy]) != 0x3fc56ba12073f428ULL)
                        printf("DIFF at ox=%d(addr%%16=%lu) oy=%d(addr%%16=%lu) od=%d(addr%%16=%lu): 0x%016llx\n",
                               ox, ((uintptr_t)(xx+ox))&15,
                               oy, ((uintptr_t)(yy+oy))&15,
                               od, ((uintptr_t)(dd+od))&15,
                               (unsigned long long)dbits(yy[oy]));
                }
            }
        }
        vDSP_biquad_DestroySetupD(s);
    }
    return 0;
}
