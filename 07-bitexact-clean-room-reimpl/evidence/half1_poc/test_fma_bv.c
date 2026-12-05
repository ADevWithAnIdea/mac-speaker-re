#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float r = expf(-1.0f / 80.0f);
    double rd = exp(-1.0 / 80.0);
    float b = 1.0f - r;
    float r2=r*r, r3=r2*r, r4=r2*r2, r5=r4*r, r6=r4*r2, r7=r4*r3;
    float pws[3][8] = {
        {1, r, r2, r3, r4, r5, r6, r7},
        {1, r, r2, r3, r3*r, (r3*r)*r, ((r3*r)*r)*r, (((r3*r)*r)*r)*r},
        {1, (float)rd, (float)pow(rd,2), (float)pow(rd,3), (float)pow(rd,4), (float)pow(rd,5), (float)pow(rd,6), (float)pow(rd,7)}
    };

    // 1) Test on mvsc = 1.0, 0.5, 0.37, 0.25!
    float gs[4] = {1.0f, 0.1734115183f, 0.09683485329f, 0.05137867481f};
    int tgt[4][16] = {
        {0,0,0,0,0,0,-1,0, 0,0,0,0,0,0,-1,0},
        {0,0,0,0,0,0,-1,-1, -1,-1,-1,-1,-1,-1,-2,-2},
        {0,0,0,0,0,0,0,-1, -1,-1,-1,-1,-1,-1,-1,-2},
        {0,0,0,1,0,0,0,0, 0,0,0,1,0,0,0,0}
    };

    for (int pm = 0; pm < 3; pm++) {
        for (int fmode = 0; fmode < 2; fmode++) {
            // fmode 0: fmaf(b, v[k], pw[k] * t0)
            // fmode 1: fmaf(pw[k], t0, b * v[k])
            int score = 0;
            int got[4][8];
            for (int gi = 0; gi < 4; gi++) {
                float g = gs[gi], yp = g;
                uint32_t ug = bits(g);
                float v[8]; v[0] = g; for (int k=1;k<8;k++) v[k] = fmaf(r, v[k-1], g);
                float y[16];
                for (int blk = 0; blk < 16; blk += 8) {
                    float t0 = r * yp;
                    for (int k = 0; k < 8; k++) {
                        if (fmode == 0) y[blk+k] = fmaf(b, v[k], pws[pm][k] * t0);
                        else            y[blk+k] = fmaf(pws[pm][k], t0, b * v[k]);
                    }
                    yp = y[blk+7];
                }
                for (int k=0;k<8;k++) got[gi][k] = (int)bits(y[k]) - (int)ug;
                for (int k=0;k<16;k++) if ((int)bits(y[k]) - (int)ug == tgt[gi][k]) score++;
            }
            printf("pm=%d fmode=%d: score=%2d/64 | g1=[", pm, fmode, score);
            for(int k=0;k<8;k++) printf("%+d%s", got[0][k], k<7?",":"");
            printf("] g05=[");
            for(int k=0;k<8;k++) printf("%+d%s", got[1][k], k<7?",":"");
            printf("] g37=[");
            for(int k=0;k<8;k++) printf("%+d%s", got[2][k], k<7?",":"");
            printf("] g25=[");
            for(int k=0;k<8;k++) printf("%+d%s", got[3][k], k<7?",":"");
            printf("]\n");
        }
    }
    return 0;
}
