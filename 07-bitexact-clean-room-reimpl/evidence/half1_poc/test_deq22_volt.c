#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    // Load Apple AUVolumeTaper outputs from probe01 or generate via reading files
    // Let's compare against exact known first-16 ULP signatures AND full 512-sample buffers!
    // Apple L_10 [0..15]: 0,0,0,0,0,0,-1,0, 0,0,0,0,0,0,-1,0
    // Apple L_05 [0..15]: 0,0,0,0,0,0,-1,-1, -1,-1,-1,-1,-1,-1,-2,-2
    // Apple L_37 [0..15]: 0,0,0,0,0,0,0,-1, -1,-1,-1,-1,-1,-1,-1,-2
    // Apple L_25 [0..15]: 0,0,0,1,0,0,0,0, 0,0,0,1,0,0,0,0
    int tgt10[16] = {0,0,0,0,0,0,-1,0, 0,0,0,0,0,0,-1,0};
    int tgt05[16] = {0,0,0,0,0,0,-1,-1, -1,-1,-1,-1,-1,-1,-2,-2};
    int tgt37[16] = {0,0,0,0,0,0,0,-1, -1,-1,-1,-1,-1,-1,-1,-2};
    int tgt25[16] = {0,0,0,1,0,0,0,0, 0,0,0,1,0,0,0,0};
    float gs[4] = {1.0f, 0.1734115183f, 0.09683485329f, 0.05137867481f};
    int *tgts[4] = {tgt10, tgt05, tgt37, tgt25};

    float r0 = expf(-1.0f / 80.0f);
    uint32_t ur0 = bits(r0);
    float b0 = 1.0f - r0;
    uint32_t ub0 = bits(b0);

    // Test BOTH vDSP_deq22 (shifted by 0 and 1) AND vDSP_biquad with various offsets!
    for (int dr = -8; dr <= 8; dr++) {
        float rf = from_bits(ur0 + dr);
        for (int db = -8; db <= 8; db++) {
            float bf = from_bits(ub0 + db);
            float f[5] = { bf, 0.0f, 0.0f, -rf, 0.0f };
            int match_deq = 0, match_deq_s1 = 0;
            for (int gi = 0; gi < 4; gi++) {
                float g = gs[gi];
                uint32_t ug = bits(g);
                float x[514], y[514];
                for (int i = 0; i < 514; i++) { x[i] = g; y[i] = g; }
                vDSP_deq22(x, 1, f, y, 1, 512);
                for (int k = 0; k < 16; k++) {
                    if ((int)bits(y[k+2]) - (int)ug == tgts[gi][k]) match_deq++;
                    if ((int)bits(y[k+1]) - (int)ug == tgts[gi][k]) match_deq_s1++;
                }
            }
            if (match_deq >= 55 || match_deq_s1 >= 55) {
                printf("HIT! dr=%+d db=%+d (rf=%.10f bf=%.10f): deq=%d/64, deq_s1=%d/64\n",
                       dr, db, rf, bf, match_deq, match_deq_s1);
            }
        }
    }
    printf("Done scanning vDSP_deq22.\n");

    // WAIT: Also test vDSP_deq22 with b1 != 0? No, wait: what about vDSP_vsmul or scalar with r_f = exp(-1/80) where y[k] = y[k-1] + bf*(x[k]-y[k-1])?
    // Wait: why did vDSP_deq22 on g=1 have: 0 0 0 0 0 -1 0 -1 (lane 5 and 7)?
    // Let's print vDSP_deq22 for dr=0, db=+1,+2,-1,-2 on g=1 and g=0.5!
    for (int db = -2; db <= 2; db++) {
        float rf = r0, bf = from_bits(ub0 + db);
        float f[5] = { bf, 0.0f, 0.0f, -rf, 0.0f };
        float x[514], y[514];
        for (int i = 0; i < 514; i++) { x[i] = 1.0f; y[i] = 1.0f; }
        vDSP_deq22(x, 1, f, y, 1, 512);
        uint32_t u1 = bits(1.0f);
        printf("deq22 db=%+d g=1: ", db);
        for (int k = 0; k < 16; k++) printf("%d ", (int)bits(y[k+2]) - (int)u1);
        printf("\n");
    }
    return 0;
}
