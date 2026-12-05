#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    // Wait: in test_deq22_volt.c, why did deq22 db=+1 give 0 0 0 0 0 0 -1 0 0 0 0 0 0 0 -1 0?!
    // Let's print all 4 gs for dr=-3..3, db=-3..3!
    float r0 = expf(-1.0f / 80.0f);
    uint32_t ur0 = bits(r0);
    float b0 = 1.0f - r0;
    uint32_t ub0 = bits(b0);
    printf("r0 = %.10f (%#x), b0 = %.10f (%#x)\n", r0, ur0, b0, ub0);
    double rd = exp(-1.0 / 80.0);
    printf("f32(rd) = %.10f (%#x), f32(1-rd) = %.10f (%#x)\n", (float)rd, bits((float)rd), (float)(1.0-rd), bits((float)(1.0-rd)));

    float gs[4] = {1.0f, 0.1734115183f, 0.09683485329f, 0.05137867481f};
    int tgt10[16] = {0,0,0,0,0,0,-1,0, 0,0,0,0,0,0,-1,0};
    int tgt05[16] = {0,0,0,0,0,0,-1,-1, -1,-1,-1,-1,-1,-1,-2,-2};
    int tgt37[16] = {0,0,0,0,0,0,0,-1, -1,-1,-1,-1,-1,-1,-1,-2};
    int tgt25[16] = {0,0,0,1,0,0,0,0, 0,0,0,1,0,0,0,0};
    int *tgts[4] = {tgt10, tgt05, tgt37, tgt25};

    // Wait: test vDSP_deq22 with ALL (dr, db) in [-50, 50] just for 16 samples (super fast!)
    int best_score = 0;
    for (int dr = -50; dr <= 50; dr++) {
        float rf = from_bits(ur0 + dr);
        for (int db = -50; db <= 50; db++) {
            float bf = from_bits(ub0 + db);
            float f[5] = { bf, 0.0f, 0.0f, -rf, 0.0f };
            int score = 0;
            for (int gi = 0; gi < 4; gi++) {
                float g = gs[gi];
                uint32_t ug = bits(g);
                float x[32], y[32];
                for (int i = 0; i < 32; i++) { x[i] = g; y[i] = g; }
                vDSP_deq22(x, 1, f, y, 1, 16);
                for (int k = 0; k < 16; k++)
                    if ((int)bits(y[k+2]) - (int)ug == tgts[gi][k]) score++;
            }
            if (score > best_score) {
                best_score = score;
                printf("NEW BEST %d/64: dr=%+d db=%+d rf=%.10f(%#x) bf=%.10f(%#x)\n",
                       score, dr, db, rf, bits(rf), bf, bits(bf));
            }
        }
    }
    return 0;
}
