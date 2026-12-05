#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float r0 = expf(-1.0f / 80.0f);
    uint32_t ur0 = bits(r0);
    float b0 = 1.0f - r0;
    uint32_t ub0 = bits(b0);
    float gs[4] = {1.0f, 0.1734115183f, 0.09683485329f, 0.05137867481f};
    const char *gn[4] = {"1.0 ", "0.5 ", "0.37", "0.25"};

    for (int db = -5; db <= 2; db++) {
        float bf = from_bits(ub0 + db);
        float f[5] = { bf, 0.0f, 0.0f, -r0, 0.0f };
        printf("\n=== deq22(n=512) dr=0 db=%+d (bf=%#x, rf=%#x) ===\n", db, bits(bf), ur0);
        for (int gi = 0; gi < 4; gi++) {
            float g = gs[gi];
            uint32_t ug = bits(g);
            float x[514], y[514];
            for (int i = 0; i < 514; i++) { x[i] = g; y[i] = g; }
            vDSP_deq22(x, 1, f, y, 1, 512);
            printf("  v=%s: ", gn[gi]);
            for (int k = 0; k < 16; k++) printf("%+2d ", (int)bits(y[k+2]) - (int)ug);
            printf(" | [508..511]=");
            for (int k = 508; k < 512; k++) printf("%+2d ", (int)bits(y[k+2]) - (int)ug);
            printf("\n");
        }
    }
    return 0;
}
