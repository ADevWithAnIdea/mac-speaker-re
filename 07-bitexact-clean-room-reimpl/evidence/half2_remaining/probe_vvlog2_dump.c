#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static void dump_around(uint32_t center, int rad) {
    printf("\nAround 0x%08x (%.7f):\n", center, u2f(center));
    for (int k = -rad; k <= rad; k++) {
        uint32_t u = center + (uint32_t)k;
        float x = u2f(u), y;
        int one = 1;
        vvlog2f(&y, &x, &one);
        double ex = log2((double)x);
        printf("  0x%08x: y=0x%08x (%+.9f) ex=%+.9f err=%+11.4e\n",
               u, f2u(y), y, ex, (double)y - ex);
    }
}

int main(void) {
    dump_around(0x3f880000u, 6);
    dump_around(0x3f980000u, 6);
    dump_around(0x3f98ba59u, 6);
    dump_around(0x3f9a198du, 6);
    return 0;
}
