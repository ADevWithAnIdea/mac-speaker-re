#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    float r = expf(-1.0f / 80.0f);
    float b = 1.0f - r;
    float g0 = 1.0f, g1 = (float)pow(10.0, -6.0 / 20.0);
    int bss[3] = {2, 4, 7};
    for (int bi = 0; bi < 3; bi++) {
        int bs = bss[bi];
        char fn[64]; snprintf(fn, sizeof(fn), "pg6_bs%d.f32", bs);
        FILE *fp = fopen(fn, "rb");
        float raw[128]; fread(raw, sizeof(float), 128, fp); fclose(fp);
        float ref[64]; for (int i=0;i<64;i++) ref[i] = raw[i*2];

        float ramp[64];
        vDSP_vgen(&g0, &g1, ramp, 1, bs);
        for (int i = bs; i < 64; i++) ramp[i] = g1;

        float st = 1.0f; int diffs = 0;
        for (int i = 0; i < 64; i++) {
            st = b * ramp[i] + r * st;
            if (bits(st) != bits(ref[i])) diffs++;
        }
        printf("bs=%d (vDSP_vgen + scalar non-FMA): diffs=%d/64\n", bs, diffs);
        if (diffs > 0) {
            st = 1.0f;
            for (int i = 0; i < 10; i++) {
                st = b * ramp[i] + r * st;
                printf("  i=%d: ramp=%.9f ref=%.9f(%#x) pred=%.9f(%#x) ulp=%+d\n",
                       i, ramp[i], ref[i], bits(ref[i]), st, bits(st), (int)bits(st)-(int)bits(ref[i]));
            }
        }
    }
    return 0;
}
