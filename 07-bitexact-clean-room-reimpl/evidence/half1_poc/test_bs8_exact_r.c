#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *fp = fopen("pg6_bs8_512.f32", "rb");
    float raw[1024]; fread(raw, sizeof(float), 1024, fp); fclose(fp);
    float ref8[512]; for (int i=0;i<512;i++) ref8[i] = raw[i*2];

    float g1 = from_bits(0x3f004dcf);
    float r = expf(-1.0f / 80.0f);
    double rd = exp(-1.0 / 80.0);
    float b = 1.0f - r;
    float r2 = r*r, r3 = r2*r, r4a = r2*r2, r4b = r3*r;
    printf("r4: r2*r2=%#x, r3*r=%#x, pow(rd,4)=%#x\n", bits(r4a), bits(r4b), bits((float)pow(rd,4)));

    // Compute b * HS8(g1) exact values for lanes 4..7
    float v[8]; v[0] = g1;
    for (int k=1;k<8;k++) v[k] = fmaf(r, v[k-1], g1);
    float s_hs[8]; for (int k=0;k<8;k++) s_hs[k] = b * v[k];

    for (int k = 4; k < 8; k++) {
        uint32_t ur = bits((float)pow(rd, k));
        uint32_t us = bits(s_hs[k]);
        printf("=== Lane %d (nom r^%d=%#x, s_hs=%#x) ===\n", k, k, ur, us);
        for (int dr = -4; dr <= 4; dr++) {
            float rk = from_bits(ur + dr);
            int best = 999, best_ds = 0;
            for (int ds = -80; ds <= 80; ds++) {
                float sk = from_bits(us + ds);
                int d = 0;
                for (int blk = 8; blk + 8 <= 320; blk += 8) {
                    float t0 = r * ref8[blk - 1];
                    if (bits(fmaf(rk, t0, sk)) != bits(ref8[blk + k])) d++;
                }
                if (d < best) { best = d; best_ds = ds; }
            }
            if (best <= 2) printf("  dr=%+d (rk=%#x): best=%d/39 at ds=%+d (sk=%#x)\n", dr, bits(rk), best, best_ds, us + best_ds);
        }
    }
    return 0;
}
