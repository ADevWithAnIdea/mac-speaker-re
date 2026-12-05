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

    // Test 3 bases for lanes k=4,5,6,7:
    //   Base 1: y3 directly, coeff = r^(k-3)
    //   Base 2: lo[k-4] directly, coeff = r^4
    //   Base 3: yp directly, coeff = r^(k+1)
    for (int k = 4; k < 8; k++) {
        printf("=== Lane %d ===\n", k);
        for (int btype = 0; btype < 3; btype++) {
            int p = (btype == 0) ? (k - 3) : (btype == 1) ? 4 : (k + 1);
            uint32_t ur = bits((float)pow(rd, p));
            uint32_t us = bits((float)((1.0 - pow(rd, p)) * (double)g1));
            int best_f = 999, best_n = 999, bdr_f=0, bds_f=0, bdr_n=0, bds_n=0;
            for (int dr = -3; dr <= 3; dr++) {
                float rk = from_bits(ur + dr);
                for (int ds = -60; ds <= 60; ds++) {
                    float sk = from_bits(us + ds);
                    int df = 0, dn = 0;
                    for (int blk = 8; blk + 8 <= 320; blk += 8) {
                        float base = (btype == 0) ? ref8[blk + 3] : (btype == 1) ? ref8[blk + k - 4] : ref8[blk - 1];
                        float yt = ref8[blk + k];
                        if (bits(fmaf(rk, base, sk)) != bits(yt)) df++;
                        if (bits(rk * base + sk) != bits(yt)) dn++;
                    }
                    if (df < best_f) { best_f = df; bdr_f = dr; bds_f = ds; }
                    if (dn < best_n) { best_n = dn; bdr_n = dr; bds_n = ds; }
                }
            }
            const char *bn[3] = {"y3     ", "lo[k-4]", "yp     "};
            printf("  base=%s (r^%d): fma=%2d/39 (dr=%+d,ds=%+d,r=%#x,s=%#x) | nonfma=%2d/39 (dr=%+d,ds=%+d)\n",
                   bn[btype], p, best_f, bdr_f, bds_f, ur+bdr_f, us+bds_f, best_n, bdr_n, bds_n);
        }
    }
    return 0;
}
