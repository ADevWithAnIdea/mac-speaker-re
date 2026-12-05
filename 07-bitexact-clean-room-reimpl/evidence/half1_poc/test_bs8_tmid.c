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
    float r2 = r*r, r3 = r2*r, r4a = r2*r2, r4b = r3*r;

    // Test candidate intermediate products for lanes 4,5,6,7!
    // Each candidate defines (t_base(yp, y0..y3), mult_power_p)
    const char *names[10] = {
        "r4a*yp  * [r,r2,r3,r4a]",
        "r4b*yp  * [r,r2,r3,r4b]",
        "r4a*t0  * [1,r,r2,r3]",
        "r4b*t0  * [1,r,r2,r3]",
        "r5*yp   * [1,r,r2,r3]",
        "r3*t0   * [r,r2,r3,r4a]",
        "r2*t0   * [r2,r3,r4a,r5]",
        "r4a*y0  * [1,r,r2,r3]",
        "r3*y1   * [r,r2,r3,r4a]",
        "r2*y2   * [r2,r3,r4a,r5]"
    };
    float r5 = r4b * r;

    for (int m = 0; m < 10; m++) {
        int tot = 0;
        int per_k[4] = {0};
        uint32_t best_s[4] = {0};
        for (int k = 4; k < 8; k++) {
            int j = k - 4;
            float mult = 1.0f;
            int eff_p = k + 1;
            if (m == 0) mult = (j==0)?r:(j==1)?r2:(j==2)?r3:r4a;
            if (m == 1) mult = (j==0)?r:(j==1)?r2:(j==2)?r3:r4b;
            if (m == 2 || m == 3 || m == 4 || m == 7) mult = (j==0)?1.0f:(j==1)?r:(j==2)?r2:r3;
            if (m == 5 || m == 8) mult = (j==0)?r:(j==1)?r2:(j==2)?r3:r4a;
            if (m == 6 || m == 9) mult = (j==0)?r2:(j==1)?r3:(j==2)?r4a:r5;
            if (m == 7) eff_p = 4 + j;
            if (m == 8) eff_p = 3 + j + 1;
            if (m == 9) eff_p = 2 + j + 2;

            uint32_t us = bits((float)((1.0 - pow(rd, eff_p)) * (double)g1));
            int best = 999; uint32_t bs_u = 0;
            for (int ds = -60; ds <= 60; ds++) {
                float sk = from_bits(us + ds);
                int d = 0;
                for (int blk = 8; blk + 8 <= 320; blk += 8) {
                    float yp = ref8[blk-1], y0 = ref8[blk], y1 = ref8[blk+1], y2 = ref8[blk+2];
                    float t0 = r * yp;
                    float tb = 0;
                    if (m == 0) tb = r4a * yp;
                    else if (m == 1) tb = r4b * yp;
                    else if (m == 2) tb = r4a * t0;
                    else if (m == 3) tb = r4b * t0;
                    else if (m == 4) tb = r5 * yp;
                    else if (m == 5) tb = r3 * t0;
                    else if (m == 6) tb = r2 * t0;
                    else if (m == 7) tb = r4a * y0;
                    else if (m == 8) tb = r3 * y1;
                    else if (m == 9) tb = r2 * y2;
                    float pred = fmaf(mult, tb, sk);
                    if (bits(pred) != bits(ref8[blk + k])) d++;
                }
                if (d < best) { best = d; bs_u = us + ds; }
            }
            per_k[j] = best; best_s[j] = bs_u; tot += best;
        }
        printf("%-26s: tot=%2d/156  lanes4..7=[%2d,%2d,%2d,%2d]  s=[%#x,%#x,%#x,%#x]\n",
               names[m], tot, per_k[0], per_k[1], per_k[2], per_k[3], best_s[0], best_s[1], best_s[2], best_s[3]);
    }
    return 0;
}
