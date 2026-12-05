#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *fp = fopen("pg6_bs4_512.f32", "rb");
    float raw[1024]; fread(raw, sizeof(float), 1024, fp); fclose(fp);
    float ref[512]; for (int i=0;i<512;i++) ref[i] = raw[i*2];

    float g1 = from_bits(0x3f004dcf);
    float r = expf(-1.0f / 80.0f);
    float b = 1.0f - r;
    float r2 = r * r;
    float r3 = r2 * r;
    float bx = b * g1;

    // Test Lane 2 with various (mult * base + s2) scanning s2 around nominal!
    float s2_nom = (1.0f - r3) * g1;
    uint32_t us2 = bits(s2_nom);
    printf("=== Lane 2 scan ===\n");
    for (int mode = 0; mode < 6; mode++) {
        int best = 999, best_dc = 0;
        for (int dc = -20; dc <= 20; dc++) {
            float s2 = from_bits(us2 + dc);
            int d = 0;
            for (int blk = 4; blk + 4 <= 320; blk += 4) {
                float yp = ref[blk-1], y0 = ref[blk], y1 = ref[blk+1], yt = ref[blk+2];
                float t0 = r * yp;
                float pred = 0;
                if (mode == 0) pred = fmaf(r2, t0, s2);
                else if (mode == 1) pred = r2 * t0 + s2;
                else if (mode == 2) pred = fmaf(r, r2 * yp, s2);
                else if (mode == 3) pred = r * (r2 * yp) + s2;
                else if (mode == 4) pred = fmaf(r, r * t0, s2);
                else if (mode == 5) pred = fmaf(r, y1, from_bits(bits(bx) + dc));
                if (bits(pred) != bits(yt)) d++;
            }
            if (d < best) { best = d; best_dc = dc; }
        }
        const char *mnames[6] = {"fma(r2, r*yp, s2)", "r2*(r*yp) + s2", "fma(r, r2*yp, s2)", "r*(r2*yp) + s2", "fma(r, r*(r*yp), s2)", "fma(r, y1, bx+dc)"};
        printf("  %-22s: best=%2d/79 at dc=%+d (%#x)\n", mnames[mode], best, best_dc, us2 + best_dc);
    }

    // Test Lane 3!
    float r4 = r2 * r2;
    float s3_nom = (1.0f - r4) * g1;
    uint32_t us3 = bits(s3_nom);
    printf("=== Lane 3 scan ===\n");
    for (int mode = 0; mode < 7; mode++) {
        int best = 999, best_dc = 0;
        for (int dc = -20; dc <= 20; dc++) {
            float s3 = from_bits(us3 + dc);
            int d = 0;
            for (int blk = 4; blk + 4 <= 320; blk += 4) {
                float yp = ref[blk-1], y1 = ref[blk+1], y2 = ref[blk+2], yt = ref[blk+3];
                float t0 = r * yp;
                float pred = 0;
                if (mode == 0) pred = fmaf(r3, t0, s3);
                else if (mode == 1) pred = r3 * t0 + s3;
                else if (mode == 2) pred = fmaf(r2, r2 * yp, s3);
                else if (mode == 3) pred = r2 * (r2 * yp) + s3;
                else if (mode == 4) pred = fmaf(r, r3 * yp, s3);
                else if (mode == 5) pred = fmaf(r2, y1, from_bits(bits((1.0f-r2)*g1) + dc));
                else if (mode == 6) pred = fmaf(r, r * (r * t0), s3);
                if (bits(pred) != bits(yt)) d++;
            }
            if (d < best) { best = d; best_dc = dc; }
        }
        const char *mnames[7] = {"fma(r3, r*yp, s3)", "r3*(r*yp) + s3", "fma(r2, r2*yp, s3)", "r2*(r2*yp) + s3", "fma(r, r3*yp, s3)", "fma(r2, y1, s1+dc)", "fma(r, r*(r*t0), s3)"};
        printf("  %-22s: best=%2d/79 at dc=%+d (%#x)\n", mnames[mode], best, best_dc, us3 + best_dc);
    }
    return 0;
}
