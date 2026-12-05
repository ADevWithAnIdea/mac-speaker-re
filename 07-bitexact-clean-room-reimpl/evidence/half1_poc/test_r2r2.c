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
    float b = 1.0f - r;
    float r2 = r*r, r3 = r2*r, r4 = r2*r2;
    float v[8]; v[0] = g1; for (int k=1;k<8;k++) v[k] = fmaf(r, v[k-1], g1);
    float s[8]; for (int k=0;k<8;k++) s[k] = b * v[k];

    // Check: what if hi lanes use:
    //  lo = [y0, y1, y2, y3]
    //  t_hi_0 = r2 * (r2 * t0)  OR  fmaf(r2, r2 * t0, s[4])!
    // Wait: test ALL 4 hi lanes with fmaf(r2, r2*t0, s4), fmaf(r3, r2*t0, s5), fmaf(r3, r3*t0, s6), fmaf(r4, r3*t0, s7)!
    int d_a[4]={0}, d_b[4]={0}, d_c[4]={0};
    for (int blk = 8; blk + 8 <= 320; blk += 8) {
        float t0 = r * ref8[blk - 1];
        // A: fma([r2, r3, r4, r5], r2*t0, s[4..7])
        float t2 = r2 * t0;
        if (bits(fmaf(r2, t2, s[4])) != bits(ref8[blk+4])) d_a[0]++;
        if (bits(fmaf(r3, t2, s[5])) != bits(ref8[blk+5])) d_a[1]++;
        if (bits(fmaf(r4, t2, s[6])) != bits(ref8[blk+6])) d_a[2]++;
        if (bits(fmaf(r4*r, t2, s[7])) != bits(ref8[blk+7])) d_a[3]++;

        // B: fma([r, r2, r3, r4], r3*t0, s[4..7])
        float t3 = r3 * t0;
        if (bits(fmaf(r,  t3, s[4])) != bits(ref8[blk+4])) d_b[0]++;
        if (bits(fmaf(r2, t3, s[5])) != bits(ref8[blk+5])) d_b[1]++;
        if (bits(fmaf(r3, t3, s[6])) != bits(ref8[blk+6])) d_b[2]++;
        if (bits(fmaf(r4, t3, s[7])) != bits(ref8[blk+7])) d_b[3]++;

        // C: fma([1, r, r2, r3], r4*t0, s[4..7])
        float t4 = r4 * t0;
        if (bits(t4 + s[4]) != bits(ref8[blk+4])) d_c[0]++;
        if (bits(fmaf(r,  t4, s[5])) != bits(ref8[blk+5])) d_c[1]++;
        if (bits(fmaf(r2, t4, s[6])) != bits(ref8[blk+6])) d_c[2]++;
        if (bits(fmaf(r3, t4, s[7])) != bits(ref8[blk+7])) d_c[3]++;
    }
    printf("A (r2*t0): %d %d %d %d / 39\n", d_a[0], d_a[1], d_a[2], d_a[3]);
    printf("B (r3*t0): %d %d %d %d / 39\n", d_b[0], d_b[1], d_b[2], d_b[3]);
    printf("C (r4*t0): %d %d %d %d / 39\n", d_c[0], d_c[1], d_c[2], d_c[3]);
    return 0;
}
