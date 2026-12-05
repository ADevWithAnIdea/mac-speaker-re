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
    float bx = b * g1;

    // Test 1: t[k] = r * t[k-1], s[k] = bx + r * s[k-1], y[k] = s[k] + t[k]
    int d1[4]={0}, d2[4]={0}, d3[4]={0};
    for (int blk = 4; blk + 4 <= 320; blk += 4) {
        float t = ref[blk - 1];
        float s = 0.0f;
        for (int k = 0; k < 4; k++) {
            t = r * t;
            s = bx + r * s;
            float y = s + t;
            if (bits(y) != bits(ref[blk+k])) d1[k]++;
        }
        // Test 2: fmaf on s
        t = ref[blk - 1]; s = 0.0f;
        for (int k = 0; k < 4; k++) {
            t = r * t;
            s = fmaf(r, s, bx);
            float y = s + t;
            if (bits(y) != bits(ref[blk+k])) d2[k]++;
        }
        // Test 3: fmaf(r, t, s) ? No, t is separate! What about y = fmaf(r, t_prev, s)?
        t = ref[blk - 1]; s = 0.0f;
        for (int k = 0; k < 4; k++) {
            s = fmaf(r, s, bx);
            float y = fmaf(r, t, s);
            t = r * t;
            if (bits(y) != bits(ref[blk+k])) d3[k]++;
        }
    }
    printf("Test 1 (t=r*t, s=bx+r*s, y=s+t)         : %d %d %d %d / 79\n", d1[0], d1[1], d1[2], d1[3]);
    printf("Test 2 (t=r*t, s=fma(r,s,bx), y=s+t)    : %d %d %d %d / 79\n", d2[0], d2[1], d2[2], d2[3]);
    printf("Test 3 (s=fma(r,s,bx), y=fma(r,t,s))    : %d %d %d %d / 79\n", d3[0], d3[1], d3[2], d3[3]);

    // Wait: WHAT IF AUVolumeTaper DOESN'T EVEN SMOOTH IN BLOCK 1 WITH bs=4 IN THE SAME WAY —
    // Let's print the EXACT ulp difference of ref[blk+1] - (r*ref[blk] + bx) for blk=4..40!
    // Maybe y1 IS computed from y0 with something super simple we overlooked!
    printf("\nCheck ref[blk+k] vs (r*ref[blk+k-1] + bx) per lane k=0,1,2,3 (out of 79):\n");
    int seq_nf[4]={0}, seq_f1[4]={0}, seq_f2[4]={0};
    for (int blk = 4; blk + 4 <= 320; blk += 4) {
        for (int k = 0; k < 4; k++) {
            float yp = ref[blk+k-1], yt = ref[blk+k];
            if (bits(bx + r*yp) != bits(yt)) seq_nf[k]++;
            if (bits(fmaf(b, g1, r*yp)) != bits(yt)) seq_f1[k]++;
            if (bits(fmaf(r, yp, bx)) != bits(yt)) seq_f2[k]++;
        }
    }
    printf("  seq nonfma      : %2d %2d %2d %2d / 79\n", seq_nf[0], seq_nf[1], seq_nf[2], seq_nf[3]);
    printf("  seq fma(b,g,r*y): %2d %2d %2d %2d / 79\n", seq_f1[0], seq_f1[1], seq_f1[2], seq_f1[3]);
    printf("  seq fma(r,y,b*g): %2d %2d %2d %2d / 79\n", seq_f2[0], seq_f2[1], seq_f2[2], seq_f2[3]);
    return 0;
}
