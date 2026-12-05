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
    float r2 = r * r;

    // Test variations around fmaf(r, r*yp, s1) AND also check lanes 2 and 3!
    // WAIT: what if it's:
    //   y0 = r*yp + bx        (0/79!)
    //   y1 = fmaf(r, r*yp, s1)  where s1 = bx + r*bx OR fmaf(r, bx, bx) OR b*(g1 + r*g1) OR b*fmaf(r,g1,g1)
    //   OR what if y1 = fmaf(r, y0, bx) ?? No, that was 36/79!
    //   Wait: WHY did fmaf(r, r*yp, fmaf(r, bx, bx)) get 3/79?!
    //   Check what s1 values give 0/79!
    float s1_cands[6] = {
        fmaf(r, bx, bx),
        r * bx + bx,
        b * fmaf(r, g1, g1),
        b * (r * g1 + g1),
        fmaf(b, g1, (b * r) * g1),
        (1.0f - r2) * g1
    };
    const char *s1_names[6] = {
        "fma(r,bx,bx)", "r*bx+bx", "b*fma(r,g,g)", "b*(r*g+g)", "fma(b,g,(b*r)*g)", "(1-r2)*g"
    };
    for (int ci = 0; ci < 6; ci++) {
        int d_t = 0, d_r2 = 0;
        for (int blk = 4; blk + 4 <= 320; blk += 4) {
            float yp = ref[blk - 1], yt = ref[blk + 1];
            float y_t = fmaf(r, r * yp, s1_cands[ci]);
            float y_r2 = fmaf(r2, yp, s1_cands[ci]);
            if (bits(y_t) != bits(yt)) d_t++;
            if (bits(y_r2) != bits(yt)) d_r2++;
        }
        printf("s1=%-18s (%#x): fma(r,r*yp,s1)=%2d/79 | fma(r2,yp,s1)=%2d/79\n",
               s1_names[ci], bits(s1_cands[ci]), d_t, d_r2);
    }

    // ALSO check if s1 = s1_nom + dc for dc in [-10..10] gives 0/79!
    uint32_t us1 = bits(fmaf(r, bx, bx));
    for (int dc = -10; dc <= 10; dc++) {
        float s1 = from_bits(us1 + dc);
        int d = 0;
        for (int blk = 4; blk + 4 <= 320; blk += 4) {
            float yp = ref[blk - 1], yt = ref[blk + 1];
            if (bits(fmaf(r, r * yp, s1)) != bits(yt)) d++;
        }
        if (d <= 3) printf("  scan dc=%+d (%#x): %d/79 diffs!\n", dc, bits(s1), d);
    }

    // Check lane 2 with fma(r, y1, bx) vs fma(r2, y0, s1) vs fma(r, fma(r, r*yp, s1), bx)!!
    // WAIT A SECOND!! Look at that:
    //   y0 = r*yp + bx
    //   y1 = fma(r, r*yp, s1)   <-- WAIT: fma(r, y0 - bx, ...) = fma(r, r*yp, r*bx + bx)!!
    //   y2 = fma(r, r*y0, s1)?? OR fma(r2, y0, s1)??
    //   y3 = fma(r, r*y1, s1)?? OR fma(r2, y1, s1)??
    int dl2_a=0, dl2_b=0, dl2_c=0, dl3_a=0, dl3_b=0, dl3_c=0;
    float s1 = fmaf(r, bx, bx);
    float s2 = fmaf(r, s1, bx);
    float s3 = fmaf(r, s2, bx);
    for (int blk = 4; blk + 4 <= 320; blk += 4) {
        float yp = ref[blk-1], y0 = ref[blk], y1 = ref[blk+1], y2 = ref[blk+2], y3 = ref[blk+3];
        if (bits(fmaf(r, r*y0, s1)) != bits(y2)) dl2_a++;
        if (bits(fmaf(r2, y0, s1)) != bits(y2)) dl2_b++;
        if (bits(fmaf(r, r*(r*yp), s2)) != bits(y2)) dl2_c++;

        if (bits(fmaf(r, r*y1, s1)) != bits(y3)) dl3_a++;
        if (bits(fmaf(r2, y1, s1)) != bits(y3)) dl3_b++;
        if (bits(fmaf(r, r*(r*(r*yp)), s3)) != bits(y3)) dl3_c++;
    }
    printf("Lane 2: fma(r,r*y0,s1)=%2d, fma(r2,y0,s1)=%2d, fma(r,r*r*yp,s2)=%2d / 79\n", dl2_a, dl2_b, dl2_c);
    printf("Lane 3: fma(r,r*y1,s1)=%2d, fma(r2,y1,s1)=%2d, fma(r,r*r*r*yp,s3)=%2d / 79\n", dl3_a, dl3_b, dl3_c);
    return 0;
}
