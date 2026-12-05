#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Wait: test ALL possible 4-wide NEON 1-pole formulas on pg6_bs4 (blocks 1..15 = 60 samples)!
// Including:
//  - fma(c0, x0, fma(c1, x1, ...)) vs fma(rp, yp, ...) vs non-FMA
//  - What if x is multiplied by b FIRST (bx[k] = b * x[k]), vs AFTER?
//  - What if the 4-wide loop uses r^2 = fmaf(r, r, 0), or r_d^k?
//  - What if the 4-wide loop is:
//      y0 = fmaf(r, yp, bx0)  (or bx0 + r*yp)
//      y1 = fmaf(r, y0, bx1)  ... wait no, that's scalar!
//  - What if it's:
//      vDSP_vsmul(x, b, bx, n) -> then a 1-pole IIR y[n] = bx[n] + r * y[n-1]?!
//  - WAIT A SECOND!! CHECK IF vDSP_vsmul + 1-pole OR 4-wide unrolled with `float` vs `double` OR
//    `y[k] = fmaf(r2, y[k-2], bx[k] + r*bx[k-1])` (2-step / 4-step recursive doubling!!)!

int main(void) {
    FILE *fp = fopen("pg6_bs4.f32", "rb");
    float raw[128]; fread(raw, sizeof(float), 128, fp); fclose(fp);
    float ref[64]; for (int i=0;i<64;i++) ref[i] = raw[i*2];

    float g1 = from_bits(0x3f004dcf);
    float r = expf(-1.0f / 80.0f);
    double rd = exp(-1.0 / 80.0);
    float b = 1.0f - r;

    // Test every lane k=0,1,2,3 independently across all 15 blocks (blk=4,8,...,60)!
    // Check lane 0 (k=0):
    int l0_nf=0, l0_f1=0, l0_f2=0, l0_f64=0;
    for (int blk=4; blk<64; blk+=4) {
        float yp = ref[blk-1], y = ref[blk];
        if (bits(b*g1 + r*yp) != bits(y)) l0_nf++;
        if (bits(fmaf(b, g1, r*yp)) != bits(y)) l0_f1++;
        if (bits(fmaf(r, yp, b*g1)) != bits(y)) l0_f2++;
        if (bits((float)((1.0-rd)*g1 + rd*yp)) != bits(y)) l0_f64++;
    }
    printf("Lane 0 (out of 15): nonfma=%d, fma(b,g,r*y)=%d, fma(r,y,b*g)=%d, f64=%d\n", l0_nf, l0_f1, l0_f2, l0_f64);

    // Check lane 1 (k=1): y1 = b*g1 + r*b*g1 + r^2*yp in many ways!
    float r2_f = r * r, r2_d = (float)(rd * rd);
    float br_f = b * r, br_d = (float)((1.0-rd)*rd);
    float bx = b * g1;
    int c1[12] = {0};
    for (int blk=4; blk<64; blk+=4) {
        float yp = ref[blk-1], y = ref[blk+1];
        float y0 = ref[blk];
        // 0: fma(r2, yp, fma(r, bx, bx))
        if (bits(fmaf(r2_f, yp, fmaf(r, bx, bx))) != bits(y)) c1[0]++;
        // 1: fma(r2, yp, r*bx + bx)
        if (bits(fmaf(r2_f, yp, r*bx + bx)) != bits(y)) c1[1]++;
        // 2: r2*yp + (r*bx + bx)
        if (bits(r2_f*yp + (r*bx + bx)) != bits(y)) c1[2]++;
        // 3: (r2*yp + br*g1) + bx
        if (bits((r2_f*yp + br_f*g1) + bx) != bits(y)) c1[3]++;
        // 4: fma(b, g1, fma(br, g1, r2*yp))
        if (bits(fmaf(b, g1, fmaf(br_f, g1, r2_f*yp))) != bits(y)) c1[4]++;
        // 5: fma(r2_d, yp, fma(r, bx, bx))
        if (bits(fmaf(r2_d, yp, fmaf(r, bx, bx))) != bits(y)) c1[5]++;
        // 6: fma(b, fma(r, g1, g1), r2_f*yp)
        if (bits(fmaf(b, fmaf(r, g1, g1), r2_f*yp)) != bits(y)) c1[6]++;
        // 7: fma(r2_f, yp, b * fma(r, g1, g1))
        if (bits(fmaf(r2_f, yp, b * fmaf(r, g1, g1))) != bits(y)) c1[7]++;
        // 8: fma(r, y0, bx)
        if (bits(fmaf(r, y0, bx)) != bits(y)) c1[8]++;
        // 9: fma(b, g1, r*y0)
        if (bits(fmaf(b, g1, r*y0)) != bits(y)) c1[9]++;
        // 10: fma(1-r2_f, g1, r2_f*yp)
        if (bits(fmaf(1.0f - r2_f, g1, r2_f*yp)) != bits(y)) c1[10]++;
        // 11: fma(r2_f, yp, (1-r2_f)*g1)
        if (bits(fmaf(r2_f, yp, (1.0f - r2_f)*g1)) != bits(y)) c1[11]++;
    }
    printf("Lane 1 (out of 15): ");
    for (int j=0;j<12;j++) printf("c%d=%d ", j, c1[j]);
    printf("\n");

    // WAIT: Print exact ref[blk..blk+3] vs c0..c11 for blk=4,8,12!
    for (int blk=4; blk<=12; blk+=4) {
        float yp = ref[blk-1], y0 = ref[blk], y1 = ref[blk+1];
        printf("blk=%2d: y0=%#x (nf=%#x f2=%#x) | y1=%#x (c0=%#x c4=%#x c6=%#x c8=%#x c10=%#x)\n",
               blk, bits(y0), bits(b*g1+r*yp), bits(fmaf(r,yp,bx)),
               bits(y1), bits(fmaf(r2_f, yp, fmaf(r, bx, bx))), bits(fmaf(b, g1, fmaf(br_f, g1, r2_f*yp))),
               bits(fmaf(b, fmaf(r, g1, g1), r2_f*yp)), bits(fmaf(r, y0, bx)), bits(fmaf(1.0f-r2_f, g1, r2_f*yp)));
    }
    return 0;
}
