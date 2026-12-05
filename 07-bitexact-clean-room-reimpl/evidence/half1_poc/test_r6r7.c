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
    float r2 = r*r, r3 = r2*r, r4 = r2*r2, r5 = r4*r, r6a = r4*r2, r6b = r5*r, r6c = r3*r3;
    float r7a = r4*r3, r7b = r6b*r, r7c = r6a*r;
    printf("r6: r4*r2=%#x, r5*r=%#x, r3*r3=%#x, pow(rd,6)=%#x, powf(r,6)=%#x\n",
           bits(r6a), bits(r6b), bits(r6c), bits((float)pow(rd,6)), bits(powf(r,6)));
    printf("r7: r4*r3=%#x, r6b*r=%#x, r6a*r=%#x, pow(rd,7)=%#x, powf(r,7)=%#x\n",
           bits(r7a), bits(r7b), bits(r7c), bits((float)pow(rd,7)), bits(powf(r,7)));

    // Scan +-3 ULPs around r6a and r7a!
    for (int k = 6; k < 8; k++) {
        uint32_t ur = (k==6) ? bits(r6a) : bits(r7a);
        uint32_t us = (k==6) ? 0x3d2bfdc4 : 0x3d435b0e;
        printf("=== Lane %d (r, s) scan ===\n", k);
        for (int dr = -3; dr <= 3; dr++) {
            float rk = from_bits(ur + dr);
            for (int ds = -15; ds <= 15; ds++) {
                float sk = from_bits(us + ds);
                int d = 0;
                for (int blk = 8; blk + 8 <= 320; blk += 8) {
                    float t0 = r * ref8[blk - 1];
                    if (bits(fmaf(rk, t0, sk)) != bits(ref8[blk + k])) d++;
                }
                if (d == 0) printf("  0/39 EXACT!! dr=%+d (rk=%#x), ds=%+d (sk=%#x)\n", dr, bits(rk), ds, bits(sk));
            }
        }
    }

    // ALSO check what s[4..7] equal from b * (HS8 / SKL8 / horner / Toeplitz)!
    float v[8]; v[0] = g1;
    for (int k=1;k<8;k++) v[k] = fmaf(r, v[k-1], g1);
    printf("\nTarget s[4..7] from scan: 0x3cf8c0d2, 0x3d145535, ~0x3d2bfdc4, ~0x3d435b0e\n");
    printf("b * horner(fma) [4..7] : %#x, %#x, %#x, %#x\n", bits(b*v[4]), bits(b*v[5]), bits(b*v[6]), bits(b*v[7]));
    float h1=fmaf(r,g1,g1), h2=fmaf(r2,g1,h1), h3=fmaf(r2,h1,h1);
    float h4=fmaf(r4,g1,h3), h5=fmaf(r4,h1,h3), h6=fmaf(r4,h2,h3), h7=fmaf(r4,h3,h3);
    printf("b * HS8(fma)    [4..7] : %#x, %#x, %#x, %#x\n", bits(b*h4), bits(b*h5), bits(b*h6), bits(b*h7));
    // Wait: what about s[4..7] from Toeplitz or HS8 with b INSIDE?
    float bx = b*g1;
    float u1=fmaf(r,bx,bx), u2=fmaf(r2,bx,u1), u3=fmaf(r2,u1,u1);
    float u4=fmaf(r4,bx,u3), u5=fmaf(r4,u1,u3), u6=fmaf(r4,u2,u3), u7=fmaf(r4,u3,u3);
    printf("HS8(bx, fma)    [4..7] : %#x, %#x, %#x, %#x\n", bits(u4), bits(u5), bits(u6), bits(u7));
    return 0;
}
