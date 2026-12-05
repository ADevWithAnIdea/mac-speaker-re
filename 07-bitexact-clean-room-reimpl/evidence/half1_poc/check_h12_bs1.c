#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *fp = fopen("lsm_imp_bs1.f32", "rb");
    float h[672]; fread(h, sizeof(float), 672, fp); fclose(fp);

    float b0 = from_bits(0x3f7d9dd7);
    float b1 = from_bits(0xbff9c4c0);
    float b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d);
    float a2 = from_bits(0x3f74a04d);

    printf("Apple h[0]=%08x h[1]=%08x h[2]=%08x h[3]=%08x\n", bits(h[0]), bits(h[1]), bits(h[2]), bits(h[3]));

    // Check h[1]
    printf("h[1] fma(-a1,b0,b1)    = %08x (diff=%+d)\n", bits(fmaf(-a1,b0,b1)), (int)(bits(fmaf(-a1,b0,b1))-bits(h[1])));
    printf("h[1] fma(b1,1,-a1*b0)  = %08x (diff=%+d)\n", bits(fmaf(b1,1.0f,-a1*b0)), (int)(bits(fmaf(b1,1.0f,-a1*b0))-bits(h[1])));

    // Check all orderings for h[2] with b2 and b2-1
    for (int db2 = -1; db2 <= 1; db2++) {
        float B2 = from_bits(bits(b2) + db2);
        float c1 = fmaf(-a1, h[1], fmaf(-a2, h[0], B2));
        float c2 = fmaf(-a1, h[1], fmaf(B2, 1.0f, -a2*h[0]));
        float c3 = fmaf(B2, 1.0f, fmaf(-a1, h[1], -a2*h[0]));
        float c4 = fmaf(-a2, h[0], fmaf(-a1, h[1], B2));
        float c5 = B2 + fmaf(-a1, h[1], -a2*h[0]);
        float c6 = (-a1*h[1]) + fmaf(-a2, h[0], B2);
        float c7 = fmaf(-a1, h[1], B2 - a2*h[0]);
        printf("db2=%+d (%08x): c1=%08x(%+d) c2=%08x(%+d) c3=%08x(%+d) c4=%08x(%+d) c5=%08x(%+d) c6=%08x(%+d) c7=%08x(%+d)\n",
               db2, bits(B2),
               bits(c1), (int)(bits(c1)-bits(h[2])),
               bits(c2), (int)(bits(c2)-bits(h[2])),
               bits(c3), (int)(bits(c3)-bits(h[2])),
               bits(c4), (int)(bits(c4)-bits(h[2])),
               bits(c5), (int)(bits(c5)-bits(h[2])),
               bits(c6), (int)(bits(c6)-bits(h[2])),
               bits(c7), (int)(bits(c7)-bits(h[2])));
    }

    // Check full 672-sample rollout using h[2]=c2 or c3!
    // Variant A: TDF-II with z1 = fmaf(-a1, out, fmaf(b1, x, z2)); z2 = fmaf(b2, x, -a2*out)  (wait: check if z2=fma(b2,x,-a2*out) gives c2!)
    // Variant B: DF-I with out = fmaf(b0, x, fmaf(b1, x1, fmaf(b2, x2, fmaf(-a1, y1, -a2*y2))))? Wait: at n=2 that IS c3!
    {
        float x1=0, x2=0, y1=0, y2=0; int d=0;
        for (int i=0;i<672;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = fmaf(b0, x, fmaf(b1, x1, fmaf(b2, x2, fmaf(-a1, y1, -a2*y2))));
            x2=x1; x1=x; y2=y1; y1=out;
            if (bits(out)!=bits(h[i])) d++;
        }
        printf("DF-I (b0,b1,b2,-a1,-a2) full diffs = %d/672\n", d);
    }
    {
        float z1=0, z2=0; int d=0;
        for (int i=0;i<672;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = fmaf(b0, x, z1);
            z1 = fmaf(-a1, out, fmaf(b1, x, z2));
            z2 = fmaf(b2, x, -a2*out);
            if (bits(out)!=bits(h[i])) d++;
        }
        printf("TDF-II (z2=fma(b2,x,-a2*out)) full diffs = %d/672\n", d);
    }
    {
        float x1=0, x2=0, y1=0, y2=0; int d=0;
        for (int i=0;i<672;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b2, x2, fmaf(b1, x1, b0*x))));
            x2=x1; x1=x; y2=y1; y1=out;
            if (bits(out)!=bits(h[i])) d++;
        }
        printf("DF-I (-a1,-a2,b2,b1,b0) full diffs = %d/672\n", d);
    }
    return 0;
}
