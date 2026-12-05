#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float u4[8][16], u8[8][16];
    FILE *f;
    f = fopen("lsm_unit_bs4.f32", "rb"); fread(u4, 4, 128, f); fclose(f);
    f = fopen("lsm_unit_bs8.f32", "rb"); fread(u8, 4, 128, f); fclose(f);

    float b0 = from_bits(0x3f7d9dd7), b1 = from_bits(0xbff9c4c0), b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d), a2 = from_bits(0x3f74a04d);
    double hd[16];
    double z1d=0, z2d=0;
    for (int i=0;i<16;i++) {
        double xi = (i==0)?1.0:0.0;
        double out = (double)b0*xi + z1d;
        z1d = (double)b1*xi - (double)a1*out + z2d;
        z2d = (double)b2*xi - (double)a2*out;
        hd[i] = out;
    }
    float H[16]; for (int i=0;i<16;i++) H[i]=(float)hd[i];

    printf("=== bs=4 unit impulse at t=0..3: compare y[n] vs H[n-t] ===\n");
    for (int t=0; t<4; t++) {
        printf("t=%d: ", t);
        for (int n=t; n<8; n++) {
            int d = (int)(bits(u4[t][n]) - bits(H[n-t]));
            printf("n=%d:%+d ", n, d);
        }
        // Check z1 at n=4 (which IS u4[t][4]!) and z2 at n=4 (from u4[t][5] = -a1*z1 + z2!)
        float y2 = u4[t][2], y3 = u4[t][3];
        float x2 = (t==2)?1.0f:0.0f, x3 = (t==3)?1.0f:0.0f;
        float z1_a = fmaf(-a1, y3, fmaf(b1, x3, fmaf(b2, x2, -a2*y2)));
        float z1_b = fmaf(-a1, y3, fmaf(b1, x3, fmaf(-a2, y2, b2*x2)));
        float z1_c = fmaf(b1, x3, fmaf(-a1, y3, fmaf(-a2, y2, b2*x2)));
        float z1_d = fmaf(b1, x3, fmaf(-a1, y3, fmaf(b2, x2, -a2*y2)));
        printf("\n     n=4 apple=%08x | H[4-t]=%08x(%+d) | z1a=%08x(%+d) z1b=%08x(%+d) z1c=%08x(%+d) z1d=%08x(%+d)\n",
               bits(u4[t][4]),
               bits(H[4-t]), (int)(bits(H[4-t])-bits(u4[t][4])),
               bits(z1_a), (int)(bits(z1_a)-bits(u4[t][4])),
               bits(z1_b), (int)(bits(z1_b)-bits(u4[t][4])),
               bits(z1_c), (int)(bits(z1_c)-bits(u4[t][4])),
               bits(z1_d), (int)(bits(z1_d)-bits(u4[t][4])));
        // Also check u4[t][5] vs fma(1, z2, (-a1)*z1) for both z2=fma(b2,x3,-a2*y3) and z2=fma(-a2,y3,b2*x3) and z2_exact!
        float z1_act = u4[t][4];
        float z2_a = fmaf(b2, x3, -a2*y3);
        float z2_b = fmaf(-a2, y3, b2*x3);
        float p5_a = fmaf(1.0f, z2_a, (-a1)*z1_act);
        float p5_b = fmaf(1.0f, z2_b, (-a1)*z1_act);
        float p5_m = fmaf(-a1, z1_act, z2_a);
        printf("     n=5 apple=%08x | p5a(b2,x,-a2y)=%08x(%+d) p5b(-a2,y,b2x)=%08x(%+d)\n",
               bits(u4[t][5]),
               bits(p5_a), (int)(bits(p5_a)-bits(u4[t][5])),
               bits(p5_b), (int)(bits(p5_b)-bits(u4[t][5])));
    }

    printf("\n=== bs=8 unit impulse at t=0..7: compare y[n] vs H[n-t] for n=t..7 ===\n");
    for (int t=0; t<8; t++) {
        printf("t=%d: ", t);
        for (int n=t; n<8; n++) {
            int d = (int)(bits(u8[t][n]) - bits(H[n-t]));
            printf("n=%d:%+d ", n, d);
        }
        float y6 = u8[t][6], y7 = u8[t][7];
        float x6 = (t==6)?1.0f:0.0f, x7 = (t==7)?1.0f:0.0f;
        float z1_a = fmaf(-a1, y7, fmaf(b1, x7, fmaf(b2, x6, -a2*y6)));
        float z1_b = fmaf(-a1, y7, fmaf(b1, x7, fmaf(-a2, y6, b2*x6)));
        printf(" | n=8:%08x H[8-t]:%+d z1a:%+d z1b:%+d\n",
               bits(u8[t][8]),
               (int)(bits(H[8-t])-bits(u8[t][8])),
               (int)(bits(z1_a)-bits(u8[t][8])),
               (int)(bits(z1_b)-bits(u8[t][8])));
    }
    return 0;
}
