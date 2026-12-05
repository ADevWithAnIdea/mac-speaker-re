
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

void test_b1_b2_ss(void) {
    float mk0 = powf(10.0f, 2.200002670288086f / 20.0f);
    float mk1 = powf(10.0f, 2.049999237060547f / 20.0f);
    float mk2 = powf(10.0f, 0.6999993324279785f / 20.0f);
    float mks[3] = {mk0, mk1, mk2};
    for (int i = 0; i < 3; i++) {
        float c = mks[i];
        float a0_div6 = (c + 4.0f*c + c) / 6.0f;
        float a0_inv6 = (c + 4.0f*c + c) * (1.0f / 6.0f);
        float a0_c1   = c + (c - 2.0f*c + c) / 6.0f;
        printf("B%d: mk=0x%08x | (c+4c+c)/6=0x%08x (%+d) | *(1/6)=0x%08x (%+d) | c+d2/6=0x%08x (%+d)\n",
               i, f2u(c), f2u(a0_div6), (int)(f2u(a0_div6)-f2u(c)),
               f2u(a0_inv6), (int)(f2u(a0_inv6)-f2u(c)),
               f2u(a0_c1), (int)(f2u(a0_c1)-f2u(c)));
    }

    // Check what 50Hz LPF outputs for B2 when gf has period 4 patterns of {0x3f8abe1d, 0x3f8abe1e}!
    double k50 = tan(M_PI * 50.0 / 48000.0);
    float b0 = (float)(k50 / (1.0 + k50));
    float a1 = (float)((k50 - 1.0) / (1.0 + k50));
    double hd[8], C1d[8]; double z1d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b0 * xi - (double)a1 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0; for (int i = 1; i < 8; i++) C1d[i] = -(double)a1 * C1d[i-1];
    float H[8], C1[8];
    for (int i = 0; i < 8; i++) { H[i] = (float)hd[i]; C1[i] = (float)C1d[i]; }

    printf("\nB2 period-4 gf patterns (0=0x3f8abe1d, 1=0x3f8abe1e), Oracle=[fc,fc,fc,fc,fc,fc,fd,fc]:\n");
    for (int mask = 0; mask < 16; mask++) {
        float xb[8];
        for (int k = 0; k < 8; k++) xb[k] = u2f(0x3f8abe1du + ((mask >> (k % 4)) & 1));
        float z1 = 0.0f, yb[8];
        for (int blk = 0; blk < 1024; blk++) {
            for (int k = 0; k < 4; k++) {
                float acc = H[k] * xb[0];
                for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], xb[j], acc);
                yb[k] = fmaf(C1[k], z1, acc);
            }
            for (int k = 4; k < 8; k++) {
                float A = H[k] * xb[0];
                A = fmaf(H[k-1], xb[1], A); A = fmaf(H[k-2], xb[2], A); A = fmaf(H[k-3], xb[3], A);
                A = fmaf(C1[k], z1, A);
                float B = H[k-4] * xb[4];
                if (k >= 5) B = fmaf(H[k-5], xb[5], B);
                if (k >= 6) B = fmaf(H[k-6], xb[6], B);
                if (k >= 7) B = fmaf(H[k-7], xb[7], B);
                yb[k] = A + B;
            }
            z1 = fmaf(-a1, yb[7], b0 * xb[7]);
        }
        uint32_t o[8]; for (int k = 0; k < 8; k++) o[k] = f2u(yb[k]) & 0xff;
        if (o[0]==0xfc && o[6]==0xfd && o[7]==0xfc) {
            printf("  MATCH! mask=%d%d%d%d -> [%02x,%02x,%02x,%02x,%02x,%02x,%02x,%02x]\n",
                   mask&1,(mask>>1)&1,(mask>>2)&1,(mask>>3)&1,
                   o[0],o[1],o[2],o[3],o[4],o[5],o[6],o[7]);
        }
    }
}
