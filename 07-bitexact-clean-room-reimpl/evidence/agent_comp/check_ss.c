
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void run_lpf50_const(float gf_val, uint32_t out8[8]) {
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
    float z1 = 0.0f, yb[8];
    for (int blk = 0; blk < 1024; blk++) {
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * gf_val;
            for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], gf_val, acc);
            yb[k] = fmaf(C1[k], z1, acc);
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * gf_val;
            A = fmaf(H[k-1], gf_val, A); A = fmaf(H[k-2], gf_val, A); A = fmaf(H[k-3], gf_val, A);
            A = fmaf(C1[k], z1, A);
            float B = H[k-4] * gf_val;
            if (k >= 5) B = fmaf(H[k-5], gf_val, B);
            if (k >= 6) B = fmaf(H[k-6], gf_val, B);
            if (k >= 7) B = fmaf(H[k-7], gf_val, B);
            yb[k] = A + B;
        }
        z1 = fmaf(-a1, yb[7], b0 * gf_val);
    }
    for (int k = 0; k < 8; k++) out8[k] = f2u(yb[k]);
}

void check_ss(void) {
    // Check B1 (mk_db = 2.049999237060547, mk = 0x3fa2129e):
    // Oracle steady state: [7b, 7b, 7b, 7b, 7b, 7c, 7c, 7b]
    float mk1 = powf(10.0f, 2.049999237060547f / 20.0f);
    printf("=== B1 (mk=0x%08x), Oracle=[7b,7b,7b,7b,7b,7c,7c,7b] ===\n", f2u(mk1));
    for (int du = -2; du <= 2; du++) {
        uint32_t o8[8]; run_lpf50_const(u2f(f2u(mk1) + du), o8);
        printf("  gf=0x%08x (du=%+d): [%02x,%02x,%02x,%02x,%02x,%02x,%02x,%02x]\n",
               f2u(mk1)+du, du, o8[0]&0xff,o8[1]&0xff,o8[2]&0xff,o8[3]&0xff,o8[4]&0xff,o8[5]&0xff,o8[6]&0xff,o8[7]&0xff);
    }
    // Check B2 (mk_db = 0.6999993324279785, mk = 0x3f8abe1d):
    // Oracle steady state: [fc, fc, fc, fc, fc, fc, fd, fc]
    float mk2 = powf(10.0f, 0.6999993324279785f / 20.0f);
    printf("=== B2 (mk=0x%08x), Oracle=[fc,fc,fc,fc,fc,fc,fd,fc] ===\n", f2u(mk2));
    for (int du = -2; du <= 2; du++) {
        uint32_t o8[8]; run_lpf50_const(u2f(f2u(mk2) + du), o8);
        printf("  gf=0x%08x (du=%+d): [%02x,%02x,%02x,%02x,%02x,%02x,%02x,%02x]\n",
               f2u(mk2)+du, du, o8[0]&0xff,o8[1]&0xff,o8[2]&0xff,o8[3]&0xff,o8[4]&0xff,o8[5]&0xff,o8[6]&0xff,o8[7]&0xff);
    }
    // Now check what vDSP_conv(P=24, N=256) outputs for mk1!
    float h24[24], h24r[24], in[64+256], out[256];
    for (int i = 0; i < 24; i++) h24[i] = (float)sin(M_PI * (double)(i + 1) / 25.0);
    float sw = 0; vDSP_sve(h24, 1, &sw, 24); vDSP_vsdiv(h24, 1, &sw, h24, 1, 24);
    for (int i = 0; i < 24; i++) h24r[23 - i] = h24[i];
    for (int i = 0; i < 64+256; i++) in[i] = mk1;
    vDSP_conv(in, 1, h24r, 1, out, 1, 256, 24);
    printf("vDSP_conv(P=24, sin/25, N=256) on mk1 -> 0x%08x (du=%+d)\n", f2u(out[0]), (int)(f2u(out[0])-f2u(mk1)));
}
