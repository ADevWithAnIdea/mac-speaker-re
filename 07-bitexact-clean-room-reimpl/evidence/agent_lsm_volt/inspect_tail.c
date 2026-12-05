#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float b0 = from_bits(0x3f7d9dd7), b1 = from_bits(0xbff9c4c0), b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d), a2 = from_bits(0x3f74a04d);
    double hd[8], C1d[8], C2d[8], z1d = 0, z2d = 0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b1 * xi - (double)a1 * out + z2d;
        z2d = (double)b2 * xi - (double)a2 * out;
        hd[i] = out;
    }
    C1d[0] = 1; C1d[1] = -(double)a1; C2d[0] = 0; C2d[1] = 1;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -(double)a1 * C1d[i-1] - (double)a2 * C1d[i-2];
        C2d[i] = -(double)a1 * C2d[i-1] - (double)a2 * C2d[i-2];
    }
    float H[8], C1[8], C2[8];
    for (int i = 0; i < 8; i++) { H[i] = (float)hd[i]; C1[i] = (float)C1d[i]; C2[i] = (float)C2d[i]; }

    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32", "rb");
    fseek(fi, 0, SEEK_END); size_t bi = ftell(fi); fseek(fi, 0, SEEK_SET);
    size_t nf = bi / (2 * sizeof(float));
    float *in2 = malloc(bi); fread(in2, 1, bi, fi); fclose(fi);
    FILE *fr = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/lsm_poff.f32", "rb");
    float *ref4 = malloc(nf * 4 * sizeof(float)); fread(ref4, sizeof(float), nf * 4, fr); fclose(fr);

    for (int ch = 0; ch < 2; ch++) {
        float *x = calloc(nf, sizeof(float));
        for (size_t i = 352; i < nf; i++) x[i] = in2[(i - 352) * 2 + ch];
        float z1 = 0, z2 = 0;
        size_t diffs = 0;
        for (size_t pos = 0; pos < nf; pos += 512) {
            size_t n = (pos + 512 <= nf) ? 512 : (nf - pos);
            size_t i = 0;
            while (i + 8 <= n) {
                const float *xb = x + pos + i;
                float yb[8];
                for (int k = 0; k < 4; k++) {
                    float acc = H[k] * xb[0];
                    for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], xb[j], acc);
                    acc = fmaf(C1[k], z1, acc);
                    acc = fmaf(C2[k], z2, acc);
                    acc = acc + 0.0f;
                    yb[k] = acc;
                }
                for (int k = 4; k < 8; k++) {
                    float A = H[k] * xb[0];
                    A = fmaf(H[k-1], xb[1], A);
                    A = fmaf(H[k-2], xb[2], A);
                    A = fmaf(H[k-3], xb[3], A);
                    A = fmaf(C1[k], z1, A);
                    float B = H[k-4] * xb[4];
                    B = fmaf(C2[k], z2, B);
                    if (k >= 5) B = fmaf(H[k-5], xb[5], B);
                    if (k >= 6) B = fmaf(H[k-6], xb[6], B);
                    if (k >= 7) B = fmaf(H[k-7], xb[7], B);
                    yb[k] = A + B;
                }
                for (int k = 0; k < 8; k++) {
                    float r = ref4[(pos + i + k) * 4 + ch];
                    if (bits(yb[k]) != bits(r)) {
                        diffs++;
                        printf("ch%d 8W diff idx=%zu (lane %d): pred=%08x ref=%08x\n", ch, pos+i+k, k, bits(yb[k]), bits(r));
                    }
                }
                z1 = fmaf(-a1, yb[7], fmaf(-a2, yb[6], fmaf(b1, xb[7], b2 * xb[6])));
                z2 = fmaf(-a2, yb[7], b2 * xb[7]);
                i += 8;
            }
            if (i < n) {
                printf("ch%d TAIL at pos=%zu i=%zu n=%zu (rem=%zu): z1=%08x z2=%08x\n", ch, pos, i, n, n-i, bits(z1), bits(z2));
            }
            while (i + 4 <= n) {
                const float *xb = x + pos + i;
                float yb[4];
                for (int k = 0; k < 4; k++) {
                    float acc = H[k] * xb[0];
                    for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], xb[j], acc);
                    acc = fmaf(C1[k], z1, acc);
                    acc = fmaf(C2[k], z2, acc);
                    yb[k] = acc;
                    float r = ref4[(pos + i + k) * 4 + ch];
                    printf("  4W idx=%zu k=%d: pred=%08x ref=%08x x=%08x\n", pos+i+k, k, bits(yb[k]), bits(r), bits(xb[k]));
                    if (bits(yb[k]) != bits(r)) diffs++;
                }
                z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
                z2 = fmaf(-a2, yb[3], b2 * xb[3]);
                i += 4;
            }
            while (i < n) {
                float xi = x[pos + i];
                float out = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
                z2 = fmaf(b2, xi, -a2 * out);
                float r = ref4[(pos + i) * 4 + ch];
                printf("  1W idx=%zu: pred=%08x ref=%08x x=%08x\n", pos+i, bits(out), bits(r), bits(xi));
                if (bits(out) != bits(r)) diffs++;
                i++;
            }
        }
        printf("ch%d TOTAL diffs = %zu\n", ch, diffs);
        free(x);
    }
    free(in2); free(ref4);
    return 0;
}
