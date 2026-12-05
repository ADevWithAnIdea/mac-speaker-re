#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static void test_desamp(int P, int D, int n_imp) {
    float h[64];
    for (int i = 0; i < P; i++) h[i] = (float)(sin(0.375 * M_PI * (i - P/2) + 0.1) * 0.25 + 0.01 * (i+1));
    float x[600]; memset(x, 0, sizeof(x));
    for (int k = 0; k < n_imp; k++) x[200 + k] = (float)sin(1.3 * (k + 1));

    float ref[256]; memset(ref, 0, sizeof(ref));
    for (int i = 0; i < 256; i++)
        vDSP_desamp(x + 2*i, D, h, ref + i, 1, P);

    printf("vDSP_desamp(P=%d, D=%d, n_imp=%d):", P, D, n_imp);
    int bss[] = {2, 3, 4, 8, 15, 16, 256};
    for (int bi = 0; bi < 7; bi++) {
        int bs = bss[bi];
        float out[256]; memset(out, 0, sizeof(out));
        for (int pos = 0; pos < 256; pos += bs) {
            int n = (pos + bs <= 256) ? bs : 256 - pos;
            vDSP_desamp(x + 2*pos, D, h, out + pos, n, P);
        }
        int d = 0;
        for (int i = 0; i < 256; i++) if (f2u(out[i]) != f2u(ref[i])) d++;
        printf(" bs%d=%d", bs, d);
    }
    printf("\n");
}

static void test_conv(int P, int n_imp) {
    float h[64];
    for (int i = 0; i < P; i++) h[i] = (float)(sin(0.375 * M_PI * (i - P/2) + 0.1) * 0.25 + 0.01 * (i+1));
    float x[600]; memset(x, 0, sizeof(x));
    for (int k = 0; k < n_imp; k++) x[100 + k] = (float)sin(1.3 * (k + 1));

    float ref[256]; memset(ref, 0, sizeof(ref));
    for (int i = 0; i < 256; i++)
        vDSP_conv(x + i, 1, h, 1, ref + i, 1, 1, P);

    printf("vDSP_conv  (P=%d, n_imp=%d):     ", P, n_imp);
    int bss[] = {2, 3, 4, 8, 15, 16, 256};
    for (int bi = 0; bi < 7; bi++) {
        int bs = bss[bi];
        float out[256]; memset(out, 0, sizeof(out));
        for (int pos = 0; pos < 256; pos += bs) {
            int n = (pos + bs <= 256) ? bs : 256 - pos;
            vDSP_conv(x + pos, 1, h, 1, out + pos, 1, n, P);
        }
        int d = 0;
        for (int i = 0; i < 256; i++) if (f2u(out[i]) != f2u(ref[i])) d++;
        printf(" bs%d=%d", bs, d);
    }
    printf("\n");
}

int main(void) {
    test_desamp(49, 2, 1);
    test_desamp(49, 2, 4);
    test_desamp(49, 2, 100);
    test_desamp(48, 2, 100);
    test_desamp(25, 1, 100);
    test_conv(25, 1);
    test_conv(25, 2);
    test_conv(25, 3);
    test_conv(25, 4);
    test_conv(25, 100);
    test_conv(24, 4);
    test_conv(24, 100);
    test_conv(49, 4);
    test_conv(49, 100);
    return 0;
}
