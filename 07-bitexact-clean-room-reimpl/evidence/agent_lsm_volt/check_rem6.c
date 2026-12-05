#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float b0 = from_bits(0x3f7d9dd7), b1 = from_bits(0xbff9c4c0), b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d), a2 = from_bits(0x3f74a04d);
    double C1d[8], C2d[8];
    C1d[0] = 1; C1d[1] = -(double)a1; C2d[0] = 0; C2d[1] = 1;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -(double)a1 * C1d[i-1] - (double)a2 * C1d[i-2];
        C2d[i] = -(double)a1 * C2d[i-1] - (double)a2 * C2d[i-2];
    }
    float C1[8], C2[8];
    for (int i = 0; i < 8; i++) { C1[i] = (float)C1d[i]; C2[i] = (float)C2d[i]; }

    uint32_t cases[2][2] = {{0x80000006, 0x00000006}, {0x0000000b, 0x8000000b}};
    uint32_t refs[2][6] = {
        {0x80000006, 0x80000006, 0x80000005, 0x80000005, 0x80000005, 0x80000004},
        {0x0000000b, 0x0000000a, 0x0000000a, 0x0000000a, 0x00000009, 0x00000008},
    };
    for (int c = 0; c < 2; c++) {
        float z1 = from_bits(cases[c][0]), z2 = from_bits(cases[c][1]);
        printf("=== ch%d ===\n", c);
        // 8-wide directly on k=0..5
        printf("8W:  ");
        for (int k = 0; k < 4; k++) printf("%08x ", bits(fmaf(C2[k], z2, C1[k]*z1)));
        for (int k = 4; k < 6; k++) printf("%08x ", bits(C1[k]*z1 + C2[k]*z2));
        printf("\nref: ");
        for (int k = 0; k < 6; k++) printf("%08x ", refs[c][k]);
        printf("\n");
        // What about 4W + 1W where z1,z2 updated differently? No, wait:
        // What about 4W with z1 = C1[4]*z1 + C2[4]*z2 and z2 = ...?!
        // Wait: in scalar TDF-II after 4W: what are true (z1, z2) after 4 steps?
        // y[4] = z1_new, y[5] = -a1*z1_new + z2_new!
        // WAIT: z1_new = -a1*y[3] - a2*y[2] (for x=0) vs z1_new = C1[4]*z1 + C2[4]*z2!!
        float z1_mat = fmaf(C2[4], z2, C1[4]*z1);
        float z2_mat = fmaf(C2[5], z2, C1[5]*z1) - (-a1)*z1_mat; // wait
        float y2 = fmaf(C2[2], z2, C1[2]*z1), y3 = fmaf(C2[3], z2, C1[3]*z1);
        float z1_rec = fmaf(-a1, y3, -a2*y2);
        float z2_rec = -a2 * y3;
        printf("after 4W: z1_rec=%08x z2_rec=%08x | z1_mat=%08x\n", bits(z1_rec), bits(z2_rec), bits(z1_mat));
        // What if 4W is followed by 1W, OR what if it uses 8W for tail=6?!
        // Wait: in 1W starting from z1, z2 directly (no 4W):
        float s1 = z1, s2 = z2;
        printf("1W:  ");
        for (int k = 0; k < 6; k++) {
            float out = s1;
            s1 = fmaf(-a1, out, s2);
            s2 = -a2 * out;
            printf("%08x ", bits(out));
        }
        printf("\n");
    }
    return 0;
}
