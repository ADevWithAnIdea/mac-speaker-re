#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    const int NF = 1048576;
    float *xf = malloc(NF * 4), *yf = malloc(NF * 4);
    for (int i = 0; i < NF; i++) xf[i] = u2f(0x3f780000u + i);
    int nf = NF;
    vvlog2f(yf, xf, &nf);

    /* Wait: on [-0.03125, +0.0625], remember at b=0 (r=-0.031) ALL diffs were -1 (p03 too small).
     * Let's ALSO check b=10..15 signs! And search 2D (c3, c4) on a wide box! */
    float c1 = u2f(0x3fb8aa3bu);
    float c2 = u2f(0xbf38aa2du);
    float c5 = u2f(0x3e920aa6u);

    /* First check signs of diffs in each bucket */
    {
        float c3 = u2f(0x3ef6398bu), c4 = u2f(0xbeb92d8cu);
        for (int b = 0; b < 16; b++) {
            int p_cnt = 0, n_cnt = 0;
            for (int i = b*(NF/16); i < (b+1)*(NF/16); i++) {
                float r = xf[i] - 1.0f;
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p = fmaf(r5, c5, r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1)));
                if (f2u(p) != f2u(yf[i])) {
                    /* Signed difference in p03 direction: vv2/r - p/r */
                    double d = ((double)yf[i] - (double)p) / (double)r;
                    if (d > 0) p_cnt++; else n_cnt++;
                }
            }
            printf("  b=%2d r=%+.5f: p03_need_up=%3d  p03_need_dn=%3d\n",
                   b, xf[b*(NF/16)] - 1.0f, p_cnt, n_cnt);
        }
    }

    /* 2D grid search over (u3, u4) on stride 8, then stride 1!
     * Remember u4 is NEGATIVE, so u4 + positive_delta makes c4 MORE NEGATIVE! */
    int best_d = NF;
    uint32_t bu3 = 0, bu4 = 0;
    for (int d3 = -60; d3 <= 60; d3 += 3) {
        uint32_t u3 = 0x3ef6398bu + d3;
        float c3 = u2f(u3);
        for (int d4 = -1000; d4 <= 3000; d4 += 40) {
            uint32_t u4 = 0xbeb92d8cu + d4;
            float c4 = u2f(u4);
            int d = 0;
            for (int i = 0; i < NF; i += 16) {
                float r = xf[i] - 1.0f;
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p = fmaf(r5, c5, r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1)));
                if (f2u(p) != f2u(yf[i])) { d++; if (d >= best_d) break; }
            }
            if (d < best_d) { best_d = d; bu3 = u3; bu4 = u4; }
        }
    }
    printf("\nCoarse 2D (u3, u4) stride 16: u3=0x%08x u4=0x%08x diffs=%d / %d\n", bu3, bu4, best_d, NF/16);

    /* Fine 2D (u3, u4) around (bu3, bu4) on stride 1 */
    int bd2 = NF;
    uint32_t fu3 = bu3, fu4 = bu4;
    for (int d3 = -6; d3 <= 6; d3++) {
        uint32_t u3 = bu3 + d3;
        float c3 = u2f(u3);
        for (int d4 = -100; d4 <= 100; d4 += 4) {
            uint32_t u4 = bu4 + d4;
            float c4 = u2f(u4);
            int d = 0;
            for (int i = 0; i < NF; i += 2) {
                float r = xf[i] - 1.0f;
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p = fmaf(r5, c5, r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1)));
                if (f2u(p) != f2u(yf[i])) { d++; if (d >= bd2) break; }
            }
            if (d < bd2) { bd2 = d; fu3 = u3; fu4 = u4; }
        }
    }
    /* Ultra-fine +-3 on u3, +-10 on u4, +-10 on u5 on ALL NF */
    int bd3 = NF;
    uint32_t xu2 = 0xbf38aa2du, xu3 = fu3, xu4 = fu4, xu5 = 0x3e920aa6u;
    for (int d2 = -1; d2 <= 1; d2++) {
        uint32_t u2 = 0xbf38aa2du + d2;
        for (int d3 = -3; d3 <= 3; d3++) {
            uint32_t u3 = fu3 + d3;
            for (int d4 = -12; d4 <= 12; d4++) {
                uint32_t u4 = fu4 + d4;
                int d = 0;
                float tc2 = u2f(u2), tc3 = u2f(u3), tc4 = u2f(u4);
                for (int i = 0; i < NF; i++) {
                    float r = xf[i] - 1.0f;
                    float r2 = r * r, r5 = (r2 * r2) * r;
                    float p = fmaf(r5, c5, r * fmaf(r2, fmaf(r, tc4, tc3), fmaf(r, tc2, c1)));
                    if (f2u(p) != f2u(yf[i])) { d++; if (d >= bd3) break; }
                }
                if (d < bd3) { bd3 = d; xu2 = u2; xu3 = u3; xu4 = u4; }
            }
        }
    }
    /* Also sweep u5 +-50 */
    for (int d5 = -50; d5 <= 50; d5++) {
        uint32_t u5 = 0x3e920aa6u + d5;
        float tc5 = u2f(u5);
        int d = 0;
        float tc2 = u2f(xu2), tc3 = u2f(xu3), tc4 = u2f(xu4);
        for (int i = 0; i < NF; i++) {
            float r = xf[i] - 1.0f;
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p = fmaf(r5, tc5, r * fmaf(r2, fmaf(r, tc4, tc3), fmaf(r, tc2, c1)));
            if (f2u(p) != f2u(yf[i])) { d++; if (d >= bd3) break; }
        }
        if (d < bd3) { bd3 = d; xu5 = u5; }
    }
    printf("\nULTRA-FINE RESULT on ALL 1,048,576 floats of bin 0:\n");
    printf("  c1 = 0x%08x\n", f2u(c1));
    printf("  c2 = 0x%08x\n", xu2);
    printf("  c3 = 0x%08x\n", xu3);
    printf("  c4 = 0x%08x\n", xu4);
    printf("  c5 = 0x%08x\n", xu5);
    printf("  DIFFS = %d / %d\n", bd3, NF);

    free(xf); free(yf);
    return 0;
}
