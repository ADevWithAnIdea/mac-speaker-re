#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t rng = 0x13579bdfu;
static float randf(void) {
    uint32_t x = rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng = x;
    return ((float)(int32_t)x) * 0x1.0p-31f;
}

int main(void) {
    double coeffs[20] = {
        0.131106439916626,  0.262212879833252,  0.131106439916626, -0.747789178258504,  0.272214937925007,
        0.854080685463467, -1.708161370926934,  0.854080685463467, -1.682150615014474,  0.734172126839394,
        0.067455273889072,  0.134910547778144,  0.067455273889072, -1.142980502539901,  0.412801598096189,
        0.923456789123456, -1.456789123456789,  0.654321987654321, -1.321098765432109,  0.543210987654321
    };

    float *Xbuf = aligned_alloc(64, 1024 * sizeof(float));
    float *Ybuf = aligned_alloc(64, 1024 * sizeof(float));
    float *Yref = aligned_alloc(64, 1024 * sizeof(float));
    float *Yn1  = aligned_alloc(64, 1024 * sizeof(float));
    for (int i = 0; i < 1024; i++) Xbuf[i] = randf();

    /* 1. Check alignment matrix (X offset 0..3 x Y offset 0..3) vs aligned N=64 and vs N=1! */
    printf("=== 1. Alignment matrix (M=1 and M=3, N=64) ===\n");
    for (int M = 1; M <= 3; M += 2) {
        vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, M);
        float d[16];
        printf("M=%d:\n", M);
        for (int ox = 0; ox < 4; ox++) {
            for (int oy = 0; oy < 4; oy++) {
                /* Copy data so exact same input floats start at Xbuf+ox */
                float Xloc[80] __attribute__((aligned(64)));
                float Yloc[80] __attribute__((aligned(64)));
                memcpy(Xloc + ox, Xbuf, 64 * 4);
                memset(d, 0, sizeof(d));
                vDSP_biquad(st, d, Xloc + ox, 1, Yloc + oy, 1, 64);

                /* Compare vs aligned (ox=0, oy=0) */
                memset(d, 0, sizeof(d));
                vDSP_biquad(st, d, Xbuf, 1, Yref, 1, 64);
                /* Compare vs N=1 scalar */
                memset(d, 0, sizeof(d));
                for (int i = 0; i < 64; i++) vDSP_biquad(st, d, Xbuf + i, 1, Yn1 + i, 1, 1);

                int d_al = 0, d_sc = 0;
                for (int i = 0; i < 64; i++) {
                    if (f2u(Yloc[oy + i]) != f2u(Yref[i])) d_al++;
                    if (f2u(Yloc[oy + i]) != f2u(Yn1[i])) d_sc++;
                }
                /* Also check if it matches running (4-oy)%4 scalar then aligned blocks! */
                printf("  (ox=%d,oy=%d): vs_aligned=%2d vs_scalar=%2d\n", ox, oy, d_al, d_sc);
            }
        }
        vDSP_biquad_DestroySetup(st);
    }

    /* 2. Check if M=2, 3, 4 equals cascading M=1 sections one-by-one! */
    printf("\n=== 2. Does M sections == cascading M=1 sections (for N=64 aligned and N=1)? ===\n");
    for (int M = 2; M <= 4; M++) {
        vDSP_biquad_Setup stM = vDSP_biquad_CreateSetup(coeffs, M);
        float dM[16] = {0};
        vDSP_biquad(stM, dM, Xbuf, 1, Yref, 1, 64);

        /* Cascade M=1 setups one-by-one on full N=64 */
        float tmpA[64] __attribute__((aligned(64)));
        float tmpB[64] __attribute__((aligned(64)));
        memcpy(tmpA, Xbuf, 64 * 4);
        for (int s = 0; s < M; s++) {
            vDSP_biquad_Setup st1 = vDSP_biquad_CreateSetup(coeffs + s * 5, 1);
            float d1[4] = {0};
            vDSP_biquad(st1, d1, tmpA, 1, tmpB, 1, 64);
            memcpy(tmpA, tmpB, 64 * 4);
            vDSP_biquad_DestroySetup(st1);
        }
        int d_casc = 0;
        for (int i = 0; i < 64; i++) if (f2u(tmpA[i]) != f2u(Yref[i])) d_casc++;

        /* Also cascade M=1 on 4-sample blocks (chunk=4)! */
        float d1s[4][4] = {{0}};
        vDSP_biquad_Setup st1s[4];
        for (int s = 0; s < M; s++) st1s[s] = vDSP_biquad_CreateSetup(coeffs + s * 5, 1);
        for (int off = 0; off < 64; off += 4) {
            float bA[4] __attribute__((aligned(16))), bB[4] __attribute__((aligned(16)));
            memcpy(bA, Xbuf + off, 16);
            for (int s = 0; s < M; s++) {
                vDSP_biquad(st1s[s], d1s[s], bA, 1, bB, 1, 4);
                memcpy(bA, bB, 16);
            }
            memcpy(tmpB + off, bA, 16);
        }
        int d_casc4 = 0;
        for (int i = 0; i < 64; i++) if (f2u(tmpB[i]) != f2u(Yref[i])) d_casc4++;

        /* Also check N=1 scalar: does M sections == cascading M=1 setups? */
        memset(dM, 0, sizeof(dM));
        for (int i = 0; i < 64; i++) vDSP_biquad(stM, dM, Xbuf + i, 1, Yn1 + i, 1, 1);
        memset(d1s, 0, sizeof(d1s));
        int d_sc_casc = 0;
        for (int i = 0; i < 64; i++) {
            float v = Xbuf[i], o;
            for (int s = 0; s < M; s++) {
                vDSP_biquad(st1s[s], d1s[s], &v, 1, &o, 1, 1);
                v = o;
            }
            if (f2u(v) != f2u(Yn1[i])) d_sc_casc++;
        }

        for (int s = 0; s < M; s++) vDSP_biquad_DestroySetup(st1s[s]);
        vDSP_biquad_DestroySetup(stM);
        printf("  M=%d: full_cascade=%d  chunk4_cascade=%d  scalar_cascade=%d\n",
               M, d_casc, d_casc4, d_sc_casc);
    }

    /* 3. Check exact N=1 scalar FMA order for M=1! */
    printf("\n=== 3. Exact N=1 scalar FMA order (M=1, 1024 samples) ===\n");
    {
        vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, 1);
        float d[4] = {0};
        for (int i = 0; i < 1024; i++) vDSP_biquad(st, d, Xbuf + i, 1, Yn1 + i, 1, 1);

        float b0 = (float)coeffs[0], b1 = (float)coeffs[1], b2 = (float)coeffs[2];
        float a1 = (float)coeffs[3], a2 = (float)coeffs[4];
        /* Try multiple DF-I evaluation orders (f32 with/without fma, f64)! */
        for (int mode = 0; mode < 8; mode++) {
            float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            int diffs = 0;
            for (int i = 0; i < 1024; i++) {
                float x = Xbuf[i], y = 0;
                if (mode == 0) /* no fma, left-to-right */
                    y = ((((b0*x) + (b1*x1)) + (b2*x2)) - (a1*y1)) - (a2*y2);
                else if (mode == 1) /* fma chain b0..b2..-a1..-a2 */
                    y = fmaf(-a2, y2, fmaf(-a1, y1, fmaf(b2, x2, fmaf(b1, x1, b0 * x))));
                else if (mode == 2) /* fma chain b2..b1..b0..-a2..-a1 */
                    y = fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b0, x, fmaf(b1, x1, b2 * x2))));
                else if (mode == 3) /* fma: (b0*x + b1*x1 + b2*x2) - (a1*y1 + a2*y2) */
                    y = fmaf(b2, x2, fmaf(b1, x1, b0 * x)) - fmaf(a2, y2, a1 * y1);
                else if (mode == 4) /* fma: b0*x + (b1*x1 + b2*x2 - a1*y1 - a2*y2) */
                    y = fmaf(b0, x, fmaf(b1, x1, fmaf(b2, x2, fmaf(-a1, y1, -a2 * y2))));
                else if (mode == 5) /* fma: (b0*x + b1*x1) + (b2*x2 - a1*y1 - a2*y2) */
                    y = fmaf(b0, x, b1 * x1) + fmaf(b2, x2, fmaf(-a1, y1, -a2 * y2));
                else if (mode == 6) /* double precision! */
                    y = (float)(coeffs[0]*(double)x + coeffs[1]*(double)x1 + coeffs[2]*(double)x2
                              - coeffs[3]*(double)y1 - coeffs[4]*(double)y2);
                else /* fma: fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b2, x2, fmaf(b1, x1, b0*x)))) */
                    y = fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b2, x2, fmaf(b1, x1, b0 * x))));
                if (f2u(y) != f2u(Yn1[i])) diffs++;
                x2 = x1; x1 = x; y2 = y1; y1 = y;
            }
            printf("  mode %d: diffs = %d / 1024\n", mode, diffs);
        }
        vDSP_biquad_DestroySetup(st);
    }

    free(Xbuf); free(Ybuf); free(Yref); free(Yn1);
    return 0;
}
