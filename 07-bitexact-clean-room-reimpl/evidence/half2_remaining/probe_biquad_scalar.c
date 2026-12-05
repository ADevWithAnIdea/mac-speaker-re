#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t rng = 0x2468ace0u;
static float randf(void) {
    uint32_t x = rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng = x;
    return ((float)(int32_t)x) * 0x1.0p-31f;
}

/* Brute-force ALL 120 permutations of 5-term FMA chain + common binary trees for N=1! */
static void swap_int(int *a, int *b) { int t = *a; *a = *b; *b = t; }

int main(void) {
    double coeffs[5] = {
        0.131106439916626,  0.262212879833252,  0.131106439916626, -0.747789178258504,  0.272214937925007
    };
    vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, 1);

    /* 1. Test N=1 on 1024 independent random (x, x1, x2, y1, y2) states (no feedback error accumulation!) */
    const int T = 1024;
    float xs[1024], ds[1024][4], ys[1024];
    for (int i = 0; i < T; i++) {
        xs[i] = randf();
        for (int k = 0; k < 4; k++) ds[i][k] = randf();
        float dtmp[4];
        memcpy(dtmp, ds[i], 16);
        vDSP_biquad(st, dtmp, &xs[i], 1, &ys[i], 1, 1);
    }

    float c[5] = {
        (float)coeffs[0], (float)coeffs[1], (float)coeffs[2],
        -(float)coeffs[3], -(float)coeffs[4]
    };

    /* Test all 120 permutations of sequential FMA chain: fma(c[p4], v[p4], fma(..., c[p0]*v[p0])) */
    int p[5] = {0, 1, 2, 3, 4};
    /* Heap's algorithm or nested loops */
    int best_chain = T;
    int best_p[5] = {0};
    for (int a = 0; a < 5; a++)
    for (int b = 0; b < 5; b++) if (b != a)
    for (int c_ = 0; c_ < 5; c_++) if (c_ != a && c_ != b)
    for (int d_ = 0; d_ < 5; d_++) if (d_ != a && d_ != b && d_ != c_) {
        int e = 10 - a - b - c_ - d_;
        int diffs = 0;
        for (int i = 0; i < T; i++) {
            float v[5] = {xs[i], ds[i][1], ds[i][0], ds[i][3], ds[i][2]};
            float acc = c[a] * v[a];
            acc = fmaf(c[b], v[b], acc);
            acc = fmaf(c[c_], v[c_], acc);
            acc = fmaf(c[d_], v[d_], acc);
            acc = fmaf(c[e], v[e], acc);
            if (f2u(acc) != f2u(ys[i])) diffs++;
        }
        if (diffs < best_chain) {
            best_chain = diffs;
            best_p[0]=a; best_p[1]=b; best_p[2]=c_; best_p[3]=d_; best_p[4]=e;
        }
        if (diffs == 0) {
            printf("EXACT 0/1024 FMA CHAIN: (%d, %d, %d, %d, %d)\n", a, b, c_, d_, e);
        }
    }
    printf("Best FMA chain: (%d,%d,%d,%d,%d) diffs = %d / %d\n",
           best_p[0], best_p[1], best_p[2], best_p[3], best_p[4], best_chain, T);

    /* Also test all 2+3 split trees: fma(c[a],v[a], c[b]*v[b]) + fma(c[c_],v[c_], fma(c[d_],v[d_], c[e]*v[e])) */
    int best_tree = T;
    for (int a = 0; a < 5; a++)
    for (int b = 0; b < 5; b++) if (b != a)
    for (int c_ = 0; c_ < 5; c_++) if (c_ != a && c_ != b)
    for (int d_ = 0; d_ < 5; d_++) if (d_ != a && d_ != b && d_ != c_) {
        int e = 10 - a - b - c_ - d_;
        int diffs = 0;
        for (int i = 0; i < T; i++) {
            float v[5] = {xs[i], ds[i][1], ds[i][0], ds[i][3], ds[i][2]};
            float A = fmaf(c[b], v[b], c[a] * v[a]);
            float B = fmaf(c[e], v[e], fmaf(c[d_], v[d_], c[c_] * v[c_]));
            if (f2u(A + B) != f2u(ys[i])) diffs++;
        }
        if (diffs < best_tree) best_tree = diffs;
        if (diffs == 0) {
            printf("EXACT 0/1024 2+3 TREE: (%d,%d) + (%d,%d,%d)\n", a, b, c_, d_, e);
        }
    }
    printf("Best 2+3 tree diffs = %d / %d\n", best_tree, T);

    /* Test 1+2+2 trees: c[a]*v[a] + (fma(c[b],v[b],c[c_]*v[c_]) + fma(c[d_],v[d_],c[e]*v[e])) */
    for (int a = 0; a < 5; a++)
    for (int b = 0; b < 5; b++) if (b != a)
    for (int c_ = 0; c_ < 5; c_++) if (c_ != a && c_ != b)
    for (int d_ = 0; d_ < 5; d_++) if (d_ != a && d_ != b && d_ != c_) {
        int e = 10 - a - b - c_ - d_;
        int diffs = 0;
        for (int i = 0; i < T; i++) {
            float v[5] = {xs[i], ds[i][1], ds[i][0], ds[i][3], ds[i][2]};
            float p1 = fmaf(c[b], v[b], c[c_] * v[c_]);
            float p2 = fmaf(c[d_], v[d_], c[e] * v[e]);
            float y = fmaf(c[a], v[a], p1 + p2);
            if (f2u(y) != f2u(ys[i])) diffs++;
        }
        if (diffs == 0) {
            printf("EXACT 0/1024 fma(a, p1+p2): a=%d p1=(%d,%d) p2=(%d,%d)\n", a, b, c_, d_, e);
        }
    }

    /* 2. Verify alignment prologue hypothesis for oy = 1, 2, 3! */
    printf("\n=== 2. Verify oy alignment prologue hypothesis ===\n");
    float Xbuf[80] __attribute__((aligned(64)));
    float Ybuf[80] __attribute__((aligned(64)));
    float Yref[80] __attribute__((aligned(64)));
    for (int i = 0; i < 80; i++) Xbuf[i] = randf();
    for (int oy = 0; oy < 4; oy++) {
        float d1[4] = {0}, d2[4] = {0};
        vDSP_biquad(st, d1, Xbuf, 1, Ybuf + oy, 1, 64);

        /* Hypothesis: run pro = (4 - oy) & 3 scalar samples, then aligned block! */
        int pro = (4 - oy) & 3;
        for (int i = 0; i < pro; i++) vDSP_biquad(st, d2, Xbuf + i, 1, Yref + i, 1, 1);
        vDSP_biquad(st, d2, Xbuf + pro, 1, Yref + pro, 1, 64 - pro); /* Yref+pro? Wait Yref+pro is aligned only if pro==0! Copy to aligned! */
        float Ytmp[64] __attribute__((aligned(64)));
        vDSP_biquad(st, d2, Xbuf + pro, 1, Ytmp, 1, 64 - pro); /* oops d2 already modified, redo cleanly */
        memset(d2, 0, sizeof(d2));
        for (int i = 0; i < pro; i++) vDSP_biquad(st, d2, Xbuf + i, 1, Yref + i, 1, 1);
        vDSP_biquad(st, d2, Xbuf + pro, 1, Ytmp, 1, 64 - pro);
        memcpy(Yref + pro, Ytmp, (64 - pro) * 4);

        int diffs = 0;
        for (int i = 0; i < 64; i++) if (f2u(Ybuf[oy + i]) != f2u(Yref[i])) diffs++;
        printf("  oy=%d (pro=%d scalar then aligned): diffs = %d / 64\n", oy, pro, diffs);
    }

    vDSP_biquad_DestroySetup(st);
    return 0;
}
