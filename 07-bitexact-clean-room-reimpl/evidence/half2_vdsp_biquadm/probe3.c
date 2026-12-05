#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

static void fill_coeffs(double *coeffs, size_t n_sec, size_t n_ch) {
    for (size_t s = 0; s < n_sec; s++) {
        for (size_t c = 0; c < n_ch; c++) {
            double f0 = 80.0 + 37.3 * (double)s + 19.7 * (double)c;
            double fs = 48000.0;
            double w0 = 2.0 * M_PI * f0 / fs;
            double Q = 4.0 + 0.7 * (double)s + 0.3 * (double)c;
            double A = 1.4142135623730951 + 0.05 * (double)s - 0.03 * (double)c;
            double alpha = sin(w0) / (2.0 * Q);
            double a0 = 1.0 + alpha / A;
            double b0 = (1.0 + alpha * A) / a0;
            double b1 = (-2.0 * cos(w0)) / a0;
            double b2 = (1.0 - alpha * A) / a0;
            double a1 = (-2.0 * cos(w0)) / a0;
            double a2 = (1.0 - alpha / A) / a0;
            double *dst = coeffs + (s * n_ch + c) * 5;
            dst[0] = b0; dst[1] = b1; dst[2] = b2; dst[3] = a1; dst[4] = a2;
        }
    }
}

static void run_vdsp(const double *coeffs, size_t n_sec, size_t n_ch,
                     float **in_ch, float **out_ch, size_t n_frames, size_t bs) {
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, n_sec, n_ch);
    const float *ins[16];
    float *outs[16];
    for (size_t off = 0; off < n_frames; off += bs) {
        size_t m = (off + bs <= n_frames) ? bs : (n_frames - off);
        for (size_t c = 0; c < n_ch; c++) {
            ins[c] = in_ch[c] + off;
            outs[c] = out_ch[c] + off;
        }
        vDSP_biquadm(setup, ins, 1, outs, 1, m);
    }
    vDSP_biquadm_DestroySetup(setup);
}

/* Multi-section TDF2_FMA_A */
static void run_tdf2_fma_a(const double *coeffs, size_t n_sec, size_t n_ch,
                           float **in_ch, float **out_ch, size_t n_frames) {
    float s1[32][16] = {{0}}, s2[32][16] = {{0}};
    for (size_t c = 0; c < n_ch; c++) {
        for (size_t i = 0; i < n_frames; i++) {
            float x = in_ch[c][i];
            for (size_t s = 0; s < n_sec; s++) {
                const double *p = coeffs + (s * n_ch + c) * 5;
                float b0 = (float)p[0], b1 = (float)p[1], b2 = (float)p[2];
                float a1 = (float)p[3], a2 = (float)p[4];
                float y = fmaf(b0, x, s1[s][c]);
                s1[s][c] = fmaf(-a1, y, fmaf(b1, x, s2[s][c]));
                s2[s][c] = fmaf(-a2, y, b2 * x);
                x = y;
            }
            out_ch[c][i] = x;
        }
    }
}

/* Exhaustive 5-term DF-I FMA/add orderings and TDF-II / DF-II variants for bs=1 */
/* In DF-I, we have 5 terms: t0 = b0*x, t1 = b1*x1, t2 = b2*x2, t3 = (-a1)*y1, t4 = (-a2)*y2.
 * Notice: in any linear chain of 4 FMAs starting from a base product t[p0],
 * there are 5! = 120 permutations of (p0, p1, p2, p3, p4) where:
 *   acc = prod(p0)
 *   acc = fmaf(c[p1], v[p1], acc)
 *   acc = fmaf(c[p2], v[p2], acc)
 *   acc = fmaf(c[p3], v[p3], acc)
 *   acc = fmaf(c[p4], v[p4], acc)
 * We can ALSO test binary trees (e.g. (fma(A,B)+fma(C,D))+E, or fma(E, fma(A,B)+fma(C,D)), etc.)
 * and negated subtraction: -(a1*y1) vs (-a1)*y1, and non-FMA combinations.
 */
static int test_df1_chain(const double *c5, const float *in, const float *ref, size_t n,
                          const int perm[5], int use_sub_mask) {
    float coef[5] = { (float)c5[0], (float)c5[1], (float)c5[2], -(float)c5[3], -(float)c5[4] };
    float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    int diffs = 0;
    for (size_t i = 0; i < n; i++) {
        float x = in[i];
        float val[5] = { x, x1, x2, y1, y2 };
        int p0 = perm[0];
        float acc;
        if ((use_sub_mask & 1) && p0 >= 3) acc = -((-coef[p0]) * val[p0]);
        else acc = coef[p0] * val[p0];
        for (int k = 1; k < 5; k++) {
            int pk = perm[k];
            int mode = (use_sub_mask >> k) & 1; /* 0 = fma, 1 = non-fma add */
            if (mode == 0) {
                acc = fmaf(coef[pk], val[pk], acc);
            } else {
                acc = acc + coef[pk] * val[pk];
            }
        }
        if (f2u(acc) != f2u(ref[i])) diffs++;
        x2 = x1; x1 = x; y2 = y1; y1 = acc;
    }
    return diffs;
}

static int test_df1_trees(const double *c5, const float *in, const float *ref, size_t n) {
    float b0 = (float)c5[0], b1 = (float)c5[1], b2 = (float)c5[2];
    float a1 = (float)c5[3], a2 = (float)c5[4];
    float coef[5] = { b0, b1, b2, -a1, -a2 };
    const char *names[5] = {"b0*x", "b1*x1", "b2*x2", "-a1*y1", "-a2*y2"};

    /* 1. All 120 linear chains x 16 fma/non-fma masks */
    int perm[5] = {0, 1, 2, 3, 4};
    int found = 0;
    /* Heap's / next_permutation */
    while (1) {
        for (int mask = 0; mask < 32; mask++) {
            if (test_df1_chain(c5, in, ref, n, perm, mask) == 0) {
                printf("  DF1_CHAIN MATCH: base=%s", names[perm[0]]);
                for (int k = 1; k < 5; k++) {
                    printf(" %s %s", ((mask >> k) & 1) ? "+" : "fma+", names[perm[k]]);
                }
                printf(" (mask=0x%x)\n", mask);
                found++;
                if (found >= 10) return found;
            }
        }
        /* next_permutation */
        int i = 3;
        while (i >= 0 && perm[i] >= perm[i + 1]) i--;
        if (i < 0) break;
        int j = 4;
        while (perm[j] <= perm[i]) j--;
        int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        for (int l = i + 1, r = 4; l < r; l++, r--) {
            t = perm[l]; perm[l] = perm[r]; perm[r] = t;
        }
    }

    /* 2. Test 2-branch trees: (tA + tB) where tA is a 3-term FMA chain and tB is a 2-term FMA chain,
     *    and (tA + tB) where tA is 2-term, tB is 2-term, then fma(t5, tA+tB) */
    int p[5] = {0, 1, 2, 3, 4};
    while (1) {
        /* 3+2 split: A = fma(p2, fma(p1, p0)), B = fma(p4, p3) */
        for (int variant = 0; variant < 6; variant++) {
            float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            int diffs = 0;
            for (size_t i = 0; i < n; i++) {
                float x = in[i];
                float v[5] = { x, x1, x2, y1, y2 };
                float y = 0;
                if (variant == 0) {
                    float A = fmaf(coef[p[2]], v[p[2]], fmaf(coef[p[1]], v[p[1]], coef[p[0]] * v[p[0]]));
                    float B = fmaf(coef[p[4]], v[p[4]], coef[p[3]] * v[p[3]]);
                    y = A + B;
                } else if (variant == 1) {
                    float A = fmaf(coef[p[1]], v[p[1]], coef[p[0]] * v[p[0]]);
                    float B = fmaf(coef[p[3]], v[p[3]], coef[p[2]] * v[p[2]]);
                    y = fmaf(coef[p[4]], v[p[4]], A + B);
                } else if (variant == 2) {
                    float A = fmaf(coef[p[1]], v[p[1]], coef[p[0]] * v[p[0]]);
                    float B = fmaf(coef[p[3]], v[p[3]], coef[p[2]] * v[p[2]]);
                    y = (A + B) + coef[p[4]] * v[p[4]];
                } else if (variant == 3) {
                    /* TDF2 with various s1/s2 orders? Wait, let's test TDF2 separately */
                    float A = coef[p[0]] * v[p[0]] + coef[p[1]] * v[p[1]];
                    float B = fmaf(coef[p[3]], v[p[3]], coef[p[2]] * v[p[2]]);
                    y = fmaf(coef[p[4]], v[p[4]], A + B);
                } else if (variant == 4) {
                    /* fma(p4, fma(p3, (p0+p1)+p2)) */
                    float A = fmaf(coef[p[2]], v[p[2]], coef[p[0]] * v[p[0]] + coef[p[1]] * v[p[1]]);
                    float B = fmaf(coef[p[4]], v[p[4]], coef[p[3]] * v[p[3]]);
                    y = A + B;
                } else {
                    /* (p0*v0 + p1*v1) + (p2*v2 + p3*v3) + p4*v4 */
                    float A = coef[p[0]] * v[p[0]] + coef[p[1]] * v[p[1]];
                    float B = coef[p[2]] * v[p[2]] + coef[p[3]] * v[p[3]];
                    y = (A + B) + coef[p[4]] * v[p[4]];
                }
                if (f2u(y) != f2u(ref[i])) { diffs++; break; }
                x2 = x1; x1 = x; y2 = y1; y1 = y;
            }
            if (diffs == 0) {
                printf("  DF1_TREE MATCH var=%d: (%s, %s, %s, %s, %s)\n",
                       variant, names[p[0]], names[p[1]], names[p[2]], names[p[3]], names[p[4]]);
                found++;
                if (found >= 10) return found;
            }
        }
        int i = 3;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i < 0) break;
        int j = 4;
        while (p[j] <= p[i]) j--;
        int t = p[i]; p[i] = p[j]; p[j] = t;
        for (int l = i + 1, r = 4; l < r; l++, r--) {
            t = p[l]; p[l] = p[r]; p[r] = t;
        }
    }
    return found;
}

/* Exhaustive DF-II variants */
static int test_df2_all(const double *c5, const float *in, const float *ref, size_t n) {
    float b0 = (float)c5[0], b1 = (float)c5[1], b2 = (float)c5[2];
    float a1 = (float)c5[3], a2 = (float)c5[4];
    int found = 0;
    /* w variants (8), y variants (12) */
    for (int wv = 0; wv < 12; wv++) {
        for (int yv = 0; yv < 12; yv++) {
            float z1 = 0, z2 = 0;
            int diffs = 0;
            for (size_t i = 0; i < n; i++) {
                float x = in[i], w = 0, y = 0;
                switch (wv) {
                    case 0: w = fmaf(-a1, z1, fmaf(-a2, z2, x)); break;
                    case 1: w = fmaf(-a2, z2, fmaf(-a1, z1, x)); break;
                    case 2: w = x + fmaf(-a1, z1, -a2 * z2); break;
                    case 3: w = x + fmaf(-a2, z2, -a1 * z1); break;
                    case 4: w = x - fmaf(a1, z1, a2 * z2); break;
                    case 5: w = x - fmaf(a2, z2, a1 * z1); break;
                    case 6: w = (x - a1 * z1) - a2 * z2; break;
                    case 7: w = (x - a2 * z2) - a1 * z1; break;
                    case 8: w = x - (a1 * z1 + a2 * z2); break;
                    case 9: w = fmaf(-a1, z1, x) - a2 * z2; break;
                    case 10: w = fmaf(-a2, z2, x) - a1 * z1; break;
                    case 11: w = fmaf(-a1, z1, x - a2 * z2); break;
                }
                switch (yv) {
                    case 0: y = fmaf(b0, w, fmaf(b1, z1, b2 * z2)); break;
                    case 1: y = fmaf(b0, w, fmaf(b2, z2, b1 * z1)); break;
                    case 2: y = fmaf(b1, z1, fmaf(b0, w, b2 * z2)); break;
                    case 3: y = fmaf(b1, z1, fmaf(b2, z2, b0 * w)); break;
                    case 4: y = fmaf(b2, z2, fmaf(b0, w, b1 * z1)); break;
                    case 5: y = fmaf(b2, z2, fmaf(b1, z1, b0 * w)); break;
                    case 6: y = (b0 * w + b1 * z1) + b2 * z2; break;
                    case 7: y = (b0 * w + b2 * z2) + b1 * z1; break;
                    case 8: y = b0 * w + (b1 * z1 + b2 * z2); break;
                    case 9: y = fmaf(b0, w, b1 * z1) + b2 * z2; break;
                    case 10: y = fmaf(b1, z1, b0 * w) + b2 * z2; break;
                    case 11: y = b0 * w + fmaf(b1, z1, b2 * z2); break;
                }
                if (f2u(y) != f2u(ref[i])) { diffs++; break; }
                z2 = z1; z1 = w;
            }
            if (diffs == 0) {
                printf("  DF2 MATCH: wv=%d yv=%d\n", wv, yv);
                found++;
            }
        }
    }
    return found;
}

/* Exhaustive TDF-II variants */
static int test_tdf2_all(const double *c5, const float *in, const float *ref, size_t n) {
    float b0 = (float)c5[0], b1 = (float)c5[1], b2 = (float)c5[2];
    float a1 = (float)c5[3], a2 = (float)c5[4];
    int found = 0;
    for (int yv = 0; yv < 2; yv++) {
        for (int s1v = 0; s1v < 12; s1v++) {
            for (int s2v = 0; s2v < 4; s2v++) {
                float s1 = 0, s2 = 0;
                int diffs = 0;
                for (size_t i = 0; i < n; i++) {
                    float x = in[i];
                    float y = (yv == 0) ? fmaf(b0, x, s1) : (b0 * x + s1);
                    float ns1 = 0, ns2 = 0;
                    switch (s1v) {
                        case 0: ns1 = fmaf(-a1, y, fmaf(b1, x, s2)); break;
                        case 1: ns1 = fmaf(b1, x, fmaf(-a1, y, s2)); break;
                        case 2: ns1 = s2 + fmaf(-a1, y, b1 * x); break;
                        case 3: ns1 = s2 + fmaf(b1, x, -a1 * y); break;
                        case 4: ns1 = fmaf(-a1, y, s2) + b1 * x; break;
                        case 5: ns1 = fmaf(b1, x, s2) - a1 * y; break;
                        case 6: ns1 = (b1 * x - a1 * y) + s2; break;
                        case 7: ns1 = (b1 * x + s2) - a1 * y; break;
                        case 8: ns1 = b1 * x + (s2 - a1 * y); break;
                        case 9: ns1 = fmaf(-a1, y, b1 * x + s2); break;
                        case 10: ns1 = fmaf(b1, x, s2 - a1 * y); break;
                        case 11: ns1 = s2 - fmaf(a1, y, -b1 * x); break;
                    }
                    switch (s2v) {
                        case 0: ns2 = fmaf(-a2, y, b2 * x); break;
                        case 1: ns2 = fmaf(b2, x, -a2 * y); break;
                        case 2: ns2 = b2 * x - a2 * y; break;
                        case 3: ns2 = -fmaf(a2, y, -b2 * x); break;
                    }
                    s1 = ns1; s2 = ns2;
                    if (f2u(y) != f2u(ref[i])) { diffs++; break; }
                }
                if (diffs == 0) {
                    printf("  TDF2 MATCH: yv=%d s1v=%d s2v=%d\n", yv, s1v, s2v);
                    found++;
                }
            }
        }
    }
    return found;
}

int main(void) {
    const size_t N = 512;
    float in_buf[16][512], ref_buf[16][512], my_buf[16][512];
    float *in_ptrs[16], *ref_ptrs[16], *my_ptrs[16];
    for (size_t c = 0; c < 16; c++) {
        gen_audio(in_buf[c], N, (uint32_t)(12345 + c * 997));
        in_ptrs[c] = in_buf[c];
        ref_ptrs[c] = ref_buf[c];
        my_ptrs[c] = my_buf[c];
    }

    printf("=== 1. Multi-section TDF2_FMA_A check for even C=2,4,6,8 and S=1,2,4,8,23 (bs=512 & bs=2) ===\n");
    size_t secs[] = {1, 2, 3, 4, 8, 23};
    size_t chs[] = {2, 4, 6, 8};
    double coeffs[32 * 16 * 5];
    for (size_t ci = 0; ci < 4; ci++) {
        size_t C = chs[ci];
        for (size_t si = 0; si < 6; si++) {
            size_t S = secs[si];
            fill_coeffs(coeffs, S, C);
            run_vdsp(coeffs, S, C, in_ptrs, ref_ptrs, N, 512);
            run_tdf2_fma_a(coeffs, S, C, in_ptrs, my_ptrs, N);
            int diffs = 0;
            for (size_t c = 0; c < C; c++)
                for (size_t i = 0; i < N; i++)
                    if (f2u(ref_buf[c][i]) != f2u(my_buf[c][i])) diffs++;
            printf("C=%zu S=%2zu: diffs=%d\n", C, S, diffs);
        }
    }

    printf("\n=== 2. Exhaustive search for bs=1 (C=2, S=1) ===\n");
    fill_coeffs(coeffs, 1, 2);
    run_vdsp(coeffs, 1, 2, in_ptrs, ref_ptrs, N, 1);
    int f1 = test_df1_trees(coeffs, in_buf[0], ref_buf[0], N);
    int f2 = test_df2_all(coeffs, in_buf[0], ref_buf[0], N);
    int f3 = test_tdf2_all(coeffs, in_buf[0], ref_buf[0], N);
    printf("Total matches: df1=%d df2=%d tdf2=%d\n", f1, f2, f3);

    printf("\n=== 3. C=1 block-size map (S=1, bs=1..17) ===\n");
    fill_coeffs(coeffs, 1, 1);
    float c1_outs[18][512];
    for (size_t bs = 1; bs <= 17; bs++) {
        float *pin[1] = {in_buf[0]}, *pout[1] = {c1_outs[bs]};
        run_vdsp(coeffs, 1, 1, pin, pout, N, bs);
    }
    for (size_t bs = 1; bs <= 17; bs++) {
        int d_vs_1 = 0, d_vs_8 = 0, d_vs_16 = 0;
        for (size_t i = 0; i < N; i++) {
            if (f2u(c1_outs[bs][i]) != f2u(c1_outs[1][i])) d_vs_1++;
            if (f2u(c1_outs[bs][i]) != f2u(c1_outs[8][i])) d_vs_8++;
            if (f2u(c1_outs[bs][i]) != f2u(c1_outs[16][i])) d_vs_16++;
        }
        printf("bs=%2zu: vs_bs1=%3d  vs_bs8=%3d  vs_bs16=%3d\n", bs, d_vs_1, d_vs_8, d_vs_16);
    }

    return 0;
}
