#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void probe_v0_init_and_vgen_step(void) {
    printf("=== 1. v0 INIT (mul+add vs fmaf) & vgen step ===\n");
    float *ones = aligned_alloc(64, 256 * sizeof(float));
    float *out0 = aligned_alloc(64, 256 * sizeof(float));
    float *out1 = aligned_alloc(64, 256 * sizeof(float));
    for (int i = 0; i < 256; i++) ones[i] = 1.0f;

    // Pick S, B where fmaf(3.0f, B, S) != S + (3.0f * B)
    uint64_t rng = 0x987654321ULL;
    int m2_mul=0, m2_fma=0, ma2_mul=0, ma2_fma=0, vg_mul=0, vg_fma=0;
    int vg_step_div=0, vg_step_rcp=0, vg_step_dbl=0;
    int m2_3b_add=0; // what if 3*B is computed as B + 2*B? (same as 3.0f*B in IEEE754? Wait: B+2B rounds once, 3*B rounds once, identical!)

    for (int t = 0; t < 2000; t++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        float S = u2f(0x3e000000u | (uint32_t)(rng & 0x01ffffffu));
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        float B = u2f(0x3c000000u | (uint32_t)(rng & 0x01ffffffu));

        // vrampmul2 N=4
        float s = S;
        vDSP_vrampmul2(ones, ones, 1, &s, &B, out0, out1, 1, 4);
        if (f2u(out0[3]) != f2u(S + 3.0f * B)) m2_mul++;
        if (f2u(out0[3]) != f2u(fmaf(3.0f, B, S))) m2_fma++;

        // vrampmuladd2 N=4
        s = S;
        memset(out0, 0, 16); memset(out1, 0, 16);
        vDSP_vrampmuladd2(ones, ones, 1, &s, &B, out0, out1, 1, 4);
        if (f2u(out0[3]) != f2u(S + 3.0f * B)) ma2_mul++;
        if (f2u(out0[3]) != f2u(fmaf(3.0f, B, S))) ma2_fma++;

        // vgen N=4: step = (E - S) / 3
        float E = S + 3.123456f * B;
        vDSP_vgen(&S, &E, out0, 1, 4);
        float step_div = (E - S) / 3.0f;
        float step_rcp = (E - S) * (1.0f / 3.0f);
        float step_dbl = (float)(((double)E - (double)S) / 3.0);
        if (f2u(out0[1]) != f2u(S + step_div)) vg_step_div++;
        if (f2u(out0[1]) != f2u(S + step_rcp)) vg_step_rcp++;
        if (f2u(out0[1]) != f2u(S + step_dbl)) vg_step_dbl++;
        if (f2u(out0[3]) != f2u(S + 3.0f * step_div)) vg_mul++;
        if (f2u(out0[3]) != f2u(fmaf(3.0f, step_div, S))) vg_fma++;
    }
    printf("  vrampmul2    N=4 out[3]: diff(S+3*B)=%d diff(fmaf(3,B,S))=%d\n", m2_mul, m2_fma);
    printf("  vrampmuladd2 N=4 out[3]: diff(S+3*B)=%d diff(fmaf(3,B,S))=%d\n", ma2_mul, ma2_fma);
    printf("  vgen N=4 out[1]: diff(div)=%d diff(rcp)=%d diff(dbl)=%d\n", vg_step_div, vg_step_rcp, vg_step_dbl);
    printf("  vgen N=4 out[3]: diff(S+3*step)=%d diff(fmaf(3,step,S))=%d\n", vg_mul, vg_fma);

    // Check vgen N=2 endpoint pinning with S=1.0f, E=1e-7f (where S + (E - S) != E!)
    float S2 = 1.0f, E2 = 1e-7f;
    vDSP_vgen(&S2, &E2, out0, 1, 2);
    printf("  vgen N=2 S=1.0 E=1e-7 (%08x): out[0]=%08x out[1]=%08x (S+(E-S)=%08x)\n",
           f2u(E2), f2u(out0[0]), f2u(out0[1]), f2u(S2 + (E2 - S2)));

    // Check vgen N=3..35 with exact step check on out[1] vs step_div/rcp/dbl
    for (int N = 3; N <= 35; N++) {
        int dd = 0, dr = 0, df = 0;
        for (int t = 0; t < 200; t++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            float S = u2f(0x3f000000u | (uint32_t)(rng & 0x007fffffu));
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            float E = u2f(0x3e000000u | (uint32_t)(rng & 0x007fffffu));
            vDSP_vgen(&S, &E, out0, 1, (vDSP_Length)N);
            float sd = (E - S) / (float)(N - 1);
            float sr = (E - S) * (1.0f / (float)(N - 1));
            float sf = (float)(((double)E - (double)S) / (double)(N - 1));
            if (f2u(out0[1]) != f2u(S + sd)) dd++;
            if (f2u(out0[1]) != f2u(S + sr)) dr++;
            if (f2u(out0[1]) != f2u(S + sf)) df++;
        }
        if (dd || dr || df) {
            if (N <= 10 || N == 16 || N == 17 || N == 31 || N == 32 || N == 33 || dd != 0)
                printf("  vgen N=%2d out[1]: diff_div=%d diff_rcp=%d diff_dbl=%d\n", N, dd, dr, df);
        }
    }

    (void)m2_3b_add;
    free(ones); free(out0); free(out1);
}

static void probe_vrampmuladd2_align_cond(void) {
    printf("\n=== 2. vrampmuladd2 ALIGNMENT CONDITION ===\n");
    float *b0 = aligned_alloc(64, 512 * sizeof(float));
    float *b1 = aligned_alloc(64, 512 * sizeof(float));
    float *b2 = aligned_alloc(64, 512 * sizeof(float));
    float *b3 = aligned_alloc(64, 512 * sizeof(float));
    for (int i = 0; i < 512; i++) { b0[i] = 1.0f; b1[i] = 1.0f; }

    float S = 0.3712345f, B = 0.00123456789f;
    float ref[64], tmp[64];
    memset(ref, 0, sizeof(ref)); memset(tmp, 0, sizeof(tmp));
    float s_ref = S;
    vDSP_vrampmuladd2(b0, b1, 1, &s_ref, &B, ref, tmp, 1, 64);

    // Test all 16 combinations of (off_in0, off_in1, off_out0, off_out1) in {0, 1}
    for (int mask = 0; mask < 16; mask++) {
        int o0 = (mask >> 0) & 1;
        int o1 = (mask >> 1) & 1;
        int o2 = (mask >> 2) & 1;
        int o3 = (mask >> 3) & 1;
        memset(b2, 0, 512*4); memset(b3, 0, 512*4);
        float s = S;
        vDSP_vrampmuladd2(b0 + o0, b1 + o1, 1, &s, &B, b2 + o2, b3 + o3, 1, 64);
        int d = 0;
        for (int i = 0; i < 64; i++) if (f2u(b2[o2 + i]) != f2u(ref[i])) d++;
        if (d || f2u(s) != f2u(s_ref)) {
            printf("  mask in0=%d in1=%d out0=%d out1=%d: diffs=%d start_diff=%d\n",
                   o0, o1, o2, o3, d, f2u(s) != f2u(s_ref));
        }
    }
    // Also test offsets 0..3 for all four together vs pairwise
    for (int o = 0; o < 4; o++) {
        memset(b2, 0, 512*4); memset(b3, 0, 512*4);
        float s = S;
        vDSP_vrampmuladd2(b0 + o, b1 + o, 1, &s, &B, b2 + o, b3 + o, 1, 64);
        int d = 0;
        for (int i = 0; i < 64; i++) if (f2u(b2[o + i]) != f2u(ref[i])) d++;
        printf("  all4 off=%d: diffs=%d start_diff=%d\n", o, d, f2u(s) != f2u(s_ref));
    }
    // Check if in0==out0 or out0==out1 or all4 equal
    for (int a = 0; a < 4; a++) {
        for (int b = 0; b < 4; b++) {
            if (a == b) continue;
            memset(b2, 0, 512*4); memset(b3, 0, 512*4);
            float s = S;
            vDSP_vrampmuladd2(b0 + a, b1 + a, 1, &s, &B, b2 + b, b3 + b, 1, 64);
            int d = 0;
            for (int i = 0; i < 64; i++) if (f2u(b2[b + i]) != f2u(ref[i])) d++;
            if (d) printf("  in=%d out=%d: diffs=%d\n", a, b, d);
        }
    }
    free(b0); free(b1); free(b2); free(b3);
}

static void probe_vrampmuladd2_fma_regions(void) {
    printf("\n=== 3. vrampmuladd2 FMA vs non-FMA by index (N=1..40, aligned & unaligned) ===\n");
    float *in0 = aligned_alloc(64, 256 * sizeof(float));
    float *in1 = aligned_alloc(64, 256 * sizeof(float));
    float *init0 = aligned_alloc(64, 256 * sizeof(float));
    float *init1 = aligned_alloc(64, 256 * sizeof(float));
    float *out0 = aligned_alloc(64, 256 * sizeof(float));
    float *out1 = aligned_alloc(64, 256 * sizeof(float));
    float *ones = aligned_alloc(64, 256 * sizeof(float));
    float *r0 = aligned_alloc(64, 256 * sizeof(float));
    float *r1 = aligned_alloc(64, 256 * sizeof(float));

    uint64_t st = 0xabcdef0123456789ULL;
    for (int i = 0; i < 256; i++) {
        ones[i] = 1.0f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        in0[i] = u2f(0x3e000000u | (uint32_t)(st & 0x01ffffffu));
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        in1[i] = u2f(0x3e000000u | (uint32_t)(st & 0x01ffffffu));
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        init0[i] = u2f(0x3e000000u | (uint32_t)(st & 0x01ffffffu));
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        init1[i] = u2f(0x3e000000u | (uint32_t)(st & 0x01ffffffu));
    }

    float S = 0.3712345f, B = 0.00123456789f;
    for (int off = 0; off <= 1; off++) {
        int test_ns[] = {3, 4, 5, 7, 15, 16, 17, 19, 20, 21, 35};
        for (int ni = 0; ni < 11; ni++) {
            int N = test_ns[ni];
            // Recover ramp
            memset(r0 + off, 0, N * 4); memset(r1 + off, 0, N * 4);
            float sr = S;
            vDSP_vrampmuladd2(ones + off, ones + off, 1, &sr, &B, r0 + off, r1 + off, 1, (vDSP_Length)N);

            // Run on random
            memcpy(out0 + off, init0 + off, N * 4);
            memcpy(out1 + off, init1 + off, N * 4);
            float s = S;
            vDSP_vrampmuladd2(in0 + off, in1 + off, 1, &s, &B, out0 + off, out1 + off, 1, (vDSP_Length)N);

            printf("  off=%d N=%2d: ", off, N);
            for (int i = 0; i < N; i++) {
                float a = in0[off + i], r = r0[off + i], c = init0[off + i], g = out0[off + i];
                int mf = (f2u(g) == f2u(fmaf(a, r, c)));
                int mn = (f2u(g) == f2u(a * r + c));
                if (mf && mn) printf(".");
                else if (mf) printf("F");
                else if (mn) printf("N");
                else printf("?");
            }
            printf("\n");
        }
    }
    free(in0); free(in1); free(init0); free(init1); free(out0); free(out1); free(ones); free(r0); free(r1);
}

int main(void) {
    probe_v0_init_and_vgen_step();
    probe_vrampmuladd2_align_cond();
    probe_vrampmuladd2_fma_regions();
    return 0;
}
