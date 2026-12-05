#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void probe_vsdiv_edges(void) {
    printf("=== PROBE vsdiv EDGES ===\n");
    float testA[] = {0.0f, -0.0f, 1.0f, -1.0f, 1e-38f, 1e38f, u2f(0x00000001), INFINITY, -INFINITY, NAN};
    float testS[] = {0.0f, -0.0f, 1.0f, 3.0f, 1e-38f, 1e-40f, 1e38f, u2f(0x7f7fffff), u2f(0x00000001), INFINITY, -INFINITY};
    size_t nA = sizeof(testA)/sizeof(testA[0]);
    size_t nS = sizeof(testS)/sizeof(testS[0]);
    float out[16];
    for (size_t si = 0; si < nS; si++) {
        float s = testS[si];
        float inv = 1.0f / s;
        vDSP_vsdiv(testA, 1, &s, out, 1, nA);
        int d_div = 0, d_rcp = 0;
        for (size_t i = 0; i < nA; i++) {
            uint32_t g = f2u(out[i]);
            uint32_t rd = f2u(testA[i] / s);
            uint32_t rr = f2u(testA[i] * inv);
            if (g != rd) d_div++;
            if (g != rr) d_rcp++;
        }
        printf("  s=%12g (%08x) inv=%12g (%08x): diff_div=%d diff_rcp=%d\n",
               s, f2u(s), inv, f2u(inv), d_div, d_rcp);
        if (d_rcp > 0 && d_div > 0) {
            for (size_t i = 0; i < nA; i++) {
                uint32_t g = f2u(out[i]);
                uint32_t rd = f2u(testA[i] / s);
                uint32_t rr = f2u(testA[i] * inv);
                if (g != rr || g != rd) {
                    printf("    A[%zu]=%g (%08x): got=%08x div=%08x rcp=%08x\n",
                           i, testA[i], f2u(testA[i]), g, rd, rr);
                }
            }
        }
    }
    // Check if vsdiv switches between div and rcp depending on s magnitude (e.g. subnormal/huge) or N
    printf("  Checking vsdiv threshold for s = 2^-k and 3 * 2^-k:\n");
    float a1[16];
    for (int i = 0; i < 16; i++) a1[i] = 1.0f + 0.1234567f * i;
    for (int e = -149; e <= 127; e += 1) {
        float s = ldexpf(1.5f, e);
        if (s == 0.0f || isinf(s)) continue;
        float inv = 1.0f / s;
        vDSP_vsdiv(a1, 1, &s, out, 1, 16);
        int d_div = 0, d_rcp = 0;
        for (int i = 0; i < 16; i++) {
            if (f2u(out[i]) != f2u(a1[i] / s)) d_div++;
            if (f2u(out[i]) != f2u(a1[i] * inv)) d_rcp++;
        }
        if (d_rcp != 0) {
            printf("    e=%d s=%g (%08x): d_div=%d d_rcp=%d got[0]=%08x div=%08x rcp=%08x\n",
                   e, s, f2u(s), d_div, d_rcp, f2u(out[0]), f2u(a1[0]/s), f2u(a1[0]*inv));
        }
    }
}

static void probe_vgen(void) {
    printf("\n=== PROBE vDSP_vgen ===\n");
    struct { float start, end; const char *name; } cases[] = {
        {1.0f, 0.501187265f, "1.0->0.501187265"},
        {0.37f, 0.75f, "0.37->0.75"},
        {0.0f, 1.0f, "0.0->1.0"},
        {-1.234567f, 9.876543f, "-1.234567->9.876543"},
        {0.501187265f, 1.0f, "0.501187265->1.0"},
        {1e-5f, 1e-4f, "1e-5->1e-4"},
    };
    float out[1024];

    // First inspect N=1, 2, 3, 4, 5, 8, 9, 16, 17, 100 for 1.0 -> 0.501187265
    float s0 = 1.0f, e0 = 0.501187265f;
    size_t inspect_ns[] = {1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 100};
    for (size_t ni = 0; ni < sizeof(inspect_ns)/sizeof(inspect_ns[0]); ni++) {
        size_t N = inspect_ns[ni];
        vDSP_vgen(&s0, &e0, out, 1, N);
        // Compare against several hypotheses:
        // H0: f32 step = (end - start) / (float)(N - 1); out[i] = start + i * step
        // H1: f32 step = (end - start) / (float)(N - 1); out[i] = fmaf((float)i, step, start)
        // H2: f64: (float)((double)start + (double)i * (((double)end - (double)start) / (double)(N - 1)))
        // H3: f64 lerp: (float)(((double)(N-1-i)*(double)start + (double)i*(double)end) / (double)(N-1))
        // H4: f32 acc: acc = start; acc += step
        int d0=0, d1=0, d2=0, d3=0, d4=0;
        float step_f = (N > 1) ? ((e0 - s0) / (float)(N - 1)) : 0.0f;
        double step_d = (N > 1) ? (((double)e0 - (double)s0) / (double)(N - 1)) : 0.0;
        float acc = s0;
        for (size_t i = 0; i < N; i++) {
            float h0 = (N == 1) ? s0 : (s0 + (float)i * step_f);
            float h1 = (N == 1) ? s0 : fmaf((float)i, step_f, s0);
            float h2 = (N == 1) ? s0 : (float)((double)s0 + (double)i * step_d);
            float h3 = (N == 1) ? s0 : (float)(((double)(N-1-i)*(double)s0 + (double)i*(double)e0) / (double)(N-1));
            float h4 = acc;
            acc += step_f;
            if (f2u(out[i]) != f2u(h0)) d0++;
            if (f2u(out[i]) != f2u(h1)) d1++;
            if (f2u(out[i]) != f2u(h2)) d2++;
            if (f2u(out[i]) != f2u(h3)) d3++;
            if (f2u(out[i]) != f2u(h4)) d4++;
        }
        printf("  vgen N=%3zu: end_pin=%d (got_last=%08x end=%08x) | d_f32mul=%d d_f32fma=%d d_f64=%d d_f64lerp=%d d_f32acc=%d\n",
               N, f2u(out[N-1]) == f2u(e0), f2u(out[N-1]), f2u(e0), d0, d1, d2, d3, d4);
        if (N == 16 || N == 17) {
            for (size_t i = 0; i < N; i++) {
                float h0 = s0 + (float)i * step_f;
                float h1 = fmaf((float)i, step_f, s0);
                float h2 = (float)((double)s0 + (double)i * step_d);
                printf("    i=%2zu: got=%08x h0=%08x(%+d) h1=%08x(%+d) h2=%08x(%+d)\n",
                       i, f2u(out[i]),
                       f2u(h0), (int)(f2u(out[i])-f2u(h0)),
                       f2u(h1), (int)(f2u(out[i])-f2u(h1)),
                       f2u(h2), (int)(f2u(out[i])-f2u(h2)));
            }
        }
    }
    (void)cases;
}

static void probe_vrampmul2(void) {
    printf("\n=== PROBE vDSP_vrampmul2 & vDSP_vrampmuladd2 ===\n");
    const size_t MAXN = 1024 + 64;
    float *in0 = aligned_alloc(64, MAXN * sizeof(float));
    float *in1 = aligned_alloc(64, MAXN * sizeof(float));
    float *out0 = aligned_alloc(64, MAXN * sizeof(float));
    float *out1 = aligned_alloc(64, MAXN * sizeof(float));
    float *init0 = aligned_alloc(64, MAXN * sizeof(float));
    float *init1 = aligned_alloc(64, MAXN * sizeof(float));

    uint64_t st = 0xfeedface12345678ULL;
    for (size_t i = 0; i < MAXN; i++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        in0[i] = ((int32_t)(st >> 32)) * 1e-10f + 0.1234567f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        in1[i] = ((int32_t)(st >> 32)) * 1e-10f - 0.3456789f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        init0[i] = ((int32_t)(st >> 32)) * 1e-10f + 0.5f;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        init1[i] = ((int32_t)(st >> 32)) * 1e-10f - 0.25f;
    }

    float start0 = 0.0f;
    float step = u2f(0x395a740d); // ~1/4800
    // Also test non-zero start
    float starts[] = {0.0f, 1.0f, 0.3712345f};
    float steps[] = {u2f(0x395a740d), -u2f(0x395a740d), 0.00123456789f};
    size_t ns[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 64, 128, 256, 512};

    for (size_t ci = 0; ci < 3; ci++) {
        float S = starts[ci], B = steps[ci];
        printf("\n-- vrampmul2 start=%08x (%g) step=%08x (%g) --\n", f2u(S), S, f2u(B), B);
        for (size_t ni = 0; ni < sizeof(ns)/sizeof(ns[0]); ni++) {
            size_t N = ns[ni];
            float s_apple = S;
            vDSP_vrampmul2(in0, in1, 1, &s_apple, &B, out0, out1, 1, N);

            // Hypothesis A: scalar ramp: r = S + i*B (or fmaf(i, B, S))
            // Hypothesis B: scalar acc: r = S; r += B
            // Hypothesis C: 4-wide NEON: v = [S, S+B, S+2B, S+3B]; v += 4*B
            // Hypothesis D: double ramp: r = (float)((double)S + (double)i * (double)B)
            // Let's also recover the effective ramp factor by calling with in0[i]=1.0f!
            float ones[512];
            for (size_t i = 0; i < N; i++) ones[i] = 1.0f;
            float r_apple[512], r_apple2[512];
            float s_one = S;
            vDSP_vrampmul2(ones, ones, 1, &s_one, &B, r_apple, r_apple2, 1, N);

            int d_mul=0, d_fma=0, d_acc=0, d_dbl=0, d_vec4_fma=0, d_vec4_add=0;
            float acc = S;
            float v4[4] = {S, S+B, S+2.0f*B, S+3.0f*B};
            float b4 = 4.0f * B;
            for (size_t i = 0; i < N; i++) {
                float hm = S + (float)i * B;
                float hf = fmaf((float)i, B, S);
                float ha = acc; acc += B;
                float hd = (float)((double)S + (double)i * (double)B);
                float hv = v4[i & 3];
                if (f2u(r_apple[i]) != f2u(hm)) d_mul++;
                if (f2u(r_apple[i]) != f2u(hf)) d_fma++;
                if (f2u(r_apple[i]) != f2u(ha)) d_acc++;
                if (f2u(r_apple[i]) != f2u(hd)) d_dbl++;
                if (f2u(r_apple[i]) != f2u(hv)) d_vec4_add++;
                if ((i & 3) == 3) {
                    for (int k = 0; k < 4; k++) v4[k] += b4;
                }
            }
            // Check if out0[i] == in0[i] * r_apple[i]
            int d_prod = 0;
            for (size_t i = 0; i < N; i++) {
                if (f2u(out0[i]) != f2u(in0[i] * r_apple[i])) d_prod++;
                if (f2u(out1[i]) != f2u(in1[i] * r_apple[i])) d_prod++;
            }
            printf("  N=%3zu: *Start=%08x (S+N*B=%08x fma=%08x acc=%08x) | ramp diffs: mul=%d fma=%d acc=%d dbl=%d v4=%d | prod_diff=%d\n",
                   N, f2u(s_apple), f2u(S + (float)N*B), f2u(fmaf((float)N, B, S)), f2u(acc),
                   d_mul, d_fma, d_acc, d_dbl, d_vec4_add, d_prod);
            if (ci == 2 && (N == 17 || N == 64)) {
                for (size_t i = 0; i < (N < 24 ? N : 24); i++) {
                    printf("    i=%2zu: r=%08x mul=%08x(%+d) fma=%08x(%+d) dbl=%08x(%+d)\n",
                           i, f2u(r_apple[i]),
                           f2u(S+(float)i*B), (int)(f2u(r_apple[i])-f2u(S+(float)i*B)),
                           f2u(fmaf((float)i,B,S)), (int)(f2u(r_apple[i])-f2u(fmaf((float)i,B,S))),
                           f2u((float)((double)S+(double)i*(double)B)), (int)(f2u(r_apple[i])-f2u((float)((double)S+(double)i*(double)B))));
                }
            }
            (void)d_vec4_fma;
        }
    }

    // Now test vrampmuladd2: check FMA vs non-FMA and ramp values!
    printf("\n-- vrampmuladd2 --\n");
    for (size_t ci = 0; ci < 3; ci++) {
        float S = starts[ci], B = steps[ci];
        for (size_t ni = 0; ni < sizeof(ns)/sizeof(ns[0]); ni++) {
            size_t N = ns[ni];
            memcpy(out0, init0, N * sizeof(float));
            memcpy(out1, init1, N * sizeof(float));
            float s_apple = S;
            vDSP_vrampmuladd2(in0, in1, 1, &s_apple, &B, out0, out1, 1, N);

            // Recover ramp via in=1, out=0
            float ones[512], z0[512], z1[512];
            for (size_t i = 0; i < N; i++) { ones[i] = 1.0f; z0[i] = 0.0f; z1[i] = 0.0f; }
            float s_one = S;
            vDSP_vrampmuladd2(ones, ones, 1, &s_one, &B, z0, z1, 1, N);

            // Also compare ramp against vrampmul2
            float r2_0[512], r2_1[512];
            float s_r2 = S;
            vDSP_vrampmul2(ones, ones, 1, &s_r2, &B, r2_0, r2_1, 1, N);
            int d_ramp_vs_mul2 = 0, d_fma = 0, d_nonfma = 0;
            for (size_t i = 0; i < N; i++) {
                if (f2u(z0[i]) != f2u(r2_0[i])) d_ramp_vs_mul2++;
                float r = z0[i];
                if (f2u(out0[i]) != f2u(fmaf(in0[i], r, init0[i]))) d_fma++;
                if (f2u(out1[i]) != f2u(fmaf(in1[i], r, init1[i]))) d_fma++;
                if (f2u(out0[i]) != f2u(in0[i] * r + init0[i])) d_nonfma++;
                if (f2u(out1[i]) != f2u(in1[i] * r + init1[i])) d_nonfma++;
            }
            if (N == 1 || N == 4 || N == 17 || N == 64 || N == 512) {
                printf("  ci=%zu N=%3zu: *Start_same=%d ramp_vs_mul2=%d | d_fma=%d d_nonfma=%d\n",
                       ci, N, f2u(s_apple)==f2u(s_r2), d_ramp_vs_mul2, d_fma, d_nonfma);
            }
        }
    }

    (void)start0; (void)step;
    free(in0); free(in1); free(out0); free(out1); free(init0); free(init1);
}

int main(void) {
    probe_vsdiv_edges();
    probe_vgen();
    probe_vrampmul2();
    return 0;
}
