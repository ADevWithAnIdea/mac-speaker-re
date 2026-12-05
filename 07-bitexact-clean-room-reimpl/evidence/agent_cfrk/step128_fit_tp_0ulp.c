#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

typedef struct {
    float x[12];
    float out_ref;
} Sample;

static float w_hs[24];
static float T_eff;

static void init_lim_consts(void) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    double sw = 0.0;
    for (int k = 0; k < 24; k++) sw += sin(M_PI * (double)(k + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < 24; k++) w_hs[k] = (float)sin(M_PI * (double)(k + 1) / 25.0) * inv_sw;
}

/* Exact forward model of off=256 output given float32 pk */
static float eval_out_from_pk(float pk) {
    float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
    float g_buf[48];
    for (int i = 0; i < 48; i++) g_buf[i] = gi;
    float g_sm[24];
    /* Note: in full 512-sample block, off=256 is index 256 (256 % 16 == 0).
     * vDSP_conv alignment depends on (offset % 16); index 0 in g_sm has 0 % 16 == 0! */
    vDSP_conv(g_buf, 1, w_hs + 23, -1, g_sm, 1, 16, 24);
    return 0.5f * g_sm[0];
}

/* Compute dot product of x[0..11] (where x[m] is sample n-m) with h[0..11] (causal m=0..11)
 * mode 0: vDSP_conv (same alignment as stage09_cfrk.c: pad[11+205-m] = x[m], kernel rev(h))
 * mode 1: vDSP_convD (double)
 * mode 2: scalar non-FMA m=0..11
 * mode 3: scalar non-FMA m=11..0
 * mode 4: scalar FMA m=0..11
 * mode 5: scalar FMA m=11..0
 */
static float dot12(const float x[12], const float h[12], const double hd[12], int mode) {
    if (mode == 0) {
        /* Place x[m] at pad[11 + 205 - m] -> pad[216 - m] (indices 205..216)
         * In vDSP_conv(pad, 1, h+11, -1, out, 1, 512, 12),
         * out[205] = sum_{j=0..11} pad[205 + j] * h[11 - j]
         *          = sum_{m=0..11} pad[216 - m] * h[m] = sum x[m] * h[m] ! */
        float pad[256] = {0};
        for (int m = 0; m < 12; m++) pad[216 - m] = x[m];
        float out[220];
        vDSP_conv(pad, 1, h + 11, -1, out, 1, 210, 12);
        return fabsf(out[205]);
    } else if (mode == 1) {
        double pad[256] = {0};
        for (int m = 0; m < 12; m++) pad[216 - m] = (double)x[m];
        double out[220];
        vDSP_convD(pad, 1, hd + 11, -1, out, 1, 210, 12);
        return (float)fabs(out[205]);
    } else if (mode == 2) {
        float s = 0.0f;
        for (int m = 0; m < 12; m++) s += x[m] * h[m];
        return fabsf(s);
    } else if (mode == 3) {
        float s = 0.0f;
        for (int m = 11; m >= 0; m--) s += x[m] * h[m];
        return fabsf(s);
    } else if (mode == 4) {
        float s = 0.0f;
        for (int m = 0; m < 12; m++) s = fmaf(x[m], h[m], s);
        return fabsf(s);
    } else {
        float s = 0.0f;
        for (int m = 11; m >= 0; m--) s = fmaf(x[m], h[m], s);
        return fabsf(s);
    }
}

static int score_batch(const Sample *s, int N, const float h[12], const double hd[12], int mode, int *max_u) {
    int nd = 0, mu = 0;
    for (int i = 0; i < N; i++) {
        float pk = dot12(s[i].x, h, hd, mode);
        float o = eval_out_from_pk(pk);
        if (f2u(o) != f2u(s[i].out_ref)) {
            nd++;
            int u = abs((int)f2u(o) - (int)f2u(s[i].out_ref));
            if (u > mu) mu = u;
        }
    }
    if (max_u) *max_u = mu;
    return nd;
}

static void polish_phase(const char *name, const char *path, const double h_init[12]) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    Sample s[200];
    int N = (int)fread(s, sizeof(Sample), 200, f);
    fclose(f);
    printf("\n=== %s (%d samples) ===\n", name, N);

    float h[12];
    double hd[12];
    for (int m = 0; m < 12; m++) { h[m] = (float)h_init[m]; hd[m] = h_init[m]; }

    for (int mode = 0; mode < 6; mode++) {
        int mu = 0;
        int nd = score_batch(s, N, h, hd, mode, &mu);
        printf("  init mode %d: nd=%3d/%d  max_ulp=%d\n", mode, nd, N, mu);
    }

    /* Try coordinate descent in float32 ULP space for mode 0 (vDSP_conv) AND mode 2/3/4/5 */
    for (int mode = 0; mode < 6; mode++) {
        if (mode == 1) continue;
        float hc[12];
        for (int m = 0; m < 12; m++) hc[m] = (float)h_init[m];
        int best_nd = score_batch(s, N, hc, hd, mode, NULL);
        for (int pass = 0; pass < 8 && best_nd > 0; pass++) {
            int improved = 0;
            for (int m = 0; m < 12; m++) {
                uint32_t u0 = f2u(hc[m]);
                uint32_t best_u = u0;
                int span = (pass == 0) ? 80 : 10;
                for (int du = -span; du <= span; du++) {
                    hc[m] = u2f(u0 + (uint32_t)du);
                    int nd = score_batch(s, N, hc, hd, mode, NULL);
                    if (nd < best_nd) {
                        best_nd = nd;
                        best_u = u0 + (uint32_t)du;
                        improved = 1;
                    }
                }
                hc[m] = u2f(best_u);
            }
            if (!improved) break;
        }
        int mu = 0;
        best_nd = score_batch(s, N, hc, hd, mode, &mu);
        printf("  POLISHED mode %d: nd=%3d/%d  max_ulp=%d\n", mode, best_nd, N, mu);
        if (best_nd <= 2) {
            for (int m = 0; m < 12; m++) {
                printf("    [%2d] %+.10ff  /* 0x%08x */\n", m, hc[m], f2u(hc[m]));
            }
        }
    }
}

int main(void) {
    init_lim_consts();
    const double h18[12] = {
        -0.0089850111, +0.0161201051, -0.0288048585, +0.0515317079,
        -0.1107271057, +1.0523042679, +0.1486492019, -0.0643485932,
        +0.0359400729, -0.0212733259, +0.0118919288, +0.0018498895
    };
    const double h38[12] = {
        -0.0204806120, +0.0358079229, -0.0630272933, +0.1099342965,
        -0.2168296041, +0.8440631978, +0.5034253087, -0.1802288757,
        +0.0964567931, -0.0560242219, +0.0317118381, -0.0315797272
    };
    polish_phase("p18", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", h18);
    polish_phase("p38", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p38.bin", h38);
    return 0;
}
