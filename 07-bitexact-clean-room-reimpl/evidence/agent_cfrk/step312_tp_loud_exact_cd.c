#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static int ulp_abs(float a, float b) {
    uint32_t ua = f2u(a), ub = f2u(b);
    int32_t ia = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    int d = ia - ib; return d < 0 ? -d : d;
}

static const float TP_P18_0[12] = {
    -0.0089850520f,  0.0161201730f, -0.0288049400f,  0.0515317510f,
    -0.1107269770f,  1.0523042679f,  0.1486490970f, -0.0643485110f,
     0.0359400550f, -0.0212733970f,  0.0118919110f,  0.0018498190f
};
static const float TP_P38_0[12] = {
    -0.0204806120f,  0.0358079229f, -0.0630272933f,  0.1099342965f,
    -0.2168296041f,  0.8440631978f,  0.5034253087f, -0.1802288757f,
     0.0964567931f, -0.0560242219f,  0.0317118381f, -0.0315797272f
};

static float g_whs[24];
static float g_Teff;

static int eval_lim(const float *in2, const float *ref2, size_t N, const float p18[12], const float p38[12],
                    int *max_u_out, double *sse_out) {
    float ph[4][12];
    for (int m = 0; m < 12; m++) {
        ph[0][m] = p18[11 - m]; ph[1][m] = p38[11 - m];
        ph[2][m] = p38[m];      ph[3][m] = p18[m];
    }
    const int L = 24, H = 74;
    float tp_hist[2][11] = {{0}};
    float lim_delay[2][24] = {{0}};
    int lim_delay_pos = 0;
    float g_inst_ring[74]; for (int i = 0; i < 74; i++) g_inst_ring[i] = 1.0f;
    int g_inst_pos = 0;
    float g_hold_hist[23]; for (int i = 0; i < 23; i++) g_hold_hist[i] = 1.0f;
    int lim_idle = 0;

    float bufL[512], bufR[512], pkbuf[512], tp_pad[512 + 11], tp_out[512];
    float g_hold[512 + 23], g_sm[512];
    int diffs = 0, max_u = 0;
    double sse = 0.0;

    for (size_t pos = 0; pos < N; pos += 512) {
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        int blk_active = 0;
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos+i)*2 + 0];
            bufR[i] = in2[(pos+i)*2 + 1];
            float pk = fmaxf(fabsf(bufL[i]), fabsf(bufR[i]));
            pkbuf[i] = pk;
            if (pk > g_Teff) blk_active = 1;
        }
        float *chs[2] = { bufL, bufR };
        for (int c = 0; c < 2; c++) {
            memcpy(tp_pad, tp_hist[c], 11 * 4);
            memcpy(tp_pad + 11, chs[c], n * 4);
            memcpy(tp_hist[c], tp_pad + n, 11 * 4);
            for (int p = 0; p < 4; p++) {
                vDSP_conv(tp_pad, 1, ph[p] + 11, -1, tp_out, 1, n, 12);
                for (size_t i = 0; i < n; i++) {
                    float a = fabsf(tp_out[i]);
                    if (a > pkbuf[i]) { pkbuf[i] = a; if (a > g_Teff) blk_active = 1; }
                }
            }
        }
        int dpos = lim_delay_pos;
        for (size_t i = 0; i < n; i++) {
            float oL = lim_delay[0][dpos], oR = lim_delay[1][dpos];
            lim_delay[0][dpos] = bufL[i]; lim_delay[1][dpos] = bufR[i];
            if (++dpos == L) dpos = 0;
            bufL[i] = oL; bufR[i] = oR;
            if (!blk_active && (fabsf(oL) > g_Teff || fabsf(oR) > g_Teff)) blk_active = 1;
        }
        lim_delay_pos = dpos;

        if (blk_active || lim_idle < 2) {
            memcpy(g_hold, g_hold_hist, 23 * 4);
            for (size_t i = 0; i < n; i++) {
                float pk = pkbuf[i];
                float gi = (pk > g_Teff) ? (g_Teff / pk) : 1.0f;
                g_inst_ring[g_inst_pos] = gi;
                if (++g_inst_pos == H) g_inst_pos = 0;
                float gmin = 1.0f;
                for (int k = 0; k < H; k++) if (g_inst_ring[k] < gmin) gmin = g_inst_ring[k];
                g_hold[23 + i] = gmin;
            }
            memcpy(g_hold_hist, g_hold + n, 23 * 4);
            vDSP_conv(g_hold, 1, g_whs + 23, -1, g_sm, 1, n, 24);
            float min_g = 1.0f;
            for (size_t i = 0; i < n; i++) {
                if (g_sm[i] < min_g) min_g = g_sm[i];
                bufL[i] *= g_sm[i]; bufR[i] *= g_sm[i];
            }
            if (min_g < 0.99f) lim_idle = 1;
            else if (lim_idle < 2) lim_idle++;
        }
        for (size_t i = 0; i < n; i++) {
            float rL = ref2[(pos+i)*2 + 0], rR = ref2[(pos+i)*2 + 1];
            if (f2u(bufL[i]) != f2u(rL)) { diffs++; int u = ulp_abs(bufL[i], rL); if (u > max_u) max_u = u; }
            if (f2u(bufR[i]) != f2u(rR)) { diffs++; int u = ulp_abs(bufR[i], rR); if (u > max_u) max_u = u; }
            double eL = (double)bufL[i] - rL, eR = (double)bufR[i] - rR;
            sse += eL*eL + eR*eR;
        }
    }
    if (max_u_out) *max_u_out = max_u;
    if (sse_out) *sse_out = sse;
    return diffs;
}

int main(void) {
    double sw = 0.0;
    for (int i = 0; i < 24; i++) sw += sin(M_PI * (i + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int i = 0; i < 24; i++) g_whs[i] = (float)sin(M_PI * (i + 1) / 25.0) * inv_sw;
    g_Teff = (float)(pow(10.0, -3.0 / 20.0) * (double)u2f(0x3f7fffd9u));

    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char p[512];
    size_t n_ld = 16384;
    float *ld_in = malloc(n_ld*8), *ld_ref = malloc(n_ld*8);
    FILE *f;
    snprintf(p, sizeof(p), "%s/tp_loud_in.f32", dir); f=fopen(p,"rb"); fread(ld_in,4,n_ld*2,f); fclose(f);
    snprintf(p, sizeof(p), "%s/tp_loud_ref.f32", dir); f=fopen(p,"rb"); fread(ld_ref,4,n_ld*2,f); fclose(f);
    double sig = 0; for (size_t i = 0; i < n_ld*2; i++) sig += (double)ld_ref[i]*ld_ref[i];

    float p18[12], p38[12];
    memcpy(p18, TP_P18_0, sizeof(p18)); memcpy(p38, TP_P38_0, sizeof(p38));

    int u0; double sse0;
    int d0 = eval_lim(ld_in, ld_ref, n_ld, p18, p38, &u0, &sse0);
    printf("Baseline tp_loud: diffs=%d/32768 max_u=%d SNR=%.2f dB\n", d0, u0, 10*log10(sig/sse0));

    // Coordinate descent on tp_loud ONLY (minimizing SSE, then diffs)!
    int steps[] = {1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1};
    double best = sse0;
    for (int pass = 0; pass < 4; pass++) {
        for (int si = 0; si < 11; si++) {
            int st = steps[si];
            for (int arr = 0; arr < 2; arr++) {
                float *a = arr ? p38 : p18;
                for (int k = 0; k < 12; k++) {
                    uint32_t base = f2u(a[k]);
                    for (int sgn = -1; sgn <= 1; sgn += 2) {
                        a[k] = u2f(base + (uint32_t)(sgn * st));
                        double sse; eval_lim(ld_in, ld_ref, n_ld, p18, p38, NULL, &sse);
                        if (sse < best) { best = sse; base = f2u(a[k]); }
                        else a[k] = u2f(base);
                    }
                }
            }
        }
        int u; double sse; int d = eval_lim(ld_in, ld_ref, n_ld, p18, p38, &u, &sse);
        printf("  pass %d: diffs=%d/32768 max_u=%d SNR=%.2f dB\n", pass, d, u, 10*log10(sig/sse));
    }

    // Now test the refined taps on ALL 3 REAL TRACKS (zero overfitting check!)
    const char *tnames[3] = {"system_sounds_v100_Poff", "speech_v100_Poff", "stepped_pink_v100_Pdef"};
    size_t tlens[3] = {613134, 464766, 768000};
    printf("\n=== Generalization to 3 real tracks (trained ONLY on synthetic tp_loud!) ===\n");
    for (int t = 0; t < 3; t++) {
        float *in2 = malloc(tlens[t]*8), *ref2 = malloc(tlens[t]*8);
        snprintf(p, sizeof(p), "%s/lf_sat_%s.f32", dir, tnames[t]); f=fopen(p,"rb"); fread(in2,4,tlens[t]*2,f); fclose(f);
        snprintf(p, sizeof(p), "%s/lf_ref_%s.f32", dir, tnames[t]); f=fopen(p,"rb"); fread(ref2,4,tlens[t]*2,f); fclose(f);
        int ua, ub; double sa, sb;
        int da = eval_lim(in2, ref2, tlens[t], TP_P18_0, TP_P38_0, &ua, &sa);
        int db = eval_lim(in2, ref2, tlens[t], p18, p38, &ub, &sb);
        printf("  %-25s: %4d(u%d) -> %4d(u%d)\n", tnames[t], da, ua, db, ub);
        free(in2); free(ref2);
    }

    printf("\nRefined TP_P18_K:\n");
    for (int k = 0; k < 12; k++)
        printf("  [%2d]: %+.10ff (0x%08x, delta=%+5d ULP)\n", k, p18[k], f2u(p18[k]), (int)(f2u(p18[k])-f2u(TP_P18_0[k])));
    printf("Refined TP_P38_K:\n");
    for (int k = 0; k < 12; k++)
        printf("  [%2d]: %+.10ff (0x%08x, delta=%+5d ULP)\n", k, p38[k], f2u(p38[k]), (int)(f2u(p38[k])-f2u(TP_P38_0[k])));
    return 0;
}
