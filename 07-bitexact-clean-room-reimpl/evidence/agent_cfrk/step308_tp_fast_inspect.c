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

typedef struct {
    const char *name;
    size_t n_frames;
    float *in2;
    float *ref2;
    int *active_blks;
    int n_active;
} Track;

static float g_whs[24];
static float g_Teff;

static int eval_track_full(const Track *tr, const float p18[12], const float p38[12], int mode, int *max_ulp_out, int verbose) {
    float ph[4][12], phr[4][12];
    double phd[4][12];
    for (int m = 0; m < 12; m++) {
        ph[0][m] = p18[11 - m]; ph[1][m] = p38[11 - m];
        ph[2][m] = p38[m];      ph[3][m] = p18[m];
    }
    for (int p = 0; p < 4; p++)
        for (int i = 0; i < 12; i++) { phr[p][i] = ph[p][11 - i]; phd[p][i] = (double)phr[p][i]; }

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
    const size_t N = tr->n_frames;
    for (size_t pos = 0; pos < N; pos += 512) {
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        int blk_active = 0;
        for (size_t i = 0; i < n; i++) {
            bufL[i] = tr->in2[(pos+i)*2 + 0];
            bufR[i] = tr->in2[(pos+i)*2 + 1];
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
                if (mode == 0) vDSP_conv(tp_pad, 1, ph[p] + 11, -1, tp_out, 1, n, 12);
                else if (mode == 1) {
                    for (size_t i = 0; i < n; i++) {
                        double s = 0.0; for (int k = 0; k < 12; k++) s += (double)tp_pad[i + k] * phd[p][k];
                        tp_out[i] = (float)s;
                    }
                } else if (mode == 2) {
                    // double conv + double gi = T_eff / pk?
                    for (size_t i = 0; i < n; i++) {
                        double s = 0.0; for (int k = 0; k < 12; k++) s += (double)tp_pad[i + k] * phd[p][k];
                        tp_out[i] = (float)s;
                    }
                }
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
        int bd = 0, bu = 0;
        for (size_t i = 0; i < n; i++) {
            float rL = tr->ref2[(pos+i)*2 + 0], rR = tr->ref2[(pos+i)*2 + 1];
            if (f2u(bufL[i]) != f2u(rL)) { bd++; int u = ulp_abs(bufL[i], rL); if (u > bu) bu = u; }
            if (f2u(bufR[i]) != f2u(rR)) { bd++; int u = ulp_abs(bufR[i], rR); if (u > bu) bu = u; }
        }
        diffs += bd; if (bu > max_u) max_u = bu;
        if (verbose && bd > 0) printf("  %s blk %4zu: bd=%4d max_u=%d\n", tr->name, pos/512, bd, bu);
    }
    if (max_ulp_out) *max_ulp_out = max_u;
    return diffs;
}

int main(void) {
    double sw = 0.0;
    for (int i = 0; i < 24; i++) sw += sin(M_PI * (i + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int i = 0; i < 24; i++) g_whs[i] = (float)sin(M_PI * (i + 1) / 25.0) * inv_sw;
    g_Teff = (float)(pow(10.0, -3.0 / 20.0) * (double)u2f(0x3f7fffd9u));

    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    const char *tnames[3] = {"system_sounds_v100_Poff", "speech_v100_Poff", "stepped_pink_v100_Pdef"};
    size_t tlens[3] = {613134, 464766, 768000};
    Track trs[3];
    for (int t = 0; t < 3; t++) {
        trs[t].name = tnames[t]; trs[t].n_frames = tlens[t];
        trs[t].in2 = malloc(tlens[t] * 8); trs[t].ref2 = malloc(tlens[t] * 8);
        char p[512];
        snprintf(p, sizeof(p), "%s/lf_sat_%s.f32", dir, tnames[t]);
        FILE *f = fopen(p, "rb"); fread(trs[t].in2, 4, tlens[t]*2, f); fclose(f);
        snprintf(p, sizeof(p), "%s/lf_ref_%s.f32", dir, tnames[t]);
        f = fopen(p, "rb"); fread(trs[t].ref2, 4, tlens[t]*2, f); fclose(f);
    }

    int d[3], u[3];
    printf("=== Baseline mode 0 (vDSP_conv) ===\n");
    for (int t = 0; t < 3; t++) d[t] = eval_track_full(&trs[t], TP_P18_0, TP_P38_0, 0, &u[t], 1);
    printf("Mode 0: sys=%d(u%d) speech=%d(u%d) pink=%d(u%d) tot=%d\n", d[0], u[0], d[1], u[1], d[2], u[2], d[0]+d[1]+d[2]);

    printf("\n=== Baseline mode 1 (double 12-tap) ===\n");
    for (int t = 0; t < 3; t++) d[t] = eval_track_full(&trs[t], TP_P18_0, TP_P38_0, 1, &u[t], 0);
    printf("Mode 1: sys=%d(u%d) speech=%d(u%d) pink=%d(u%d) tot=%d\n", d[0], u[0], d[1], u[1], d[2], u[2], d[0]+d[1]+d[2]);

    // Check CD on mode 0 (fast: 2 passes, steps 4,2,1)
    float p18[12], p38[12];
    memcpy(p18, TP_P18_0, sizeof(p18)); memcpy(p38, TP_P38_0, sizeof(p38));
    int best = 0; for (int t = 0; t < 3; t++) best += eval_track_full(&trs[t], p18, p38, 0, NULL, 0);
    int steps[] = {4, 2, 1};
    for (int pass = 0; pass < 2; pass++) {
        for (int si = 0; si < 3; si++) {
            int st = steps[si];
            for (int arr = 0; arr < 2; arr++) {
                float *a = arr ? p38 : p18;
                for (int k = 0; k < 12; k++) {
                    uint32_t base = f2u(a[k]);
                    for (int sgn = -1; sgn <= 1; sgn += 2) {
                        a[k] = u2f(base + (uint32_t)(sgn * st));
                        int tot = 0;
                        for (int t = 0; t < 3; t++) tot += eval_track_full(&trs[t], p18, p38, 0, NULL, 0);
                        if (tot < best) { best = tot; base = f2u(a[k]); }
                        else a[k] = u2f(base);
                    }
                }
            }
        }
    }
    for (int t = 0; t < 3; t++) d[t] = eval_track_full(&trs[t], p18, p38, 0, &u[t], 0);
    printf("\nCD mode 0: sys=%d(u%d) speech=%d(u%d) pink=%d(u%d) tot=%d\n", d[0], u[0], d[1], u[1], d[2], u[2], d[0]+d[1]+d[2]);
    for (int k = 0; k < 12; k++) if (f2u(p18[k]) != f2u(TP_P18_0[k]))
        printf("  P18[%2d]: 0x%08x -> 0x%08x (%+d)\n", k, f2u(TP_P18_0[k]), f2u(p18[k]), (int)(f2u(p18[k])-f2u(TP_P18_0[k])));
    for (int k = 0; k < 12; k++) if (f2u(p38[k]) != f2u(TP_P38_0[k]))
        printf("  P38[%2d]: 0x%08x -> 0x%08x (%+d)\n", k, f2u(TP_P38_0[k]), f2u(p38[k]), (int)(f2u(p38[k])-f2u(TP_P38_0[k])));
    return 0;
}
