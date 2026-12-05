#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 2 * 4);
    float *ref = malloc(N * 2 * 4);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir);
    FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir);
    f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);

    // Setup detector biquadm (Proakis/Mitra f32 FMA)
    double det_c[30];
    const int orders[3] = { 4, 4, 2 };
    const int sidxs[3]  = { 0, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
    const int ishps[3]  = { 1, 1, 0 };
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10 + ch*5 + 0] = (double)b0;
            det_c[s*10 + ch*5 + 1] = (double)b1;
            det_c[s*10 + ch*5 + 2] = (double)b0;
            det_c[s*10 + ch*5 + 3] = (double)a1;
            det_c[s*10 + ch*5 + 4] = (double)a2;
        }
    }
    vDSP_biquadm_Setup det_setup = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    // Precompute per-block eL, eR, bL, bR, blk_pk
    const int nblk = (int)((N + 511) / 512);
    float *rms_f = malloc(nblk * 4);
    float *rms_b = malloc(nblk * 4);
    float *e_f = malloc(nblk * 4);
    float *e_b = malloc(nblk * 4);
    int *bn = malloc(nblk * 4);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        bn[b] = (int)n;
        for (size_t i = 0; i < n; i++) { bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1]; }
        const float *ins[2] = { bufL, bufR };
        float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(det_setup, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        e_f[b] = (eL + eR) / (float)(2 * n);
        e_b[b] = (bL + bR) / (float)(2 * n);
        rms_f[b] = sqrtf(e_f[b]);
        rms_b[b] = sqrtf(e_b[b]);
    }

    // Print blk 298..305 and blk 948..958
    printf("=== Deep silence blocks ===\n");
    int probes[] = {298, 299, 300, 301, 302, 303, 949, 950, 951, 952, 953, 954, 955, 1061, 1062, 1063, 1064, 1065};
    for (int pi = 0; pi < 18; pi++) {
        int b = probes[pi];
        printf("  blk %4d: rms_f=%.4e rms_b=%.4e ratio_raw=%.4e\n", b, rms_f[b], rms_b[b],
               rms_f[b] > 0 ? rms_b[b]/rms_f[b] : 0.0f);
    }

    // Test variants of d_blk AND sf computation!
    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);

    const char *vnames[] = {
        "0: base: 20*log10f(rb/(rf+1e-6)+1e-6) + double pow",
        "1: 20*log10f(fmaxf(rb/(rf+1e-6), 1e-6))",
        "2: 20*log10f(fmaxf(rb/fmaxf(rf,1e-6), 1e-6))",
        "3: 20*log10f(rb/(rf+1e-12)+1e-6)",
        "4: 20*log10f(rb/(rf+1e-10)+1e-6)",
        "5: 20*log10f(rb/(rf+1e-8)+1e-6)",
        "6: 20*log10f(rb/(rf+1e-7)+1e-6)",
        "7: 10*log10f(eb/(ef+1e-12)+1e-12)",
        "8: fmaxf(-120, 20*log10f(rb/(rf+1e-12)))",
        "9: 20*log10f((rb+1e-12)/(rf+1e-6))",
        "10: base + powf(10.0f, s_db/20.0f)",
        "11: base + expf(s_db * (ln10/20))",
        "12: base + exp2f(s_db * (log2(10)/20))",
        "13: base + (float)pow(10, s_db*0.05) * (1+1e-6f) in f32",
        "14: base + __exp10f(s_db/20.0f)",
        "15: base + __exp10f(s_db*0.05f)",
        "16: v7 + __exp10f(s_db*0.05f)",
        "17: v2 + __exp10f(s_db*0.05f)",
        "18: 20*log10f(rb/rf) if rf>0 else -120, clamp -120",
        "19: 20*log10f(rb/(rf+FLT_MIN)+1e-6)",
        "20: 20*log10f(rb/(rf+1e-6f)+1e-12f)",
        "21: vDSP_vdbcon(rb/(rf+1e-6)+1e-6)",
        "22: 20*log10f(rb/fmaxf(rf,1e-12)+1e-6)",
        "23: 20*log10f(rb/(rf+1e-20f)+1e-6f)",
    };

    for (int v = 0; v < 24; v++) {
        float D = 0.0f;
        int tot_diffs = 0, blk_diffs = 0;
        int d_hi = 0, d_lo = 0;
        for (int b = 0; b < nblk; b++) {
            size_t pos = (size_t)b * 512;
            size_t n = (size_t)bn[b];
            float rf = rms_f[b], rb = rms_b[b];
            float d_blk = 0.0f;
            if (v == 0 || (v >= 10 && v <= 15)) d_blk = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f);
            else if (v == 1) d_blk = 20.0f * log10f(fmaxf(rb / (rf + 1e-6f), 1e-6f));
            else if (v == 2 || v == 17) d_blk = 20.0f * log10f(fmaxf(rb / fmaxf(rf, 1e-6f), 1e-6f));
            else if (v == 3) d_blk = 20.0f * log10f(rb / (rf + 1e-12f) + 1e-6f);
            else if (v == 4) d_blk = 20.0f * log10f(rb / (rf + 1e-10f) + 1e-6f);
            else if (v == 5) d_blk = 20.0f * log10f(rb / (rf + 1e-8f) + 1e-6f);
            else if (v == 6) d_blk = 20.0f * log10f(rb / (rf + 1e-7f) + 1e-6f);
            else if (v == 7 || v == 16) d_blk = 10.0f * log10f(e_b[b] / (e_f[b] + 1e-12f) + 1e-12f);
            else if (v == 8) d_blk = fmaxf(-120.0f, 20.0f * log10f(rb / (rf + 1e-12f) + 1e-30f));
            else if (v == 9) d_blk = 20.0f * log10f((rb + 1e-12f) / (rf + 1e-6f));
            else if (v == 18) d_blk = (rf > 0.0f && rb > 0.0f) ? fmaxf(-120.0f, 20.0f * log10f(rb / rf)) : -120.0f;
            else if (v == 19) d_blk = 20.0f * log10f(rb / (rf + 1.17549435e-38f) + 1e-6f);
            else if (v == 20) d_blk = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-12f);
            else if (v == 21) { float x = rb / (rf + 1e-6f) + 1e-6f, one = 1.0f; vDSP_vdbcon(&x, 1, &one, &d_blk, 1, 1, 1); }
            else if (v == 22) d_blk = 20.0f * log10f(rb / fmaxf(rf, 1e-12f) + 1e-6f);
            else if (v == 23) d_blk = 20.0f * log10f(rb / (rf + 1e-20f) + 1e-6f);

            float r_blk = expf(-(float)n / (0.1f * 48000.0f));
            float omr = 1.0f - r_blk;
            D = fmaf(omr, d_blk - D, D);
            float s_db = 0.5f * (D + 30.0f);
            if (s_db > 0.0f) s_db = 0.0f;
            if (s_db < -5.0f) s_db = -5.0f;

            float sf;
            if (v == 10) sf = powf(10.0f, s_db / 20.0f) * (1.0f + 1e-6f);
            else if (v == 11) sf = expf(s_db * (float)(M_LN10 / 20.0)) * (1.0f + 1e-6f);
            else if (v == 12) sf = exp2f(s_db * (float)(log2(10.0) / 20.0)) * (1.0f + 1e-6f);
            else if (v == 13) sf = (float)pow(10.0, (double)s_db * 0.05) * (1.0f + 1e-6f);
            else if (v == 14) sf = __exp10f(s_db / 20.0f) * (1.0f + 1e-6f);
            else if (v == 15 || v == 16 || v == 17) sf = __exp10f(s_db * 0.05f) * (1.0f + 1e-6f);
            else sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
            float inv_sf = 1.0f / sf;

            int bd = 0;
            for (size_t i = 0; i < n; i++) {
                for (int ch = 0; ch < 2; ch++) {
                    float u = in2[(pos+i)*2+ch] * sf;
                    if (u > clip) u = clip; else if (u < -clip) u = -clip;
                    float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3);
                    y *= inv_sf;
                    if (f2u(y) != f2u(ref[(pos+i)*2+ch])) bd++;
                }
            }
            if (bd) {
                tot_diffs += bd; blk_diffs++;
                if (b == 302 || b == 954 || b == 1065) d_hi++;
            }
        }
        printf("%-55s | diffs=%6d | blks=%3d | sil_hits=%d/3\n", vnames[v], tot_diffs, blk_diffs, d_hi);
    }
    return 0;
}
