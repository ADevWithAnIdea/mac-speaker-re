#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static int eval_det(const float *in2, const float *ref, size_t N, const double det_c[30], int *big_out) {
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    const int nblk = (int)((N + 511) / 512);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    float D = 0.0f;
    int blks = 0, big = 0;
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        for (size_t i = 0; i < n; i++) { bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1]; }
        const float *ins[2] = { bufL, bufR }; float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(ms, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        float rf = sqrtf((eL + eR) / (float)(2*n));
        float rb = sqrtf((bL + bR) / (float)(2*n));
        float d = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f);
        float r = expf(-(float)n / 4800.0f);
        D = fmaf(1.0f - r, d - D, D);
        float s_db = 0.5f * (D + 30.0f);
        if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
        float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
        float inv_sf = 1.0f / sf;
        int bd = 0;
        for (size_t i = 0; i < n; i++) for (int ch = 0; ch < 2; ch++) {
            float u = in2[(pos+i)*2+ch] * sf;
            if (u > clip) u = clip; else if (u < -clip) u = -clip;
            float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3);
            y *= inv_sf;
            if (f2u(y) != f2u(ref[(pos+i)*2+ch])) { bd = 1; break; }
        }
        if (bd) { blks++; if (b==302||b==954||b==1065||b==1137||b==1163) big++; }
    }
    vDSP_biquadm_DestroySetup(ms);
    if (big_out) *big_out = big;
    return blks;
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 2 * 4);
    float *ref = malloc(N * 2 * 4);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);

    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };

    // Build baseline
    double base_c[30];
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            base_c[s*10+ch*5+0]=b0; base_c[s*10+ch*5+1]=b1; base_c[s*10+ch*5+2]=b0;
            base_c[s*10+ch*5+3]=a1; base_c[s*10+ch*5+4]=a2;
        }
    }
    int big0; int b0_cnt = eval_det(in2, ref, N, base_c, &big0);
    printf("Baseline: blks=%d big=%d/5\n", b0_cnt, big0);

    // Test single-ULP perturbations of (b0, a1, a2) on each of the 3 sections!
    printf("Single-ULP sensitivity of det_c (section s, param b0/a1/a2, +/-1 ULP):\n");
    const char *pnames[] = {"b0(and b1,b2)", "a1", "a2"};
    for (int s = 0; s < 3; s++) {
        for (int p = 0; p < 3; p++) {
            for (int du = -2; du <= 2; du++) {
                if (du == 0) continue;
                double c[30]; memcpy(c, base_c, sizeof(c));
                int idx = (p == 0) ? 0 : (p == 1 ? 3 : 4);
                float v = u2f(f2u((float)c[s*10 + idx]) + (uint32_t)du);
                for (int ch = 0; ch < 2; ch++) {
                    if (p == 0) {
                        c[s*10+ch*5+0] = v;
                        c[s*10+ch*5+1] = ishps[s] ? (-2.0f * v) : (2.0f * v);
                        c[s*10+ch*5+2] = v;
                    } else {
                        c[s*10+ch*5+idx] = v;
                    }
                }
                int big; int bc = eval_det(in2, ref, N, c, &big);
                if (bc < b0_cnt) {
                    printf("  IMPROVED! s=%d %s du=%+d -> blks=%d (big=%d/5)\n", s, pnames[p], du, bc, big);
                }
            }
        }
    }

    // Also test exact alternative Butterworth formulas (no-fma, fn=f/sr, sinf, K=tan(pi*fc/sr), etc.)
    for (int fmode = 0; fmode < 6; fmode++) {
        double c[30];
        for (int s = 0; s < 3; s++) {
            float b0, b1, a1, a2;
            if (fmode == 0) { // no-fma PM
                float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
                float cw = cosf(w0), sw = sinf(w0);
                float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
                a2 = (1.0f - sp * sw) / (1.0f + sp * sw);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? ((1.0f - a1 + a2) * 0.25f) : ((1.0f + a2 + a1) * 0.25f);
                b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
            } else if (fmode == 1) { // fn = (float)fc / (float)sr, w0 = 2*pi*fn (like DeEsser!)
                float fn = (float)fcs[s] / 48000.0f;
                float w0 = (float)(2.0 * M_PI * (double)fn);
                float cw = cosf(w0), sw = sinf(w0);
                float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
                a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
                b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
            } else if (fmode == 2) { // K = tanf(pi * fc / sr)
                float K = tanf((float)(M_PI * fcs[s] / 48000.0));
                float c_p = 2.0f * (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
                float norm = 1.0f / (1.0f + c_p * K + K * K);
                b0 = (ishps[s] ? 1.0f : (K * K)) * norm;
                b1 = (ishps[s] ? -2.0f : (2.0f * K * K)) * norm;
                a1 = 2.0f * (K * K - 1.0f) * norm;
                a2 = (1.0f - c_p * K + K * K) * norm;
            } else if (fmode == 3) { // double K = tan(pi * fc / sr), cast to float
                double K = tan(M_PI * fcs[s] / 48000.0);
                double c_p = 2.0 * sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
                double norm = 1.0 / (1.0 + c_p * K + K * K);
                b0 = (float)((ishps[s] ? 1.0 : (K * K)) * norm);
                b1 = (float)((ishps[s] ? -2.0 : (2.0 * K * K)) * norm);
                a1 = (float)(2.0 * (K * K - 1.0) * norm);
                a2 = (float)((1.0 - c_p * K + K * K) * norm);
            } else if (fmode == 4) { // PM with double cos/sin cast to float
                double w0 = 2.0 * M_PI * fcs[s] / 48000.0;
                float cw = (float)cos(w0), sw = (float)sin(w0);
                float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
                a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
                b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
            } else { // PM with float w0 = 2*pi_f * (fc/sr)
                float w0 = 2.0f * (float)M_PI * ((float)fcs[s] / 48000.0f);
                float cw = cosf(w0), sw = sinf(w0);
                float sp = sinf((float)M_PI * (float)(2 * sidxs[s] + 1) / (float)(2 * orders[s]));
                a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
                b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
            }
            for (int ch = 0; ch < 2; ch++) {
                c[s*10+ch*5+0]=b0; c[s*10+ch*5+1]=b1; c[s*10+ch*5+2]=b0;
                c[s*10+ch*5+3]=a1; c[s*10+ch*5+4]=a2;
            }
        }
        int big; int bc = eval_det(in2, ref, N, c, &big);
        printf("  fmode=%d: blks=%d (big=%d/5)\n", fmode, bc, big);
    }
    return 0;
}
