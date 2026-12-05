#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static int test_coeffs(const float *in2, const float *ref, size_t N, const double det_c[30]) {
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    float D = 0.0f, blk_db = 20.0f * log10f(1.0f + 1e-6f);
    int diffs = 0;
    const int nblk = (int)((N + 511) / 512);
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
        float sf = expf((s_db + blk_db) * (float)(M_LN10 / 20.0));
        float inv_sf = 1.0f / sf;
        for (size_t i = 0; i < n; i++) {
            float ul = bufL[i]*sf; if(ul>clip)ul=clip; else if(ul<-clip)ul=-clip; bufL[i]=ul;
            float ur = bufR[i]*sf; if(ur>clip)ur=clip; else if(ur<-clip)ur=-clip; bufR[i]=ur;
        }
        vDSP_vpoly(poly, 1, bufL, 1, bufL, 1, n, 3);
        vDSP_vpoly(poly, 1, bufR, 1, bufR, 1, n, 3);
        for (size_t i = 0; i < n; i++) {
            if (f2u(bufL[i]*inv_sf) != f2u(ref[(pos+i)*2+0])) diffs++;
            if (f2u(bufR[i]*inv_sf) != f2u(ref[(pos+i)*2+1])) diffs++;
        }
    }
    vDSP_biquadm_DestroySetup(ms);
    return diffs;
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 8), *r0 = malloc(N * 8);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N*2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path, "rb"); fread(r0, 4, N*2, f); fclose(f);

    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };

    // Test 10 clean analytical Butterworth coefficient formulas!
    const char *names[] = {
        "0: PM fma (base)",
        "1: PM fma + s1_b0-1",
        "2: PM Q-form alpha=sw/(2*Q) [f32 Q]",
        "3: PM Q-form alpha=sw/(2*Q) [1/(2*sp)]",
        "4: RBJ f32 alpha=sp*sw",
        "5: RBJ f32 alpha=sw/(2*Q)",
        "6: PM f32 (1.0f + (-a1 + a2)) * 0.25f",
        "7: PM f32 (1.0f - (a1 - a2)) * 0.25f",
        "8: PM f32 b0=0.25f*(1+a2) - 0.25f*a1",
        "9: PM fma with double w0 -> cos/sin -> f32",
        "10: PM f32 K=tan(w0/2) [f32]",
        "11: PM f32 a2=(1-sp*sw)/(1+sp*sw) [fma only num]",
        "12: PM f32 beta=0.5*(1-sp*sw)/(1+sp*sw) [Proakis literal!]",
        "13: PM fma beta=0.5*fma(-sp,sw,1)/fma(sp,sw,1), gamma=(0.5+beta)*cw",
        "14: PM fma with b0=(0.5+beta+gamma)*0.5 (Proakis literal!)",
    };
    for (int m = 0; m < 15; m++) {
        double c[30];
        for (int s = 0; s < 3; s++) {
            float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
            float cw = cosf(w0), sw = sinf(w0);
            float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
            float a2 = 0, a1 = 0, b0 = 0, b1 = 0;
            if (m == 0 || m == 1) {
                a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
                if (m == 1 && s == 1) b0 = u2f(f2u(b0) - 1);
            } else if (m == 2) {
                float Q = (float)(1.0 / (2.0 * sin(M_PI * (2*sidxs[s]+1) / (2.0*orders[s]))));
                float alpha = sw / (2.0f * Q);
                a2 = (1.0f - alpha) / (1.0f + alpha);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
            } else if (m == 3) {
                float Q = 1.0f / (2.0f * sp);
                float alpha = sw / (2.0f * Q);
                a2 = (1.0f - alpha) / (1.0f + alpha);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
            } else if (m == 4) {
                float alpha = sp * sw;
                float a0 = 1.0f + alpha;
                a2 = (1.0f - alpha) / a0;
                a1 = (-2.0f * cw) / a0;
                b0 = (ishps[s] ? ((1.0f + cw) * 0.5f) : ((1.0f - cw) * 0.5f)) / a0;
            } else if (m == 5) {
                float Q = (float)(1.0 / (2.0 * sin(M_PI * (2*sidxs[s]+1) / (2.0*orders[s]))));
                float alpha = sw / (2.0f * Q);
                float a0 = 1.0f + alpha;
                a2 = (1.0f - alpha) / a0;
                a1 = (-2.0f * cw) / a0;
                b0 = (ishps[s] ? ((1.0f + cw) * 0.5f) : ((1.0f - cw) * 0.5f)) / a0;
            } else if (m == 6) {
                a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? ((1.0f + (-a1 + a2)) * 0.25f) : ((1.0f + (a1 + a2)) * 0.25f);
            } else if (m == 7) {
                a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? ((1.0f - (a1 - a2)) * 0.25f) : ((1.0f + (a1 + a2)) * 0.25f);
            } else if (m == 8) {
                a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? (0.25f * (1.0f + a2) - 0.25f * a1) : (0.25f * (1.0f + a2) + 0.25f * a1);
            } else if (m == 9) {
                double w0d = 2.0 * M_PI * fcs[s] / 48000.0;
                cw = (float)cos(w0d); sw = (float)sin(w0d);
                a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
            } else if (m == 10) {
                float K = tanf(w0 * 0.5f);
                float d = 1.0f / (1.0f + 2.0f * sp * K + K * K);
                a1 = 2.0f * (K * K - 1.0f) * d;
                a2 = (1.0f - 2.0f * sp * K + K * K) * d;
                b0 = (ishps[s] ? 1.0f : (K * K)) * d;
            } else if (m == 11) {
                a2 = fmaf(-sp, sw, 1.0f) / (1.0f + sp * sw);
                a1 = -(1.0f + a2) * cw;
                b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
            } else if (m == 12) {
                float beta = 0.5f * (1.0f - sp * sw) / (1.0f + sp * sw);
                float gamma = (0.5f + beta) * cw;
                float alpha = ishps[s] ? (0.5f * (0.5f + beta + gamma)) : (0.5f * (0.5f + beta - gamma));
                b0 = alpha; a1 = -2.0f * gamma; a2 = 2.0f * beta;
            } else if (m == 13) {
                float beta = 0.5f * (fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f));
                float gamma = (0.5f + beta) * cw;
                float alpha = ishps[s] ? (0.5f * ((0.5f + beta) + gamma)) : (0.5f * ((0.5f + beta) - gamma));
                b0 = alpha; a1 = -2.0f * gamma; a2 = 2.0f * beta;
            } else if (m == 14) {
                float beta = 0.5f * (fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f));
                float gamma = (0.5f + beta) * cw;
                float alpha = ishps[s] ? (0.5f * (0.5f + (beta + gamma))) : (0.5f * (0.5f + (beta - gamma)));
                b0 = alpha; a1 = -2.0f * gamma; a2 = 2.0f * beta;
            }
            b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
            for (int ch = 0; ch < 2; ch++) {
                c[s*10+ch*5+0]=b0; c[s*10+ch*5+1]=b1; c[s*10+ch*5+2]=b0;
                c[s*10+ch*5+3]=a1; c[s*10+ch*5+4]=a2;
            }
        }
        int d = test_coeffs(in2, r0, N, c);
        printf("%-65s | diffs=%6d\n", names[m], d);
    }
    return 0;
}
