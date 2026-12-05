#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Test b0_fix=0 vs b0_fix=1 AND old sf vs new expf(s_db + blk_db) on speech LF sat_only AND HF os=0 de=12!
static int run_sat_only(const float *in2, const float *ref, size_t N, int b0_fix, int new_sf, int use_de, double max_sat_db) {
    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
    double det_c[30];
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        if (b0_fix && s == 1) b0 = u2f(f2u(b0) - 1);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
            det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
        }
    }
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    vDSP_biquadm_Setup de_pre = NULL, de_post = NULL;
    if (use_de) {
        static const uint32_t POST_HEX[5] = { 0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd8u, 0x3e8a4959u };
        static const uint32_t PRE_HEX[5]  = { 0x3ec672e7u, 0xbe2ea8e2u, 0x3dd66598u, 0xbf1c042cu, 0xbd8cff31u };
        double cpre[10], cpost[10];
        for (int ch = 0; ch < 2; ch++) for (int k = 0; k < 5; k++) {
            cpre[ch*5+k] = (double)u2f(PRE_HEX[k]);
            cpost[ch*5+k] = (double)u2f(POST_HEX[k]);
        }
        de_pre = vDSP_biquadm_CreateSetup(cpre, 1, 2);
        de_post = vDSP_biquadm_CreateSetup(cpost, 1, 2);
    }

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    float max_sat_lin = (float)pow(10.0, max_sat_db / 20.0);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    float D = 0.0f;
    int diffs = 0, blks = 0;
    const int nblk = (int)((N + 511) / 512);
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        float blk_pk = 0.0f;
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1];
            if (fabsf(bufL[i]) > blk_pk) blk_pk = fabsf(bufL[i]);
            if (fabsf(bufR[i]) > blk_pk) blk_pk = fabsf(bufR[i]);
        }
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

        float blk_scale = (blk_pk > max_sat_lin) ? (max_sat_lin / blk_pk) : 1.0f;
        float sf;
        if (new_sf) {
            float blk_db = 20.0f * log10f(blk_scale + 1e-6f);
            float t = s_db + blk_db;
            sf = expf(t * (float)(M_LN10 / 20.0));
        } else {
            sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(blk_scale + 1e-6f));
        }
        float inv_sf = 1.0f / sf;
        if (use_de) {
            const float *di[2] = { bufL, bufR }; float *do2[2] = { bufL, bufR };
            vDSP_biquadm(de_pre, di, 1, do2, 1, n);
        }
        for (size_t i = 0; i < n; i++) {
            float ul = bufL[i]*sf; if(ul>clip)ul=clip; else if(ul<-clip)ul=-clip; bufL[i]=ul;
            float ur = bufR[i]*sf; if(ur>clip)ur=clip; else if(ur<-clip)ur=-clip; bufR[i]=ur;
        }
        vDSP_vpoly(poly, 1, bufL, 1, bufL, 1, n, 3);
        vDSP_vpoly(poly, 1, bufR, 1, bufR, 1, n, 3);
        for (size_t i = 0; i < n; i++) { bufL[i] *= inv_sf; bufR[i] *= inv_sf; }
        if (use_de) {
            const float *di[2] = { bufL, bufR }; float *do2[2] = { bufL, bufR };
            vDSP_biquadm(de_post, di, 1, do2, 1, n);
        }
        int bd = 0;
        for (size_t i = 0; i < n; i++) {
            if (f2u(bufL[i]) != f2u(ref[(pos+i)*2+0])) bd++;
            if (f2u(bufR[i]) != f2u(ref[(pos+i)*2+1])) bd++;
        }
        if (bd) { diffs += bd; blks++; }
    }
    vDSP_biquadm_DestroySetup(ms);
    if (de_pre) vDSP_biquadm_DestroySetup(de_pre);
    if (de_post) vDSP_biquadm_DestroySetup(de_post);
    printf("  b0_fix=%d new_sf=%d -> diffs=%6d | blks=%3d\n", b0_fix, new_sf, diffs, blks);
    return diffs;
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 8), *r0 = malloc(N * 8), *r12 = malloc(N * 8);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N*2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path, "rb"); fread(r0, 4, N*2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de12.f32", dir); f = fopen(path, "rb"); fread(r12, 4, N*2, f); fclose(f);

    printf("=== HF sat_only os=0 de=0 (1,226,268 samples) ===\n");
    for (int bf = 0; bf < 2; bf++) for (int ns = 0; ns < 2; ns++)
        run_sat_only(in2, r0, N, bf, ns, 0, 1.0);

    printf("=== HF sat_only os=0 de=12 (1,226,268 samples) ===\n");
    for (int bf = 0; bf < 2; bf++) for (int ns = 0; ns < 2; ns++)
        run_sat_only(in2, r12, N, bf, ns, 1, 1.0);
    return 0;
}
