#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static int run_test(const float *in2, const float *ref, size_t N, int b0_fix, int new_sf, int log_mode, double max_sat_db) {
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
        if (b0_fix == 1 && s == 1) b0 = u2f(f2u(b0) - 1);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
            det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
        }
    }
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    float max_sat_lin = (float)pow(10.0, max_sat_db / 20.0);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    float D = 0.0f, one = 1.0f;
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
        float x = rb / (rf + 1e-6f) + 1e-6f;
        float d = 0.0f;
        if (log_mode == 0) d = 20.0f * log10f(x);
        else if (log_mode == 1) vDSP_vdbcon(&x, 1, &one, &d, 1, 1, 1);
        else if (log_mode == 2) d = (float)(20.0 * log10((double)x));
        float r = expf(-(float)n / 4800.0f);
        D = fmaf(1.0f - r, d - D, D);
        float s_db = 0.5f * (D + 30.0f);
        if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
        float blk_scale = (blk_pk > max_sat_lin) ? (max_sat_lin / blk_pk) : 1.0f;
        float sf;
        if (new_sf) {
            float blk_db = 20.0f * log10f(blk_scale + 1e-6f);
            sf = expf((s_db + blk_db) * (float)(M_LN10 / 20.0));
        } else {
            sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(blk_scale + 1e-6f));
        }
        float inv_sf = 1.0f / sf;
        for (size_t i = 0; i < n; i++) {
            float ul = bufL[i]*sf; if(ul>clip)ul=clip; else if(ul<-clip)ul=-clip; bufL[i]=ul;
            float ur = bufR[i]*sf; if(ur>clip)ur=clip; else if(ur<-clip)ur=-clip; bufR[i]=ur;
        }
        vDSP_vpoly(poly, 1, bufL, 1, bufL, 1, n, 3);
        vDSP_vpoly(poly, 1, bufR, 1, bufR, 1, n, 3);
        int bd = 0;
        for (size_t i = 0; i < n; i++) {
            if (f2u(bufL[i]*inv_sf) != f2u(ref[(pos+i)*2+0])) bd++;
            if (f2u(bufR[i]*inv_sf) != f2u(ref[(pos+i)*2+1])) bd++;
        }
        if (bd) { diffs += bd; blks++; }
    }
    vDSP_biquadm_DestroySetup(ms);
    return diffs;
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N_sp = 464766, N_hf = 613134;
    float *sp_in = malloc(N_sp*8), *sp_ref = malloc(N_sp*8);
    float *hf_in = malloc(N_hf*8), *hf_ref = malloc(N_hf*8);
    snprintf(path, sizeof(path), "%s/speech_lf_in.f32", dir); FILE *f = fopen(path,"rb"); fread(sp_in,4,N_sp*2,f); fclose(f);
    snprintf(path, sizeof(path), "%s/speech_lf_sat_ref.f32", dir); f = fopen(path,"rb"); fread(sp_ref,4,N_sp*2,f); fclose(f);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); f = fopen(path,"rb"); fread(hf_in,4,N_hf*2,f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path,"rb"); fread(hf_ref,4,N_hf*2,f); fclose(f);

    const char *ln[] = {"20*log10f", "vdbcon   ", "20*log10d"};
    for (int lm = 0; lm < 3; lm++) {
        for (int bf = 0; bf < 2; bf++) {
            for (int ns = 0; ns < 2; ns++) {
                int dsp = run_test(sp_in, sp_ref, N_sp, bf, ns, lm, 1.0);
                int dhf = run_test(hf_in, hf_ref, N_hf, bf, ns, lm, 1.0);
                printf("lm=%s bf=%d new_sf=%d | speech_LF=%5d | syssounds_HF=%5d\n", ln[lm], bf, ns, dsp, dhf);
            }
        }
    }
    return 0;
}
