#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void butter_sec_d(double fc, double sr, double q, int hp, double out[5]) {
    double K = tan(M_PI * fc / sr);
    double norm = 1.0 / (1.0 + K / q + K * K);
    if (hp) { out[0] = norm; out[1] = -2.0 * norm; out[2] = norm; }
    else    { out[0] = K * K * norm; out[1] = 2.0 * out[0]; out[2] = out[0]; }
    out[3] = 2.0 * (K * K - 1.0) * norm;
    out[4] = (1.0 - K / q + K * K) * norm;
}

static void read_f32(const char *path, float **out, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    *out = malloc((size_t)sz); fread(*out, 1, (size_t)sz, f); fclose(f);
    *n_out = (size_t)sz / 4;
}

int main(void) {
    float *tone3, *ref_hf, *test7k;
    size_t nt, nr, n7;
    read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &tone3, &nt);
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &ref_hf, &nr);
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/test7k.f32", &test7k, &n7);

    double secs[3][5];
    butter_sec_d(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 3.0 / 8.0)), 1, secs[0]);
    butter_sec_d(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 1.0 / 8.0)), 1, secs[1]);
    butter_sec_d(13000.0, 48000.0, 1.0 / sqrt(2.0), 0, secs[2]);
    double c30[30];
    for (int s = 0; s < 3; s++) {
        memcpy(c30 + (s * 2 + 0) * 5, secs[s], 40);
        memcpy(c30 + (s * 2 + 1) * 5, secs[s], 40);
    }
    vDSP_biquadm_Setup sm3 = vDSP_biquadm_CreateSetup(c30, 3, 2);

    /* 1. Check 7 kHz test signal (target blk 55 = 0x3f40f253) */
    float oL[512], oR[512], xL7[512], xR7[512];
    float dD = 0.0f;
    for (int b = 0; b <= 55; b++) {
        for (int i = 0; i < 512; i++) { xL7[i] = test7k[(b*512+i)*2]; xR7[i] = test7k[(b*512+i)*2+1]; }
        const float *ins[2] = {xL7, xR7}; float *outs[2] = {oL, oR};
        vDSP_biquadm(sm3, ins, 1, outs, 1, 512);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(xL7,1,&eL,512); vDSP_svesq(xR7,1,&eR,512);
        vDSP_svesq(oL,1,&bL,512); vDSP_svesq(oR,1,&bR,512);
        float rf = sqrtf((eL+eR)/1024.0f), rb = sqrtf((bL+bR)/1024.0f);
        float d_blk = (float)(20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6));
        float r = expf(-512.0f / 4800.0f);
        dD = fmaf(1.0f - r, d_blk - dD, dD);
        float s_db = 0.5f * (dD + 30.0f); if (s_db > 0) s_db = 0; if (s_db < -5) s_db = -5;
        float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
        if (b == 55) printf("7 kHz blk 55: biquadm(ord=1) sf=0x%08x (oracle=0x3f40f253, du=%+d)\n",
                            f2u(sf), (int)f2u(sf) - 0x3f40f253);
    }

    /* 2. Check system_sounds first 20 differing blocks with vDSP_biquadm(ord=1)! */
    vDSP_biquadm_ResetState(sm3);
    size_t n_frames = nt / 4;
    float *inL = malloc(n_frames * 4), *inR = malloc(n_frames * 4);
    for (size_t i = 0; i < n_frames; i++) { inL[i] = tone3[4*i+2]; inR[i] = tone3[4*i+3]; }
    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);
    dD = 0.0f;
    int shown = 0, n_diff_blks = 0;
    float bL[512], bR[512], wL[512], wR[512];
    for (size_t pos = 0; pos < n_frames; pos += 512) {
        size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
        const float *xL = inL + pos, *xR = inR + pos;
        const float *ins[2] = {xL, xR}; float *outs[2] = {oL, oR};
        vDSP_biquadm(sm3, ins, 1, outs, 1, n);
        float eL=0, eR=0, bLs=0, bRs=0;
        vDSP_svesq(xL,1,&eL,n); vDSP_svesq(xR,1,&eR,n);
        vDSP_svesq(oL,1,&bLs,n); vDSP_svesq(oR,1,&bRs,n);
        float rf = sqrtf((eL+eR)/(float)(2*n)), rb = sqrtf((bLs+bRs)/(float)(2*n));
        float d_blk = (float)(20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6));
        float r = expf(-(float)n / 4800.0f);
        dD = fmaf(1.0f - r, d_blk - dD, dD);
        float s_db = 0.5f * (dD + 30.0f); if (s_db > 0) s_db = 0; if (s_db < -5) s_db = -5;
        float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
        float inv_sf = 1.0f / sf;
        for (size_t i = 0; i < n; i++) {
            float uL = xL[i]*sf; if (uL>sat_clamp) uL=sat_clamp; else if (uL<-sat_clamp) uL=-sat_clamp;
            float uR = xR[i]*sf; if (uR>sat_clamp) uR=sat_clamp; else if (uR<-sat_clamp) uR=-sat_clamp;
            bL[i] = uL; bR[i] = uR;
        }
        vDSP_vpoly(sat_poly, 1, bL, 1, wL, 1, n, 3);
        vDSP_vpoly(sat_poly, 1, bR, 1, wR, 1, n, 3);
        int nd = 0;
        for (size_t i = 0; i < n; i++) {
            if (f2u(wL[i]*inv_sf) != f2u(ref_hf[(pos+i)*2])) nd++;
            if (f2u(wR[i]*inv_sf) != f2u(ref_hf[(pos+i)*2+1])) nd++;
        }
        if (nd > 0) {
            n_diff_blks++;
            /* Find exact du of sf that gives nd==0! */
            int best_du = 999, best_nd = nd;
            for (int du = -20; du <= 20; du++) {
                float sft = u2f(f2u(sf) + (uint32_t)du);
                float isft = 1.0f / sft;
                for (size_t i = 0; i < n; i++) {
                    float uL = xL[i]*sft; if (uL>sat_clamp) uL=sat_clamp; else if (uL<-sat_clamp) uL=-sat_clamp;
                    float uR = xR[i]*sft; if (uR>sat_clamp) uR=sat_clamp; else if (uR<-sat_clamp) uR=-sat_clamp;
                    bL[i] = uL; bR[i] = uR;
                }
                vDSP_vpoly(sat_poly, 1, bL, 1, wL, 1, n, 3);
                vDSP_vpoly(sat_poly, 1, bR, 1, wR, 1, n, 3);
                int ndt = 0;
                for (size_t i = 0; i < n; i++) {
                    if (f2u(wL[i]*isft) != f2u(ref_hf[(pos+i)*2])) ndt++;
                    if (f2u(wR[i]*isft) != f2u(ref_hf[(pos+i)*2+1])) ndt++;
                }
                if (ndt < best_nd) { best_nd = ndt; best_du = du; if (ndt == 0) break; }
            }
            if (shown < 20) {
                printf("  blk %4zu: nd=%4d | sf=0x%08x -> oracle du=%+3d (nd=%d) | rf=%.3e rb=%.3e dD=%.4f\n",
                       pos/512, nd, f2u(sf), best_du, best_nd, rf, rb, dD);
                shown++;
            }
        }
    }
    printf("Total diff blocks: %d / %zu\n", n_diff_blks, (n_frames+511)/512);
    return 0;
}
