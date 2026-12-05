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
    float *tone3, *ref_hf;
    size_t nt, nr;
    read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &tone3, &nt);
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &ref_hf, &nr);
    size_t n_frames = nt / 4;
    float *inL = malloc(n_frames * 4), *inR = malloc(n_frames * 4);
    for (size_t i = 0; i < n_frames; i++) { inL[i] = tone3[4*i+2]; inR[i] = tone3[4*i+3]; }

    double secs[3][5];
    butter_sec_d(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 3.0 / 8.0)), 1, secs[0]);
    butter_sec_d(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 1.0 / 8.0)), 1, secs[1]);
    butter_sec_d(13000.0, 48000.0, 1.0 / sqrt(2.0), 0, secs[2]);
    double c30[30], c15[15];
    for (int s = 0; s < 3; s++) {
        memcpy(c30 + (s * 2 + 0) * 5, secs[s], 40);
        memcpy(c30 + (s * 2 + 1) * 5, secs[s], 40);
        memcpy(c15 + s * 5, secs[s], 40);
    }

    /* Compare vDSP_biquadm(3, 2) vs 2x vDSP_biquadm(3, 1)! */
    vDSP_biquadm_Setup sm3_2 = vDSP_biquadm_CreateSetup(c30, 3, 2);
    vDSP_biquadm_Setup sm3_1L = vDSP_biquadm_CreateSetup(c15, 3, 1);
    vDSP_biquadm_Setup sm3_1R = vDSP_biquadm_CreateSetup(c15, 3, 1);
    float *bpL2 = malloc(n_frames*4), *bpR2 = malloc(n_frames*4);
    float *bpL1 = malloc(n_frames*4), *bpR1 = malloc(n_frames*4);
    for (size_t pos = 0; pos < n_frames; pos += 512) {
        size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
        const float *ins[2] = {inL+pos, inR+pos}; float *outs[2] = {bpL2+pos, bpR2+pos};
        vDSP_biquadm(sm3_2, ins, 1, outs, 1, n);
        const float *iL[1] = {inL+pos}, *iR[1] = {inR+pos};
        float *oL[1] = {bpL1+pos}, *oR[1] = {bpR1+pos};
        vDSP_biquadm(sm3_1L, iL, 1, oL, 1, n);
        vDSP_biquadm(sm3_1R, iR, 1, oR, 1, n);
    }
    size_t diff12 = 0;
    for (size_t i = 0; i < n_frames; i++) {
        if (f2u(bpL2[i]) != f2u(bpL1[i]) || f2u(bpR2[i]) != f2u(bpR1[i])) diff12++;
    }
    printf("vDSP_biquadm(3,2) vs 2x(3,1) diffs = %zu\n", diff12);

    /* Inspect blk 180..189 in detail (both vDSP_biquadm and vDSP_biquadD) */
    vDSP_biquad_SetupD sd3 = vDSP_biquad_CreateSetupD(c15, 3);
    double delD[2][8] = {{0}}, din[512], dout[512];
    float *bpLD = malloc(n_frames*4), *bpRD = malloc(n_frames*4);
    for (size_t pos = 0; pos < n_frames; pos += 512) {
        size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
        for (size_t i=0;i<n;i++) din[i] = inL[pos+i];
        vDSP_biquadD(sd3, delD[0], din, 1, dout, 1, n);
        for (size_t i=0;i<n;i++) bpLD[pos+i] = (float)dout[i];
        for (size_t i=0;i<n;i++) din[i] = inR[pos+i];
        vDSP_biquadD(sd3, delD[1], din, 1, dout, 1, n);
        for (size_t i=0;i<n;i++) bpRD[pos+i] = (float)dout[i];
    }
    printf("\n=== Compare bpL2 (biquadm) vs bpLD (biquadD) energy on blks 180..190 ===\n");
    for (size_t b = 180; b <= 190; b++) {
        size_t pos = b * 512;
        float eL=0, eR=0, bL2=0, bR2=0, bLD=0, bRD=0;
        vDSP_svesq(inL+pos,1,&eL,512); vDSP_svesq(inR+pos,1,&eR,512);
        vDSP_svesq(bpL2+pos,1,&bL2,512); vDSP_svesq(bpR2+pos,1,&bR2,512);
        vDSP_svesq(bpLD+pos,1,&bLD,512); vDSP_svesq(bpRD+pos,1,&bRD,512);
        float rf = sqrtf((eL+eR)/1024.0f);
        float rb2 = sqrtf((bL2+bR2)/1024.0f), rbD = sqrtf((bLD+bRD)/1024.0f);
        double d2 = 20.0 * log10((double)rb2 / ((double)rf + 1e-6) + 1e-6);
        double dD = 20.0 * log10((double)rbD / ((double)rf + 1e-6) + 1e-6);
        printf("  blk %3zu: rf=%.4e rb_m=%.6e rb_D=%.6e | d_m=%.6f d_D=%.6f diff=%+.3e\n",
               b, rf, rb2, rbD, d2, dD, d2 - dD);
    }

    /* WAIT A SECOND! Test different log/floor/clamp formulas on bpL2, bpR2!
     * 0: 20*log10(rb/(rf+1e-6) + 1e-6)
     * 1: 20*log10(fmax(rb/(rf+1e-6), 1e-6))
     * 2: 20*log10((rb + 1e-12)/(rf + 1e-6))
     * 3: 20*log10((rb + 1e-6*rf)/(rf + 1e-6))
     * 4: 20*log10(fmax(rb, 1e-6*rf)/(rf + 1e-6))
     * 5: 20*log10f(rb/(rf+1e-6f) + 1e-6f)
     * 6: 20*log10f(fmaxf(rb/(rf+1e-6f), 1e-6f))
     * 7: 20*log10f((rb + 1e-12f)/(rf + 1e-6f))
     * 8: 20*log10(rb/fmax(rf, 1e-6) + 1e-6)
     * 9: 20*log10(fmax(rb/fmax(rf, 1e-6), 1e-6))
     * 10: 20*log10(rb/(rf+1e-6) + 1e-6) with vDSP_svesq in float vs vDSP_rmsqv vs vDSP_measqv
     */
    printf("\n=== Test floor/clamp/log variants on bpL2/bpR2 (vDSP_biquadm ord=1) ===\n");
    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);
    float bL[512], bR[512], wL[512], wR[512];
    for (int fmode = 0; fmode < 12; fmode++) {
        float dD = 0.0f; size_t nd = 0;
        for (size_t pos = 0; pos < n_frames; pos += 512) {
            size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
            const float *xL = inL+pos, *xR = inR+pos, *pL = bpL2+pos, *pR = bpR2+pos;
            float eL=0, eR=0, bLs=0, bRs=0;
            vDSP_svesq(xL,1,&eL,n); vDSP_svesq(xR,1,&eR,n);
            vDSP_svesq(pL,1,&bLs,n); vDSP_svesq(pR,1,&bRs,n);
            float rf = sqrtf((eL+eR)/(float)(2*n)), rb = sqrtf((bLs+bRs)/(float)(2*n));
            float d_blk = 0.0f;
            if (fmode == 0) d_blk = (float)(20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6));
            else if (fmode == 1) d_blk = (float)(20.0 * log10(fmax((double)rb / ((double)rf + 1e-6), 1e-6)));
            else if (fmode == 2) d_blk = (float)(20.0 * log10(((double)rb + 1e-12) / ((double)rf + 1e-6)));
            else if (fmode == 3) d_blk = (float)(20.0 * log10(fmax((double)rb / ((double)rf + 1e-6), 1e-6)));
            else if (fmode == 4) d_blk = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f);
            else if (fmode == 5) d_blk = 20.0f * log10f(fmaxf(rb / (rf + 1e-6f), 1e-6f));
            else if (fmode == 6) d_blk = 20.0f * log10f((rb + 1e-12f) / (rf + 1e-6f));
            else if (fmode == 7) d_blk = (float)(20.0 * log10((double)rb / fmax((double)rf, 1e-6) + 1e-6));
            else if (fmode == 8) d_blk = (float)(20.0 * log10(fmax((double)rb / fmax((double)rf, 1e-6), 1e-6)));
            else if (fmode == 9) d_blk = 20.0f * log10f(fmaxf(rb / fmaxf(rf, 1e-6f), 1e-6f));
            else if (fmode == 10) {
                /* Per-channel RMS then average? Or vDSP_biquadm on (L+R) -> no, already disproved */
                float rL = sqrtf(eL/n), rR = sqrtf(eR/n), b1 = sqrtf(bLs/n), b2 = sqrtf(bRs/n);
                d_blk = (float)(20.0 * log10(0.5*((double)b1/(rL+1e-6) + (double)b2/(rR+1e-6)) + 1e-6));
            } else {
                /* Wait: what about 20*log10(rb / (rf + 1e-6f) + 1e-6f) with float32 division BEFORE double log10?! */
                float ratio = rb / (rf + 1e-6f) + 1e-6f;
                d_blk = (float)(20.0 * log10((double)ratio));
            }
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
            for (size_t i = 0; i < n; i++) {
                if (f2u(wL[i]*inv_sf) != f2u(ref_hf[(pos+i)*2])) nd++;
                if (f2u(wR[i]*inv_sf) != f2u(ref_hf[(pos+i)*2+1])) nd++;
            }
        }
        printf("  fmode %2d: nd = %zu / 1226268\n", fmode, nd);
    }
    return 0;
}
