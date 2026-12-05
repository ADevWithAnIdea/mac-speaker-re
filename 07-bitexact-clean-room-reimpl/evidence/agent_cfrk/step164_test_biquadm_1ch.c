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

    /* Test BOTH 1-channel vDSP_biquadm(3, 1) and 2-channel vDSP_biquadm(3, 2) with all 4 orders!
     * AND ALSO test vDSP_biquadmD (double precision!) */
    int perms[4][3] = {{0,1,2},{1,0,2},{2,0,1},{2,1,0}};
    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);

    float s20[17 * 128] = {0};
    for (int i = 10 * 128; i < 17 * 128; i++)
        s20[i] = (float)(0.5 * sin(2.0 * M_PI * 20.0 * (i - 10*128) / 48000.0));
    const uint32_t tgt20[4] = { 0x3f6b2b91, 0x3f4db679, 0x3f34979f, 0x3f1f13dd };

    for (int ord = 0; ord < 2; ord++)
    for (int nch_mode = 0; nch_mode < 2; nch_mode++) { /* 0 = 2x(3,1), 1 = 1x(3,2) */
        double c15[15], c30[30];
        for (int s = 0; s < 3; s++) {
            memcpy(c15 + s*5, secs[perms[ord][s]], 40);
            memcpy(c30 + (s*2+0)*5, secs[perms[ord][s]], 40);
            memcpy(c30 + (s*2+1)*5, secs[perms[ord][s]], 40);
        }
        vDSP_biquadm_Setup s1L = vDSP_biquadm_CreateSetup(c15, 3, 1);
        vDSP_biquadm_Setup s1R = vDSP_biquadm_CreateSetup(c15, 3, 1);
        vDSP_biquadm_Setup s2  = vDSP_biquadm_CreateSetup(c30, 3, 2);

        /* 20Hz bs=128 */
        float dD = 0.0f; int du20[4] = {0};
        float oL[512], oR[512];
        for (int b = 0; b < 15; b++) {
            const float *x = s20 + b * 128;
            if (nch_mode == 0) {
                const float *iL[1]={x}, *iR[1]={x}; float *o1[1]={oL}, *o2[1]={oR};
                vDSP_biquadm(s1L, iL, 1, o1, 1, 128);
                vDSP_biquadm(s1R, iR, 1, o2, 1, 128);
            } else {
                const float *ins[2]={x,x}; float *outs[2]={oL,oR};
                vDSP_biquadm(s2, ins, 1, outs, 1, 128);
            }
            float e=0, bp=0;
            vDSP_svesq(x,1,&e,128); vDSP_svesq(oL,1,&bp,128);
            float rf = sqrtf((e+e)/256.0f), rb = sqrtf((bp+bp)/256.0f);
            float d_blk = (float)(20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6));
            float r = expf(-128.0f / 4800.0f);
            dD = fmaf(1.0f - r, d_blk - dD, dD);
            float s_db = 0.5f * (dD + 30.0f); if (s_db>0) s_db=0; if (s_db<-5) s_db=-5;
            float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
            if (b >= 11 && b <= 14) du20[b-11] = (int)f2u(sf) - (int)tgt20[b-11];
        }

        /* system_sounds */
        vDSP_biquadm_ResetState(s1L); vDSP_biquadm_ResetState(s1R); vDSP_biquadm_ResetState(s2);
        dD = 0.0f; size_t nd = 0;
        float bL[512], bR[512], wL[512], wR[512];
        for (size_t pos = 0; pos < n_frames; pos += 512) {
            size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
            const float *xL = inL+pos, *xR = inR+pos;
            if (nch_mode == 0) {
                const float *iL[1]={xL}, *iR[1]={xR}; float *o1[1]={oL}, *o2[1]={oR};
                vDSP_biquadm(s1L, iL, 1, o1, 1, n);
                vDSP_biquadm(s1R, iR, 1, o2, 1, n);
            } else {
                const float *ins[2]={xL,xR}; float *outs[2]={oL,oR};
                vDSP_biquadm(s2, ins, 1, outs, 1, n);
            }
            float eL=0, eR=0, bLs=0, bRs=0;
            vDSP_svesq(xL,1,&eL,n); vDSP_svesq(xR,1,&eR,n);
            vDSP_svesq(oL,1,&bLs,n); vDSP_svesq(oR,1,&bRs,n);
            float rf = sqrtf((eL+eR)/(float)(2*n)), rb = sqrtf((bLs+bRs)/(float)(2*n));
            float d_blk = (float)(20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6));
            float r = expf(-(float)n / 4800.0f);
            dD = fmaf(1.0f - r, d_blk - dD, dD);
            float s_db = 0.5f * (dD + 30.0f); if (s_db>0) s_db=0; if (s_db<-5) s_db=-5;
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
        printf("ord=%d mode=%s: du20=[%+5d,%+5d,%+5d,%+5d] | sys_sounds nd=%zu/1226268\n",
               ord, nch_mode ? "1x(3,2)" : "2x(3,1)", du20[0], du20[1], du20[2], du20[3], nd);
        vDSP_biquadm_DestroySetup(s1L); vDSP_biquadm_DestroySetup(s1R); vDSP_biquadm_DestroySetup(s2);
    }
    return 0;
}
