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
    double c30[30];
    for (int s = 0; s < 3; s++) {
        memcpy(c30 + (s * 2 + 0) * 5, secs[s], 40);
        memcpy(c30 + (s * 2 + 1) * 5, secs[s], 40);
    }
    vDSP_biquadm_Setup sm3 = vDSP_biquadm_CreateSetup(c30, 3, 2);
    float *bpL = malloc(n_frames * 4), *bpR = malloc(n_frames * 4);
    for (size_t pos = 0; pos < n_frames; pos += 512) {
        size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
        const float *ins[2] = {inL+pos, inR+pos}; float *outs[2] = {bpL+pos, bpR+pos};
        vDSP_biquadm(sm3, ins, 1, outs, 1, n);
    }

    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);
    float bL[512], bR[512], wL[512], wR[512];

    for (int e_m = 0; e_m < 3; e_m++)
    for (int sm_m = 0; sm_m < 2; sm_m++)
    for (int p_m = 0; p_m < 6; p_m++) {
        /* p_m:
         * 0: (float)pow(10.0, s_db/20.0) * (1.0f + 1e-6f)
         * 1: powf(10.0f, s_db/20.0f) * (1.0f + 1e-6f)
         * 2: __exp10f(s_db/20.0f) * (1.0f + 1e-6f)
         * 3: __exp10f(s_db * 0.05f) * (1.0f + 1e-6f)
         * 4: expf(s_db * (float)(log(10.0)/20.0)) * (1.0f + 1e-6f)
         * 5: (float)(pow(10.0, s_db/20.0) * (double)(1.0f + 1e-6f))
         */
        float Df = 0.0f;
        size_t nd = 0;
        int n_dblk = 0;
        for (size_t pos = 0; pos < n_frames; pos += 512) {
            size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
            const float *xL = inL+pos, *xR = inR+pos, *pL = bpL+pos, *pR = bpR+pos;
            float rf, rb;
            if (e_m == 0) {
                float eL=0, eR=0, b1=0, b2=0;
                vDSP_svesq(xL,1,&eL,n); vDSP_svesq(xR,1,&eR,n);
                vDSP_svesq(pL,1,&b1,n); vDSP_svesq(pR,1,&b2,n);
                rf = sqrtf((eL+eR)/(float)(2*n)); rb = sqrtf((b1+b2)/(float)(2*n));
            } else if (e_m == 1) {
                float eL=0, eR=0, b1=0, b2=0;
                vDSP_measqv(xL,1,&eL,n); vDSP_measqv(xR,1,&eR,n);
                vDSP_measqv(pL,1,&b1,n); vDSP_measqv(pR,1,&b2,n);
                rf = sqrtf(0.5f*(eL+eR)); rb = sqrtf(0.5f*(b1+b2));
            } else {
                float rL=0, rR=0, b1=0, b2=0;
                vDSP_rmsqv(xL,1,&rL,n); vDSP_rmsqv(xR,1,&rR,n);
                vDSP_rmsqv(pL,1,&b1,n); vDSP_rmsqv(pR,1,&b2,n);
                rf = sqrtf(0.5f*(rL*rL+rR*rR)); rb = sqrtf(0.5f*(b1*b1+b2*b2));
            }
            float rat = rb / (rf + 1e-6f) + 1e-6f;
            float one = 1.0f, d_f = 0.0f;
            vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1);

            float r = expf(-(float)n / 4800.0f);
            float omr = 1.0f - r;
            if (sm_m == 0) Df = fmaf(omr, d_f - Df, Df);
            else           Df = Df + omr * (d_f - Df);
            float s_db = 0.5f * (Df + 30.0f);
            if (s_db > 0.0f) s_db = 0.0f;
            if (s_db < -5.0f) s_db = -5.0f;

            float sf = 0.0f;
            if (p_m == 0) sf = (float)pow(10.0, (double)s_db / 20.0) * (1.0f + 1e-6f);
            else if (p_m == 1) sf = powf(10.0f, s_db / 20.0f) * (1.0f + 1e-6f);
            else if (p_m == 2) sf = __exp10f(s_db / 20.0f) * (1.0f + 1e-6f);
            else if (p_m == 3) sf = __exp10f(s_db * 0.05f) * (1.0f + 1e-6f);
            else if (p_m == 4) sf = expf(s_db * 0.11512925464970229f) * (1.0f + 1e-6f);
            else sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));

            float inv_sf = 1.0f / sf;
            for (size_t i=0;i<n;i++) {
                float uL=xL[i]*sf; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                float uR=xR[i]*sf; if(uR>sat_clamp)uR=sat_clamp; else if(uR<-sat_clamp)uR=-sat_clamp;
                bL[i]=uL; bR[i]=uR;
            }
            vDSP_vpoly(sat_poly,1,bL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,bR,1,wR,1,n,3);
            size_t bnd = 0;
            for (size_t i=0;i<n;i++) {
                if (f2u(wL[i]*inv_sf) != f2u(ref_hf[(pos+i)*2])) bnd++;
                if (f2u(wR[i]*inv_sf) != f2u(ref_hf[(pos+i)*2+1])) bnd++;
            }
            if (bnd > 0) n_dblk++;
            nd += bnd;
        }
        if (e_m == 0 && sm_m == 0) {
            printf("e=%d sm=%d p=%d -> nd=%5zu / 1226268 (%d diff blks)\n", e_m, sm_m, p_m, nd, n_dblk);
        }
    }
    return 0;
}
