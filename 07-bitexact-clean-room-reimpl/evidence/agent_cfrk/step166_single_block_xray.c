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
    float *hf_sym, *ref_sym;
    size_t n1, n2;
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/hf_sym_193.f32", &hf_sym, &n1);
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_sym_193.f32", &ref_sym, &n2);
    size_t n_frames = n1 / 2;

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

    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);

    /* Compare vDSP_biquadm(3,2) vs vDSP_biquadD on hf_sym_193! */
    for (int mode = 0; mode < 2; mode++) {
        vDSP_biquadm_Setup sm3 = vDSP_biquadm_CreateSetup(c30, 3, 2);
        vDSP_biquad_SetupD sd3 = vDSP_biquad_CreateSetupD(c15, 3);
        double delD[2][8] = {{0}}, din[512], dout[512];
        float dD = 0.0f; size_t nd = 0;
        float xL[512], xR[512], oL[512], oR[512], bL[512], bR[512], wL[512], wR[512];
        for (size_t pos = 0; pos < n_frames; pos += 512) {
            size_t n = 512;
            for (size_t i=0;i<n;i++) { xL[i]=hf_sym[(pos+i)*2]; xR[i]=hf_sym[(pos+i)*2+1]; }
            if (mode == 0) {
                const float *ins[2]={xL,xR}; float *outs[2]={oL,oR};
                vDSP_biquadm(sm3, ins, 1, outs, 1, n);
            } else {
                for (size_t i=0;i<n;i++) din[i]=xL[i];
                vDSP_biquadD(sd3, delD[0], din, 1, dout, 1, n);
                for (size_t i=0;i<n;i++) oL[i]=(float)dout[i];
                for (size_t i=0;i<n;i++) din[i]=xR[i];
                vDSP_biquadD(sd3, delD[1], din, 1, dout, 1, n);
                for (size_t i=0;i<n;i++) oR[i]=(float)dout[i];
            }
            float eL=0, eR=0, bLs=0, bRs=0;
            vDSP_svesq(xL,1,&eL,n); vDSP_svesq(xR,1,&eR,n);
            vDSP_svesq(oL,1,&bLs,n); vDSP_svesq(oR,1,&bRs,n);
            float rf = sqrtf((eL+eR)/1024.0f), rb = sqrtf((bLs+bRs)/1024.0f);
            float d_blk = (float)(20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6));
            float r = expf(-512.0f / 4800.0f);
            dD = fmaf(1.0f - r, d_blk - dD, dD);
            float s_db = 0.5f * (dD + 30.0f); if (s_db>0) s_db=0; if (s_db<-5) s_db=-5;
            float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
            float inv_sf = 1.0f / sf;
            for (size_t i=0;i<n;i++) {
                float uL=xL[i]*sf; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                float uR=xR[i]*sf; if(uR>sat_clamp)uR=sat_clamp; else if(uR<-sat_clamp)uR=-sat_clamp;
                bL[i]=uL; bR[i]=uR;
            }
            vDSP_vpoly(sat_poly,1,bL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,bR,1,wR,1,n,3);
            int bnd = 0;
            for (size_t i=0;i<n;i++) {
                if (f2u(wL[i]*inv_sf) != f2u(ref_sym[(pos+i)*2])) bnd++;
                if (f2u(wR[i]*inv_sf) != f2u(ref_sym[(pos+i)*2+1])) bnd++;
            }
            if (bnd > 0) printf("  mode=%d blk %3zu: bnd=%d sf=0x%08x\n", mode, pos/512, bnd, f2u(sf));
            nd += (size_t)bnd;
        }
        printf("mode=%d (%s) total nd on hf_sym_193 = %zu\n", mode, mode?"vDSP_biquadD":"vDSP_biquadm", nd);
    }
    return 0;
}
