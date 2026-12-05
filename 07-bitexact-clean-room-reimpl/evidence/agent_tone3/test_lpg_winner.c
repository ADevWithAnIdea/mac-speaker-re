#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double g1[4096], g4[4096], g8[4096];
static void load_txt(const char *path, double *arr) { FILE *f=fopen(path,"r"); for(int i=0;i<4096;i++) fscanf(f,"%lf",&arr[i]); fclose(f); }

static double sim_vdsp(const double c[5], int bs, const double *ref, int n_chk, double *out_mx) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16]; const float *ins[1] = {in}; float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = 1.0f;
    for (int b = 0; b < 24576 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
    float target = powf(10.0f, -12.0f / 20.0f);
    for (int i = 0; i < bs; i++) in[i] = target;
    double sse = 0, mx = 0;
    for (int pos = 0; pos < n_chk; pos += bs) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        for (int k = 0; k < bs; k++) {
            double e = fabs((double)out[k] - ref[pos + k]);
            sse += e * e; if (e > mx) mx = e;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    if (out_mx) *out_mx = mx;
    return sqrt(sse / n_chk);
}

static void run_hp3(const float *in2, float *out2, size_t nf, double fs) {
    double K = tan(M_PI * 90.0 / fs);
    double d1 = 1.0 + K, d2 = 1.0 + K + K*K;
    double c0[5] = {1.0/d1, -1.0/d1, 0.0, (K - 1.0)/d1, 0.0};
    double c1[5] = {1.0/d2, -2.0/d2, 1.0/d2, 2.0*(K*K - 1.0)/d2, (1.0 - K + K*K)/d2};
    double coeffs[20];
    for (int ch = 0; ch < 2; ch++) {
        for (int k = 0; k < 5; k++) coeffs[ch*5 + k] = c0[k];
        for (int k = 0; k < 5; k++) coeffs[10 + ch*5 + k] = c1[k];
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 2, 2);
    float *L = malloc(nf*4), *R = malloc(nf*4), *oL = malloc(nf*4), *oR = malloc(nf*4);
    for (size_t i = 0; i < nf; i++) { L[i] = in2[2*i]; R[i] = in2[2*i+1]; }
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t m = (pos+512<=nf)?512:(nf-pos);
        const float *ins[2] = {L+pos, R+pos}; float *outs[2] = {oL+pos, oR+pos};
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(st);
    for (size_t i = 0; i < nf; i++) { out2[2*i] = oL[i]; out2[2*i+1] = oR[i]; }
    free(L); free(R); free(oL); free(oR);
}

static double sp(double x, double k) { double u=x/k; if(u>30)return x; if(u<-30)return 0; return k*log1p(exp(u)); }
static double sk_c(double u, double W) { if(u<=-0.5*W)return 0; if(u>=0.5*W)return u; double t=(u+0.5*W)/W; return W*(t*t*t-0.5*t*t*t*t); }

int main(void) {
    load_txt("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/lpg_clean_bs1.txt", g1);
    load_txt("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/lpg_clean_bs4.txt", g4);
    load_txt("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/lpg_clean_bs8.txt", g8);

    /* 1. Inspect residual of F32 winner a1=-1.995984793, a2=0.995991588, b0=1.7070e-6 AND fine-tune +-10 ULPs! */
    float a1_c = -1.995984793f;
    uint32_t uc; memcpy(&uc, &a1_c, 4);
    double best = 1e9, bc[5] = {0};
    for (int da = -15; da <= 15; da++) {
        uint32_t u = uc + (uint32_t)da;
        float a1; memcpy(&a1, &u, 4);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        for (int ib = -50; ib <= 50; ib++) {
            float b0 = (float)(1.7070e-6 + ib * 4.0e-11);
            double c[5] = {b0, 2.0f*b0, b0, a1, a2};
            double r8 = sim_vdsp(c, 8, g8, 3072, NULL);
            if (r8 > 0.0004) continue;
            double r4 = sim_vdsp(c, 4, g4, 3072, NULL);
            if (r4 > 0.0004) continue;
            double r1 = sim_vdsp(c, 1, g1, 3072, NULL);
            if (r1 + r4 + r8 < best) {
                best = r1 + r4 + r8;
                memcpy(bc, c, sizeof(bc));
                printf("  REFINE tot=%.7f | r1=%.6f r4=%.6f r8=%.6f | a1=%.9f a2=%.9f b0=%.9e\n",
                       best, r1, r4, r8, a1, a2, b0);
            }
        }
    }

    /* 2. Test BOTH bc[], F64(19.999, 0.6513), BIL_f32(20.0, 0.642), BIL_f32(20.0, 0.651) on 03_Tone1 (all 5 tracks) + Tone2 Slot 3! */
    const char *trks[5] = {"system_sounds_v100_Poff", "music_synth_v100_Poff", "speech_v100_Poff", "step_transients_v100_Poff", "stepped_pink_v100_Pdef"};
    float *t1_in[5], *t1_ref[5]; size_t t1_nf[5];
    for(int t=0;t<5;t++){
        char p1[256], p2[256];
        snprintf(p1,256,"/Users/user/gravity/audio_investigation/stage_analysis/captures/%s/02_VirtBass.f32",trks[t]);
        snprintf(p2,256,"/Users/user/gravity/audio_investigation/stage_analysis/captures/%s/03_Tone1.f32",trks[t]);
        FILE *f1=fopen(p1,"rb"), *f2=fopen(p2,"rb");
        fseek(f1,0,SEEK_END); t1_nf[t]=ftell(f1)/8; rewind(f1);
        float *raw=malloc(t1_nf[t]*8); t1_in[t]=malloc(t1_nf[t]*8); t1_ref[t]=malloc(t1_nf[t]*8);
        fread(raw,4,t1_nf[t]*2,f1); fread(t1_ref[t],4,t1_nf[t]*2,f2); fclose(f1); fclose(f2);
        run_hp3(raw, t1_in[t], t1_nf[t], 48000.0); free(raw);
    }

    double K20 = tan(M_PI*20.0/48000.0);
    double d642 = 1+K20/0.642+K20*K20, d651 = 1+K20/0.651+K20*K20;
    double K99 = tan(M_PI*19.999/48000.0), d99 = 1+K99/0.6513+K99*K99;
    double K76 = tan(M_PI*19.976/48000.0), d76 = 1+K76/0.6516+K76*K76;
    struct { const char *n; double c[5]; } lpgs[5] = {
        {"BIL_f32 20.0/.642", {(float)(K20*K20/d642),(float)(2*K20*K20/d642),(float)(K20*K20/d642),(float)(2*(K20*K20-1)/d642),(float)((1-K20/0.642+K20*K20)/d642)}},
        {"BIL_f32 20.0/.651", {(float)(K20*K20/d651),(float)(2*K20*K20/d651),(float)(K20*K20/d651),(float)(2*(K20*K20-1)/d651),(float)((1-K20/0.651+K20*K20)/d651)}},
        {"BIL_f64 19.999/.6513", {K99*K99/d99, 2*K99*K99/d99, K99*K99/d99, 2*(K99*K99-1)/d99, (1-K99/0.6513+K99*K99)/d99}},
        {"BIL_f64 19.976/.6516", {K76*K76/d76, 2*K76*K76/d76, K76*K76/d76, 2*(K76*K76-1)/d76, (1-K76/0.6516+K76*K76)/d76}},
        {"F32_REFINE", {bc[0], bc[1], bc[2], bc[3], bc[4]}},
    };

    printf("\n=== 03_Tone1 across ALL 5 tracks with new lp_g candidates (sp vs cub6.0) ===\n");
    double f0=574.7652587890625, Q=1.6, T=-25.748321533203125, fs=48000.0;
    double K=tan(M_PI*f0/fs), d=1+K/Q+K*K;
    double b0=(K/Q)/d, b2=-b0, a1=2*(K*K-1)/d, a2=(1-K/Q+K*K)/d;
    double dt=512.0/fs, a_att=exp(-dt/0.100), a_rel=exp(-dt/0.200);

    for (int il = 0; il < 5; il++) {
        for (int km = 0; km < 2; km++) {
            double snrs[5];
            for (int t = 0; t < 5; t++) {
                vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(lpgs[il].c, 1, 1);
                float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
                const float *ins[1]={w1}; float *outs[1]={w2};
                for(int b=0;b<48;b++) vDSP_biquadm(st,ins,1,outs,1,512);
                double env=0, z1S=0,z2S=0,z1L=0,z2L=0,z1R=0,z2R=0, sse=0, sig=0;
                float gin[512], gout[512];
                for(size_t pos=0; pos<t1_nf[t]; pos+=512){
                    size_t m=(pos+512<=t1_nf[t])?512:(t1_nf[t]-pos);
                    double acc=0;
                    for(size_t k=0;k<m;k++){double xs=(double)t1_in[t][2*(pos+k)]+(double)t1_in[t][2*(pos+k)+1]; double y=b0*xs+z1S; z1S=-a1*y+z2S; z2S=b2*xs-a2*y; acc+=y*y;}
                    double rms=sqrt(acc/(double)m);
                    if(rms>env) env=a_att*env+(1-a_att)*rms; else env=a_rel*env+(1-a_rel)*rms;
                    double lv=20*log10(env+1e-30)-3.010299956639812;
                    double cl = (km==0) ? (6.0 - sp(6.0 - 0.5*sp(lv-T,0.60), 0.30))
                                        : (0.5*(sk_c(lv-T,6.0) - sk_c(lv-(T+12.0),6.0)));
                    float gt=(float)pow(10.0,-cl/20.0);
                    for(size_t k=0;k<m;k++) gin[k]=gt;
                    const float *pi[1]={gin}; float *po[1]={gout};
                    vDSP_biquadm(st,pi,1,po,1,(vDSP_Length)m);
                    for(size_t k=0;k<m;k++){
                        size_t i=pos+k; double xL=t1_in[t][2*i], xR=t1_in[t][2*i+1], gl=gout[k];
                        double yL=b0*xL+z1L; z1L=-a1*yL+z2L; z2L=b2*xL-a2*yL;
                        double yR=b0*xR+z1R; z1R=-a1*yR+z2R; z2R=b2*xR-a2*yR;
                        double eL=(xL+(gl-1)*yL)-t1_ref[t][2*i], eR=(xR+(gl-1)*yR)-t1_ref[t][2*i+1];
                        sse+=eL*eL+eR*eR; sig+=t1_ref[t][2*i]*t1_ref[t][2*i]+t1_ref[t][2*i+1]*t1_ref[t][2*i+1];
                    }
                }
                vDSP_biquadm_DestroySetup(st);
                snrs[t]=10*log10(sig/sse);
            }
            printf("  %-20s %s | %5.2f %5.2f %5.2f %5.2f %5.2f | avg=%5.2f\n",
                   lpgs[il].n, km?"cub6":"sp  ", snrs[0],snrs[1],snrs[2],snrs[3],snrs[4], (snrs[0]+snrs[1]+snrs[2]+snrs[3]+snrs[4])/5.0);
        }
    }
    return 0;
}
