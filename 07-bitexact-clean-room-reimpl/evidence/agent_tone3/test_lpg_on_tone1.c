#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double sp(double x, double k) {
    double u = x / k; if (u > 30) return x; if (u < -30) return 0; return k * log1p(exp(u));
}
static double sk_c(double u, double W) {
    if (u <= -0.5*W) return 0.0; if (u >= 0.5*W) return u;
    double t = (u + 0.5*W)/W; return W*(t*t*t - 0.5*t*t*t*t);
}
static double sk_q(double u, double W) {
    if (u <= -0.5*W) return 0.0; if (u >= 0.5*W) return u;
    double t = u + 0.5*W; return t*t/(2.0*W);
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

static double ss_vdsp(const double c[5], float val, int bs, int warm1, int n_samp) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16]; const float *ins[1] = {in}; float *outs[1] = {out};
    if (warm1) {
        for (int i = 0; i < bs; i++) in[i] = 1.0f;
        for (int b = 0; b < 4096 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
    }
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = n_samp / bs; double acc = 0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk*5)/6) { for (int i = 0; i < bs; i++) acc += out[i]; cnt += bs; }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    /* 1. Fine scan around a1 = -1.995922 (Q = 0.642) in BOTH a1 (+-30 ULPs) and b0 (+-1000 ULPs in steps of 20) */
    const float gs[11] = {1.0f, 0.9440609f, 0.8912509f, 0.7943282f, 0.7079458f, 0.6683439f, 0.6456542f, 0.6309573f, 0.6165950f, 0.5623413f, 0.5011872f};
    const double t8[11]= {1.0136600, 0.9527703, 0.9048570, 0.8053578, 0.7140024, 0.6735521, 0.6400880, 0.6329065, 0.6269387, 0.5671400, 0.5079982};
    const double t4[11]= {1.0040147, 0.9475221, 0.8937997, 0.7968073, 0.7101536, 0.6697950, 0.6476761, 0.6327396, 0.6188187, 0.5641183, 0.5029977};

    /* Also check 03_Tone1 directly with Q=0.642 vs top candidates! */
    FILE *f1=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/02_VirtBass.f32","rb");
    FILE *f2=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32","rb");
    fseek(f1,0,SEEK_END); size_t nf=ftell(f1)/8; rewind(f1);
    float *raw=malloc(nf*8), *xin=malloc(nf*8), *xref=malloc(nf*8);
    fread(raw,4,nf*2,f1); fread(xref,4,nf*2,f2); fclose(f1); fclose(f2);
    run_hp3(raw, xin, nf, 48000.0); free(raw);

    double fs=48000.0, f0=574.7652587890625, Q=1.6, R=2.0, T=-25.748321533203125;
    double K=tan(M_PI*f0/fs), d=1+K/Q+K*K;
    double b0=(K/Q)/d, b2=-b0, a1=2*(K*K-1)/d, a2=(1-K/Q+K*K)/d;
    double *bpL=malloc(nf*8), *bpR=malloc(nf*8), *sc=malloc(nf*8);
    double z1L=0,z2L=0,z1R=0,z2R=0,z1S=0,z2S=0;
    for(size_t i=0;i<nf;i++){
        double xL=xin[2*i], xR=xin[2*i+1];
        double yL=b0*xL+z1L; z1L=-a1*yL+z2L; z2L=b2*xL-a2*yL; bpL[i]=yL;
        double yR=b0*xR+z1R; z1R=-a1*yR+z2R; z2R=b2*xR-a2*yR; bpR[i]=yR;
        double xs=xL+xR; double yS=b0*xs+z1S; z1S=-a1*yS+z2S; z2S=b2*xs-a2*yS; sc[i]=yS;
    }

    /* Precompute Tone1 gin[blk] for several knees, AND check what G_ora[blk] ACTUALLY is on Tone1!! */
    size_t nblk = nf / 512;
    double *g_ora = malloc(nblk*8);
    for(size_t b=0;b<nblk;b++){
        double num=0, den=0;
        for(size_t k=0;k<512;k++){size_t i=b*512+k; num+=(xref[2*i]-xin[2*i])*bpL[i]+(xref[2*i+1]-xin[2*i+1])*bpR[i]; den+=bpL[i]*bpL[i]+bpR[i]*bpR[i];}
        g_ora[b] = (den > 1e-12) ? (1.0 + num/den) : 1.0;
    }

    /* Evaluate our best 1ULP lp_g candidates on 03_Tone1! */
    double cands[][3] = {
        {-1.995923638, 0.995930433, 1.70998544e-6},  /* Q=0.6420 exact f32 */
        {-1.995922208, 0.995929003, 1.71105501e-6},  /* 1ULP best err12=0.0038 */
        {-1.995981336, 0.995988131, 1.71100000e-6},  /* Q=0.651 best */
        {-1.996439695, 0.996446490, 1.71019997e-6},  /* Q=0.732 err12=0.0039 */
    };
    double dt = 512.0/fs, a_att=exp(-dt/0.100), a_rel=exp(-dt/0.200), slope=0.5, max_cut=6.0;
    for(int ic=0;ic<4;ic++){
        double clp[5] = {cands[ic][2], 2*cands[ic][2], cands[ic][2], cands[ic][0], cands[ic][1]};
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
        float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
        const float *ins[1]={w1}; float *outs[1]={w2};
        for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
        double env=0, sse=0, sig=0, mx=0;
        size_t worst_b=0; double worst_sse=0;
        float gin[512], gout[512];
        for(size_t b=0;b<nblk;b++){
            size_t pos=b*512; double acc=0;
            for(size_t k=0;k<512;k++) acc+=sc[pos+k]*sc[pos+k];
            double rms=sqrt(acc/512.0);
            if(rms>env) env=a_att*env+(1-a_att)*rms; else env=a_rel*env+(1-a_rel)*rms;
            double lv=20*log10(env+1e-30)-3.010299956639812;
            double cut=slope*sp(lv-T,0.60), cl=max_cut-sp(max_cut-cut,0.30);
            float gt=(float)pow(10.0,-cl/20.0);
            for(size_t k=0;k<512;k++) gin[k]=gt;
            const float *pi[1]={gin}; float *po[1]={gout};
            vDSP_biquadm(st,pi,1,po,1,512);
            double bsse=0;
            for(size_t k=0;k<512;k++){
                size_t i=pos+k;
                double eL=(xin[2*i]+(gout[k]-1)*bpL[i])-xref[2*i], eR=(xin[2*i+1]+(gout[k]-1)*bpR[i])-xref[2*i+1];
                bsse+=eL*eL+eR*eR; sig+=xref[2*i]*xref[2*i]+xref[2*i+1]*xref[2*i+1];
                if(fabs(eL)>mx)mx=fabs(eL); if(fabs(eR)>mx)mx=fabs(eR);
            }
            sse+=bsse;
            if(bsse>worst_sse){worst_sse=bsse; worst_b=b;}
        }
        vDSP_biquadm_DestroySetup(st);
        printf("Cand %d (a1=%.7f): Tone1 SNR=%.2f dB max=%.5f | worst_blk=%zu (sse=%.3e, G_ora=%.5f)\n",
               ic, cands[ic][0], 10*log10(sig/sse), mx, worst_b, worst_sse, g_ora[worst_b]);
    }
    return 0;
}
