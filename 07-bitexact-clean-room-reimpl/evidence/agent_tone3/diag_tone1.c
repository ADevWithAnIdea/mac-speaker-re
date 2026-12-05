#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double sp(double x, double k) { double u=x/k; if(u>30)return x; if(u<-30)return 0; return k*log1p(exp(u)); }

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

int main(void) {
    FILE *f1=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/02_VirtBass.f32","rb");
    FILE *f2=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32","rb");
    fseek(f1,0,SEEK_END); size_t nf=ftell(f1)/8; rewind(f1);
    float *raw=malloc(nf*8), *xin=malloc(nf*8), *xref=malloc(nf*8);
    fread(raw,4,nf*2,f1); fread(xref,4,nf*2,f2); fclose(f1); fclose(f2);
    run_hp3(raw, xin, nf, 48000.0); free(raw);

    double fs=48000.0, f0=574.7652587890625, Q=1.6, T=-25.748321533203125;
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

    double K20=tan(M_PI*20.0/fs), d20=1+K20/0.642+K20*K20;
    double clp[5]={(float)(K20*K20/d20),(float)(2*K20*K20/d20),(float)(K20*K20/d20),(float)(2*(K20*K20-1)/d20),(float)((1-K20/0.642+K20*K20)/d20)};
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<48;b++) vDSP_biquadm(st,ins,1,outs,1,512);

    size_t nblk = nf / 512;
    double *bsse=calloc(nblk,8), *g_ora=malloc(nblk*8), *g_mod=malloc(nblk*8), *gin_sav=malloc(nblk*8), *lv_sav=malloc(nblk*8), *rms_sav=malloc(nblk*8);
    double dt=512.0/fs, a_att=exp(-dt/0.100), a_rel=exp(-dt/0.200), env=0;
    float gin[512], gout[512];
    for(size_t b=0;b<nblk;b++){
        size_t pos=b*512; double acc=0;
        for(size_t k=0;k<512;k++) acc+=sc[pos+k]*sc[pos+k];
        double rms=sqrt(acc/512.0);
        rms_sav[b]=20*log10(rms+1e-30)-3.0103;
        if(rms>env) env=a_att*env+(1-a_att)*rms; else env=a_rel*env+(1-a_rel)*rms;
        double lv=20*log10(env+1e-30)-3.0103; lv_sav[b]=lv;
        double cl=6.0 - sp(6.0 - 0.5*sp(lv-T,0.60), 0.30);
        float gt=(float)pow(10.0,-cl/20.0); gin_sav[b]=gt;
        for(size_t k=0;k<512;k++) gin[k]=gt;
        const float *pi[1]={gin}; float *po[1]={gout};
        vDSP_biquadm(st,pi,1,po,1,512);
        double num=0, den=0, gm=0;
        for(size_t k=0;k<512;k++){
            size_t i=pos+k;
            num+=(xref[2*i]-xin[2*i])*bpL[i]+(xref[2*i+1]-xin[2*i+1])*bpR[i];
            den+=bpL[i]*bpL[i]+bpR[i]*bpR[i];
            gm+=gout[k];
            double eL=(xin[2*i]+(gout[k]-1)*bpL[i])-xref[2*i], eR=(xin[2*i+1]+(gout[k]-1)*bpR[i])-xref[2*i+1];
            bsse[b]+=eL*eL+eR*eR;
        }
        g_ora[b]=(den>1e-12)?(1.0+num/den):1.0; g_mod[b]=gm/512.0;
    }
    vDSP_biquadm_DestroySetup(st);

    /* Top 10 worst blocks of 03_Tone1 */
    printf("=== 03_Tone1 Top 10 worst blocks ===\n");
    double *cp=malloc(nblk*8); for(size_t b=0;b<nblk;b++) cp[b]=bsse[b];
    for(int t=0;t<10;t++){
        size_t wb=0; double bv=-1;
        for(size_t b=0;b<nblk;b++) if(cp[b]>bv){bv=cp[b]; wb=b;}
        cp[wb]=-1;
        printf("  blk %4zu: sse=%.3e | rms=%+6.2f lv=%+6.2f | gin=%.5f G_ora=%.5f G_mod=%.5f (dG=%+.5f)\n",
               wb, bv, rms_sav[wb], lv_sav[wb], gin_sav[wb], g_ora[wb], g_mod[wb], g_mod[wb]-g_ora[wb]);
    }
    printf("\n=== Trajectory around blk 1054..1072 ===\n");
    for(size_t b=1054; b<=1072; b++)
        printf("  blk %4zu: rms=%+6.2f lv=%+6.2f | gin=%.5f G_ora=%.5f G_mod=%.5f (dG=%+.5f) sse=%.2e\n",
               b, rms_sav[b], lv_sav[b], gin_sav[b], g_ora[b], g_mod[b], g_mod[b]-g_ora[b], bsse[b]);
    printf("\n=== Trajectory around blk 195..210 ===\n");
    for(size_t b=195; b<=210; b++)
        printf("  blk %4zu: rms=%+6.2f lv=%+6.2f | gin=%.5f G_ora=%.5f G_mod=%.5f (dG=%+.5f) sse=%.2e\n",
               b, rms_sav[b], lv_sav[b], gin_sav[b], g_ora[b], g_mod[b], g_mod[b]-g_ora[b], bsse[b]);
    return 0;
}
