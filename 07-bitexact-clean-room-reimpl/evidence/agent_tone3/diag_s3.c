#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double sp(double x, double k) {
    double u = x / k; if (u > 30) return x; if (u < -30) return 0; return k * log1p(exp(u));
}

int main(void) {
    FILE *fi=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32","rb");
    FILE *fr=fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s3_v100_ref.f32","rb");
    fseek(fi,0,SEEK_END); size_t nf=ftell(fi)/8; rewind(fi);
    float *xin=malloc(nf*8), *xref=malloc(nf*8);
    fread(xin,4,nf*2,fi); fread(xref,4,nf*2,fr); fclose(fi); fclose(fr);

    double fs=48000.0, f0=120.13301849365234, Q=2.0, g_db=-6.0, R=3.0, T=-22.9792537689209;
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

    /* Print bypass SNR first */
    double sse0=0, sig0=0;
    for(size_t i=4096;i<nf;i++){double eL=xin[2*i]-xref[2*i], eR=xin[2*i+1]-xref[2*i+1]; sse0+=eL*eL+eR*eR; sig0+=xref[2*i]*xref[2*i]+xref[2*i+1]*xref[2*i+1];}
    printf("Slot 3 bypass SNR = %.2f dB\n", 10*log10(sig0/sse0));

    /* Sweep att_scale and rel_scale (and also test en_ar = 0 Hilbert just in case!) */
    double Kl=tan(M_PI*20.0/fs), dl=1+Kl/0.642+Kl*Kl;
    double clp[5]={(float)(Kl*Kl/dl),(float)(2*Kl*Kl/dl),(float)(Kl*Kl/dl),(float)(2*(Kl*Kl-1)/dl),(float)((1-Kl/0.642+Kl*Kl)/dl)};

    /* Print G_ora vs G_mod around worst blocks! */
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);

    size_t nblk = nf / 512;
    double *g_ora=malloc(nblk*8), *g_mod=malloc(nblk*8), *bsse=calloc(nblk,8), *rms_db=malloc(nblk*8);
    double dt=512.0/fs, a_att=exp(-dt/0.020), a_rel=exp(-dt/0.100), env=0, slope=1-1/R, max_cut=6.0;
    float gin[512], gout[512];
    for(size_t b=0;b<nblk;b++){
        size_t pos=b*512; double acc=0;
        for(size_t k=0;k<512;k++) acc+=sc[pos+k]*sc[pos+k];
        double rms=sqrt(acc/512.0);
        rms_db[b]=20*log10(rms+1e-30)-3.0103;
        if(rms>env) env=a_att*env+(1-a_att)*rms; else env=a_rel*env+(1-a_rel)*rms;
        double lv=20*log10(env+1e-30)-3.0103;
        double cut=slope*sp(lv-T,0.60), cl=max_cut-sp(max_cut-cut,0.30);
        float gt=(float)pow(10.0,-cl/20.0);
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
        g_ora[b]=1.0+num/(den+1e-30); g_mod[b]=gm/512.0;
    }
    vDSP_biquadm_DestroySetup(st);

    /* Find worst block and print trajectory around it! */
    size_t wb=8; for(size_t b=8;b<nblk;b++) if(bsse[b]>bsse[wb]) wb=b;
    printf("Worst block = %zu (sse=%.3e). Trajectory %zu..%zu:\n", wb, bsse[wb], wb-6, wb+10);
    for(size_t b=wb-6; b<=wb+10 && b<nblk; b++)
        printf("  blk %4zu: rms=%+6.2f | G_ora=%.5f G_mod=%.5f (dG=%+.5f) | sse=%.3e\n",
               b, rms_db[b], g_ora[b], g_mod[b], g_mod[b]-g_ora[b], bsse[b]);

    /* Test tau scale factors AND en_ar=0 Hilbert! */
    printf("\n=== Sweep (att_ms, rel_ms) on Slot 3 ===\n");
    for(double as=0.25; as<=2.5; as*=1.4142) {
        for(double rs=0.25; rs<=2.5; rs*=1.4142) {
            st = vDSP_biquadm_CreateSetup(clp, 1, 1);
            for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
            double aa=exp(-dt/(0.020*as)), ar=exp(-dt/(0.100*rs)), ev=0, sse=0, sig=0;
            for(size_t b=0;b<nblk;b++){
                size_t pos=b*512; double acc=0;
                for(size_t k=0;k<512;k++) acc+=sc[pos+k]*sc[pos+k];
                double rms=sqrt(acc/512.0);
                if(rms>ev) ev=aa*ev+(1-aa)*rms; else ev=ar*ev+(1-ar)*rms;
                double lv=20*log10(ev+1e-30)-3.0103;
                double cut=slope*sp(lv-T,0.60), cl=max_cut-sp(max_cut-cut,0.30);
                float gt=(float)pow(10.0,-cl/20.0);
                for(size_t k=0;k<512;k++) gin[k]=gt;
                const float *pi[1]={gin}; float *po[1]={gout};
                vDSP_biquadm(st,pi,1,po,1,512);
                if(b>=8) for(size_t k=0;k<512;k++){
                    size_t i=pos+k;
                    double eL=(xin[2*i]+(gout[k]-1)*bpL[i])-xref[2*i], eR=(xin[2*i+1]+(gout[k]-1)*bpR[i])-xref[2*i+1];
                    sse+=eL*eL+eR*eR; sig+=xref[2*i]*xref[2*i]+xref[2*i+1]*xref[2*i+1];
                }
            }
            vDSP_biquadm_DestroySetup(st);
            double snr=10*log10(sig/sse);
            if(snr > 52.0) printf("  att*%.2f rel*%.2f: SNR=%.2f dB\n", as, rs, snr);
        }
    }
    return 0;
}
