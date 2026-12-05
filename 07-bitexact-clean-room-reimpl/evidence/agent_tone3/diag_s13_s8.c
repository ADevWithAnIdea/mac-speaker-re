#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double sk(double u, double W) {
    if (u <= -0.5*W) return 0.0;
    if (u >=  0.5*W) return u;
    double t = u + 0.5*W;
    return (t*t)/(2.0*W);
}

int main(void) {
    double fs = 48000.0;
    double Kl = tan(M_PI*20.0/fs), dl = 1 + Kl/0.651 + Kl*Kl;
    double clp[5] = {(float)(Kl*Kl/dl), (float)(2*Kl*Kl/dl), (float)(Kl*Kl/dl),
                     (float)(2*(Kl*Kl-1)/dl), (float)((1-Kl/0.651+Kl*Kl)/dl)};

    /* === DIAGNOSE SLOT 13 (f0=610.57, Q=2.0, g=-2.0, R=2.0, T=-20.0) === */
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32", "rb");
    FILE *fr = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s13_v100_ref.f32", "rb");
    fseek(fi, 0, SEEK_END); size_t nf = ftell(fi)/8; rewind(fi);
    float *xin = malloc(nf*8), *xref = malloc(nf*8);
    fread(xin, 4, nf*2, fi); fread(xref, 4, nf*2, fr); fclose(fi); fclose(fr);

    double f0 = 610.5720825195312, Q = 2.0, g_db = -2.0, R = 2.0, T = -20.0;
    double K = tan(M_PI*f0/fs), d = 1 + K/Q + K*K;
    double b0=(K/Q)/d, b2=-b0, a1=2*(K*K-1)/d, a2=(1-K/Q+K*K)/d;
    double *bpL=malloc(nf*8), *bpR=malloc(nf*8), *sc=malloc(nf*8);
    double z1L=0,z2L=0,z1R=0,z2R=0,z1S=0,z2S=0;
    for(size_t i=0;i<nf;i++){
        double xL=xin[2*i], xR=xin[2*i+1];
        double yL=b0*xL+z1L; z1L=-a1*yL+z2L; z2L=b2*xL-a2*yL; bpL[i]=yL;
        double yR=b0*xR+z1R; z1R=-a1*yR+z2R; z2R=b2*xR-a2*yR; bpR[i]=yR;
        double xs=xL+xR; double yS=b0*xs+z1S; z1S=-a1*yS+z2S; z2S=b2*xs-a2*yS; sc[i]=yS;
    }

    double r4[4] = {0.1095, 0.5162, 1.6041, 6.1303};
    double ca[2], cb[2];
    for(int k=0;k<2;k++){double ta=r4[2*k]*K, tb=r4[2*k+1]*K; ca[k]=(1-ta)/(1+ta); cb[k]=(1-tb)/(1+tb);}
    float *gin=malloc(nf*4), *gout=malloc(nf*4);
    double xa[2]={0},ya[2]={0},xb[2]={0},yb[2]={0}, env2=0;
    double slope=1-1/R, t_hi=T+fabs(g_db)/slope;
    float cur_gt=1.0f;
    for(size_t i=0;i<nf;i++){
        double va=sc[i], vb=sc[i];
        for(int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for(int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2=0.5*(va*va+vb*vb);
        if((i&15)==0){
            double lv=10*log10(env2+1e-30)-3.010299956639812;
            double cl=slope*(sk(lv-T,4.0)-sk(lv-t_hi,4.0));
            cur_gt=(float)pow(10.0,-cl/20.0);
        }
        gin[i]=cur_gt;
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    for(size_t pos=0;pos<nf;pos+=512){size_t m=(pos+512<=nf)?512:(nf-pos); const float *pi[1]={gin+pos}; float *po[1]={gout+pos}; vDSP_biquadm(st,pi,1,po,1,(vDSP_Length)m);}
    vDSP_biquadm_DestroySetup(st);

    /* Per-512-block error attribution on Slot 13 */
    size_t nblk = nf / 512;
    double *blk_sse = calloc(nblk, sizeof(double));
    for(size_t b=8; b<nblk; b++){
        for(size_t k=0;k<512;k++){
            size_t i=b*512+k;
            double g=gout[i];
            double eL=(xin[2*i]+(g-1)*bpL[i])-xref[2*i];
            double eR=(xin[2*i+1]+(g-1)*bpR[i])-xref[2*i+1];
            blk_sse[b] += eL*eL + eR*eR;
        }
    }
    printf("=== Slot 13 (f0=610.6 Hz) Top 12 worst 512-sample blocks ===\n");
    for(int t=0;t<12;t++){
        size_t best_b=0; double best_v=-1;
        for(size_t b=8;b<nblk;b++) if(blk_sse[b]>best_v){best_v=blk_sse[b]; best_b=b;}
        blk_sse[best_b]=-1;
        /* Estimate oracle mean G and model mean G on this block! */
        double num=0, den=0, gm=0, gin_m=0, sc_rms=0;
        for(size_t k=0;k<512;k++){
            size_t i=best_b*512+k;
            num += (xref[2*i]-xin[2*i])*bpL[i] + (xref[2*i+1]-xin[2*i+1])*bpR[i];
            den += bpL[i]*bpL[i] + bpR[i]*bpR[i];
            gm += gout[i]; gin_m += gin[i]; sc_rms += sc[i]*sc[i];
        }
        double g_ora = 1.0 + num/(den+1e-30);
        gm /= 512.0; gin_m /= 512.0;
        double sc_db = 10*log10(sc_rms/512.0 + 1e-30) - 3.0103;
        printf("  blk %4zu (n=%6zu): sse=%.3e | G_ora=%.5f G_mod=%.5f (diff=%+.5f) | gin=%.5f sc_rms=%+6.2f dB\n",
               best_b, best_b*512, best_v, g_ora, gm, gm-g_ora, gin_m, sc_db);
    }

    /* Also print a continuous time trace around the single worst block! */
    /* Wait: let's also check if oracle G_ora(t) on a loud steady region matches our BP filter at all! */
    printf("\n=== Slot 13: G_ora vs G_mod trajectory around worst region ===\n");
    /* Find worst block again */
    double mx_e=0; size_t wi=0;
    for(size_t i=4096;i<nf;i++){double g=gout[i]; double e=fabs((xin[2*i]+(g-1)*bpL[i])-xref[2*i]); if(e>mx_e){mx_e=e; wi=i;}}
    size_t wb = wi/512;
    for(size_t b=(wb>6?wb-6:0); b<=wb+8 && b<nblk; b++){
        double num=0, den=0, gm=0, gin_m=0, sc_rms=0;
        for(size_t k=0;k<512;k++){
            size_t i=b*512+k;
            num += (xref[2*i]-xin[2*i])*bpL[i] + (xref[2*i+1]-xin[2*i+1])*bpR[i];
            den += bpL[i]*bpL[i] + bpR[i]*bpR[i];
            gm += gout[i]; gin_m += gin[i]; sc_rms += sc[i]*sc[i];
        }
        double g_ora = 1.0 + num/(den+1e-30);
        double sc_db = 10*log10(sc_rms/512.0 + 1e-30) - 3.0103;
        /* Also check pure residual AFTER plugging in oracle's block-constant G_ora! */
        double res_c=0;
        for(size_t k=0;k<512;k++){size_t i=b*512+k; double eL=(xin[2*i]+(g_ora-1)*bpL[i])-xref[2*i]; res_c+=eL*eL;}
        printf("  blk %4zu: G_ora=%.5f G_mod=%.5f (dG=%+.5f) | gin=%.5f sc=%+6.2f dB | constG_res=%.3e\n",
               b, g_ora, gm/512, gm/512-g_ora, gin_m/512, sc_db, sqrt(res_c/512));
    }
    return 0;
}
