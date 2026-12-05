#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double sk_fn(double u, int kmode, double W) {
    if (kmode == 0) { /* quadratic knee of width W */
        if (u <= -0.5*W) return 0.0;
        if (u >=  0.5*W) return u;
        double t = u + 0.5*W;
        return (t*t)/(2.0*W);
    } else if (kmode == 1) { /* softplus: k * log(1 + exp(u/k)) with k = W */
        double x = u / W;
        if (x > 30.0) return u;
        if (x < -30.0) return 0.0;
        return W * log1p(exp(x));
    } else if (kmode == 2) { /* cubic C2 knee of width W: integral of smoothstep 3t^2-2t^3 */
        if (u <= -0.5*W) return 0.0;
        if (u >=  0.5*W) return u;
        double t = (u + 0.5*W) / W;
        return W * (t*t*t - 0.5*t*t*t*t);
    } else { /* hyperbola: 0.5*(u + sqrt(u^2 + W^2)) */
        return 0.5 * (u + sqrt(u*u + W*W));
    }
}

typedef struct { const char *name, *path; double f0, Q, g_db, R, T; } Slot15;

static float *xin100, *xin025, *xref8;
static double *sc8;
static size_t nf;

static double eval_s15_knee(const float *xref, const double *sc, const double *bpL, const double *bpR,
                            const Slot15 *sl, const double clp[5], int kmode, double W, int hop_ph, double *out_mx) {
    double fs = 48000.0;
    double K = tan(M_PI*sl->f0/fs);
    double r4[4] = {0.1095, 0.5162, 1.6041, 6.1303};
    double ca[2], cb[2];
    for(int k=0;k<2;k++){double ta=r4[2*k]*K, tb=r4[2*k+1]*K; ca[k]=(1-ta)/(1+ta); cb[k]=(1-tb)/(1+tb);}
    static float *gin=NULL, *gout=NULL;
    if(!gin){gin=malloc(nf*4); gout=malloc(nf*4);}
    double xa[2]={0},ya[2]={0},xb[2]={0},yb[2]={0}, env2=0;
    double slope=1-1/sl->R, t_hi=sl->T+fabs(sl->g_db)/slope;
    float cur_gt=1.0f;
    for(size_t i=0;i<nf;i++){
        double va=sc[i], vb=sc[i];
        for(int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for(int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2=0.5*(va*va+vb*vb);
        if((int)(i&15)==hop_ph){
            double lv=10*log10(env2+1e-30)-3.010299956639812;
            double cl=slope*(sk_fn(lv-sl->T,kmode,W)-sk_fn(lv-t_hi,kmode,W));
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
    double sse=0, sig=0, mx=0;
    for(size_t i=4096;i<nf;i++){
        double g=gout[i];
        double eL=(xin100[2*i]+(g-1)*bpL[i])-xref[2*i], eR=(xin100[2*i+1]+(g-1)*bpR[i])-xref[2*i+1];
        sse+=eL*eL+eR*eR; sig+=xref[2*i]*xref[2*i]+xref[2*i+1]*xref[2*i+1];
        if(fabs(eL)>mx)mx=fabs(eL); if(fabs(eR)>mx)mx=fabs(eR);
    }
    if(out_mx)*out_mx=mx;
    return 10*log10(sig/sse);
}

static double eval_s8_cfg(const double clp[5], int kmode, double W, int hop_ph, int box_after_xf, double f_min, double *out_mx) {
    double fs = 48000.0;
    double pt_m = 0.44221925735473633, u = 0.25 / pt_m;
    double f0 = 400.0 * pow(374.1657409667969 / 400.0, u);
    double g_db = 18.0 + u * (8.0 - 18.0);
    double ratio = 2.5, thresh = -14.695173263549805;
    double slope = 1.0 - 1.0/ratio, t_lo = thresh - g_db/slope, G_max = pow(10.0, g_db/20.0);

    double f_hilb = sqrt(f_min * f0);
    double Kh = tan(M_PI * f_hilb / fs);
    double r4[4] = {0.1095, 0.5162, 1.6041, 6.1303};
    double ca[2], cb[2];
    for(int k=0;k<2;k++){double ta=r4[2*k]*Kh, tb=r4[2*k+1]*Kh; ca[k]=(1-ta)/(1+ta); cb[k]=(1-tb)/(1+tb);}

    static float *gin=NULL, *gout=NULL;
    if(!gin){gin=malloc(nf*4); gout=malloc(nf*4);}
    double xa[2]={0},ya[2]={0},xb[2]={0},yb[2]={0}, env2=0;
    float cur_gt=(float)G_max;
    for(size_t i=0;i<nf;i++){
        double va=sc8[i], vb=sc8[i];
        for(int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for(int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2=0.5*(va*va+vb*vb);
        if((int)(i&15)==hop_ph){
            double lv=10*log10(env2+1e-30)-3.010299956639812;
            double cl=slope*(sk_fn(thresh-lv,kmode,W)-sk_fn(t_lo-lv,kmode,W));
            cur_gt=(float)pow(10.0,cl/20.0);
        }
        gin[i]=cur_gt;
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    for(size_t pos=0;pos<nf;pos+=512){size_t m=(pos+512<=nf)?512:(nf-pos); const float *pi[1]={gin+pos}; float *po[1]={gout+pos}; vDSP_biquadm(st,pi,1,po,1,(vDSP_Length)m);}
    vDSP_biquadm_DestroySetup(st);

    double K = 2.0 * M_PI * f0 / fs;
    double kp_old = K/G_max, kp_new = K/G_max, zLo=0, zRo=0, zLn=0, zRn=0;
    double g_ring[1024], g_sum=0; int g_idx=0, g_cnt=0;
    int xf_len = 961, xf_pos = 961; double inv_xf = 1.0/960.0;
    double sse=0, sig=0, mx=0;
    for(size_t pos=0;pos<nf;pos+=512){
        size_t m=(pos+512<=nf)?512:(nf-pos);
        if (!box_after_xf) {
            for(size_t k=0;k<m;k++){double gv=gout[pos+k]; if(gv<0.2)gv=0.2; if(g_cnt<1024){g_ring[g_idx]=gv;g_sum+=gv;g_cnt++;}else{g_sum+=gv-g_ring[g_idx];g_ring[g_idx]=gv;} g_idx=(g_idx+1)&1023;}
        }
        if(xf_pos >= xf_len){
            kp_new = (g_cnt > 0) ? (K / (g_sum / (double)g_cnt)) : (K / G_max);
            if(pos==0) kp_old = kp_new;
            zLn=zLo; zRn=zRo; xf_pos=0;
        }
        double pb0o=kp_old/(1+kp_old), pa1o=(kp_old-1)/(1+kp_old);
        double pb0n=kp_new/(1+kp_new), pa1n=(kp_new-1)/(1+kp_new);
        for(size_t k=0;k<m;k++){
            size_t i=pos+k; double xL=xin025[2*i], xR=xin025[2*i+1], G=gout[i];
            double lo=pb0o*xL+zLo; zLo=pb0o*xL-pa1o*lo;
            double ro=pb0o*xR+zRo; zRo=pb0o*xR-pa1o*ro;
            double lL=lo, lR=ro;
            if(xf_pos<xf_len){
                double ln=pb0n*xL+zLn; zLn=pb0n*xL-pa1n*ln;
                double rn=pb0n*xR+zRn; zRn=pb0n*xR-pa1n*rn;
                double uu=xf_pos*inv_xf, ww=uu*uu;
                lL=lo+ww*(ln-lo); lR=ro+ww*(rn-ro);
                xf_pos++;
                if(xf_pos==xf_len){kp_old=kp_new;pb0o=pb0n;pa1o=pa1n;zLo=zLn;zRo=zRn;}
            }
            if(i>=4096){
                double eL=(xL+(G-1)*lL)-xref8[2*i], eR=(xR+(G-1)*lR)-xref8[2*i+1];
                sse+=eL*eL+eR*eR; sig+=xref8[2*i]*xref8[2*i]+xref8[2*i+1]*xref8[2*i+1];
                if(fabs(eL)>mx)mx=fabs(eL); if(fabs(eR)>mx)mx=fabs(eR);
            }
        }
        if (box_after_xf) {
            for(size_t k=0;k<m;k++){double gv=gout[pos+k]; if(gv<0.2)gv=0.2; if(g_cnt<1024){g_ring[g_idx]=gv;g_sum+=gv;g_cnt++;}else{g_sum+=gv-g_ring[g_idx];g_ring[g_idx]=gv;} g_idx=(g_idx+1)&1023;}
        }
    }
    if(out_mx)*out_mx=mx;
    return 10*log10(sig/sse);
}

int main(void) {
    FILE *f1 = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32", "rb");
    FILE *f2 = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32", "rb");
    FILE *f8 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32", "rb");
    fseek(f1,0,SEEK_END); nf=ftell(f1)/8; rewind(f1);
    xin100=malloc(nf*8); xin025=malloc(nf*8); xref8=malloc(nf*8);
    fread(xin100,4,nf*2,f1); fread(xin025,4,nf*2,f2); fread(xref8,4,nf*2,f8);
    fclose(f1); fclose(f2); fclose(f8);

    double fs = 48000.0;
    double pt_m = 0.44221925735473633, u = 0.25/pt_m;
    double f0_8 = 400.0 * pow(374.1657409667969/400.0, u);
    double Ksc = tan(M_PI*f0_8/fs), dsc = 1+Ksc/0.7071067811865476+Ksc*Ksc;
    double sb0=Ksc*Ksc/dsc, sb1=2*sb0, sb2=sb0, sa1=2*(Ksc*Ksc-1)/dsc, sa2=(1-Ksc/0.7071067811865476+Ksc*Ksc)/dsc;
    sc8=malloc(nf*8); double sz1=0,sz2=0;
    for(size_t i=0;i<nf;i++){double xs=(double)xin025[2*i]+(double)xin025[2*i+1]; double y=sb0*xs+sz1; sz1=sb1*xs-sa1*y+sz2; sz2=sb2*xs-sa2*y; sc8[i]=y;}

    /* Load Slot 13 & Slot 10 */
    Slot15 s13 = {"Slot 13", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s13_v100_ref.f32", 610.5720825195312, 2.0, -2.0, 2.0, -20.0};
    Slot15 s10 = {"Slot 10", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s10_ref.f32",      206.54730224609375, 3.0, -2.558959722518921, 2.5, -27.77104377746582};
    float *r13=malloc(nf*8), *r10=malloc(nf*8);
    FILE *fr=fopen(s13.path,"rb"); fread(r13,4,nf*2,fr); fclose(fr);
    fr=fopen(s10.path,"rb"); fread(r10,4,nf*2,fr); fclose(fr);

    double *bL13=malloc(nf*8), *bR13=malloc(nf*8), *sc13=malloc(nf*8);
    double *bL10=malloc(nf*8), *bR10=malloc(nf*8), *sc10=malloc(nf*8);
    for(int j=0;j<2;j++){
        Slot15 *sl = (j==0)?&s13:&s10;
        double *bL=(j==0)?bL13:bL10, *bR=(j==0)?bR13:bR10, *sc=(j==0)?sc13:sc10;
        double K=tan(M_PI*sl->f0/fs), d=1+K/sl->Q+K*K;
        double b0=(K/sl->Q)/d, b2=-b0, a1=2*(K*K-1)/d, a2=(1-K/sl->Q+K*K)/d;
        double z1L=0,z2L=0,z1R=0,z2R=0,z1S=0,z2S=0;
        for(size_t i=0;i<nf;i++){
            double xL=xin100[2*i], xR=xin100[2*i+1];
            double yL=b0*xL+z1L; z1L=-a1*yL+z2L; z2L=b2*xL-a2*yL; bL[i]=yL;
            double yR=b0*xR+z1R; z1R=-a1*yR+z2R; z2R=b2*xR-a2*yR; bR[i]=yR;
            double xs=xL+xR; double yS=b0*xs+z1S; z1S=-a1*yS+z2S; z2S=b2*xs-a2*yS; sc[i]=yS;
        }
    }

    double Kl=tan(M_PI*20.0/fs), dl=1+Kl/0.651+Kl*Kl;
    double clp[5]={(float)(Kl*Kl/dl),(float)(2*Kl*Kl/dl),(float)(Kl*Kl/dl),(float)(2*(Kl*Kl-1)/dl),(float)((1-Kl/0.651+Kl*Kl)/dl)};

    printf("=== KNEE SWEEP across Slot 8 (v025), Slot 13, Slot 10 ===\n");
    struct { const char *n; int m; double w; } ks[] = {
        {"quad W=3.0", 0, 3.0}, {"quad W=4.0", 0, 4.0}, {"quad W=4.5", 0, 4.5},
        {"quad W=5.0", 0, 5.0}, {"quad W=5.5", 0, 5.5}, {"quad W=6.0", 0, 6.0},
        {"quad W=7.0", 0, 7.0}, {"softp k=0.7", 1, 0.7}, {"softp k=0.85", 1, 0.85},
        {"softp k=1.0", 1, 1.0}, {"cubic W=6.0", 2, 6.0}, {"cubic W=7.0", 2, 7.0},
        {"hyp W=1.0", 3, 1.0}, {"hyp W=1.2", 3, 1.2},
    };
    for(int i=0;i<14;i++){
        double m8, m13, m10;
        double v8  = eval_s8_cfg(clp, ks[i].m, ks[i].w, 0, 0, 20.0, &m8);
        double v13 = eval_s15_knee(r13, sc13, bL13, bR13, &s13, clp, ks[i].m, ks[i].w, 0, &m13);
        double v10 = eval_s15_knee(r10, sc10, bL10, bR10, &s10, clp, ks[i].m, ks[i].w, 0, &m10);
        printf("  %-13s: S8=%6.2f (%.3e) | S13=%6.2f (%.3e) | S10=%6.2f (%.3e)\n",
               ks[i].n, v8, m8, v13, m13, v10, m10);
    }

    printf("\n=== Slot 8 box_after_xf & f_min & hop_ph sweep (quad W=5.0) ===\n");
    for(int ba=0;ba<=1;ba++)
        printf("  box_after_xf=%d: S8=%.2f dB\n", ba, eval_s8_cfg(clp, 0, 5.0, 0, ba, 20.0, NULL));
    for(double fm=16.0; fm<=24.0; fm+=2.0)
        printf("  f_min=%4.1f Hz : S8=%.2f dB\n", fm, eval_s8_cfg(clp, 0, 5.0, 0, 0, fm, NULL));
    for(int ph=0;ph<16;ph+=2)
        printf("  hop_ph=%2d: S8=%.2f | S13=%.2f | S10=%.2f\n", ph,
               eval_s8_cfg(clp, 0, 5.0, ph, 0, 20.0, NULL),
               eval_s15_knee(r13, sc13, bL13, bR13, &s13, clp, 0, 5.0, ph, NULL),
               eval_s15_knee(r10, sc10, bL10, bR10, &s10, clp, 0, 5.0, ph, NULL));

    printf("\n=== lp_g Q sweep on S8, S13, S10 (quad W=5.0) ===\n");
    double Qs[6] = {0.630, 0.642, 0.648, 0.651, 0.654, 0.665};
    for(int qi=0;qi<6;qi++){
        double Ql = Qs[qi], d2 = 1+Kl/Ql+Kl*Kl;
        double c2[5]={(float)(Kl*Kl/d2),(float)(2*Kl*Kl/d2),(float)(Kl*Kl/d2),(float)(2*(Kl*Kl-1)/d2),(float)((1-Kl/Ql+Kl*Kl)/d2)};
        printf("  Q=%.3f: S8=%.2f | S13=%.2f | S10=%.2f\n", Ql,
               eval_s8_cfg(c2, 0, 5.0, 0, 0, 20.0, NULL),
               eval_s15_knee(r13, sc13, bL13, bR13, &s13, c2, 0, 5.0, 0, NULL),
               eval_s15_knee(r10, sc10, bL10, bR10, &s10, c2, 0, 5.0, 0, NULL));
    }
    return 0;
}
