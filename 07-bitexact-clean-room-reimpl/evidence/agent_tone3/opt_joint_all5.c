#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double sk_q(double u, double W) {
    if (u <= -0.5*W) return 0.0;
    if (u >=  0.5*W) return u;
    double t = u + 0.5*W;
    return (t*t)/(2.0*W);
}
static double sk_c(double u, double W) {
    if (u <= -0.5*W) return 0.0;
    if (u >=  0.5*W) return u;
    double t = (u + 0.5*W) / W;
    return W * (t*t*t - 0.5*t*t*t*t);
}

typedef struct { const char *name, *path; double f0, Q, g_db, R, T; } Slot15;
static float *xin100, *xin025, *xref8_025, *xref8_100, *xref[4];
static double *sc8_025, *sc8_100, *bpL[4], *bpR[4], *sc15[4], clp[5];
static size_t nf;
static Slot15 s15[4] = {
    {"S10", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s10_ref.f32",      206.54730224609375, 3.0, -2.558959722518921, 2.5, -27.77104377746582},
    {"S13", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s13_v100_ref.f32", 610.5720825195312,  2.0, -2.0,               2.0, -20.0},
    {"S 2", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s2_v100_ref.f32",  948.3499755859375,  2.0, -2.5885653495788574,2.0, -17.07217788696289},
    {"S 0", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s0_v100_ref.f32",  1910.005615234375,  1.6, -2.0,               2.0, -23.678184509277344},
};

static double eval_s15(int idx, int ktype, double W, const double r4[4], size_t nuse, double *out_mx) {
    double fs = 48000.0;
    Slot15 *sl = &s15[idx];
    double K = tan(M_PI*sl->f0/fs);
    double ca[2], cb[2];
    for(int k=0;k<2;k++){double ta=r4[2*k]*K, tb=r4[2*k+1]*K; ca[k]=(1-ta)/(1+ta); cb[k]=(1-tb)/(1+tb);}
    static float *gin=NULL, *gout=NULL;
    if(!gin){gin=malloc(nf*4); gout=malloc(nf*4);}
    double xa[2]={0},ya[2]={0},xb[2]={0},yb[2]={0}, env2=0;
    double slope=1-1/sl->R, max_cut=fabs(sl->g_db), t_hi=sl->T+max_cut/slope;
    float cur_gt=1.0f;
    for(size_t i=0;i<nuse;i++){
        double va=sc15[idx][i], vb=sc15[idx][i];
        for(int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for(int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2=0.5*(va*va+vb*vb);
        if((i&15)==0){
            double lv=10*log10(env2+1e-30)-3.010299956639812;
            double cl = (ktype == 0)
                ? slope*(sk_q(lv-sl->T,W)-sk_q(lv-t_hi,W))
                : slope*(sk_c(lv-sl->T,W)-sk_c(lv-t_hi,W));
            cur_gt=(float)pow(10.0,-cl/20.0);
        }
        gin[i]=cur_gt;
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    for(size_t pos=0;pos<nuse;pos+=512){size_t m=(pos+512<=nuse)?512:(nuse-pos); const float *pi[1]={gin+pos}; float *po[1]={gout+pos}; vDSP_biquadm(st,pi,1,po,1,(vDSP_Length)m);}
    vDSP_biquadm_DestroySetup(st);
    double sse=0, sig=0, mx=0;
    for(size_t i=4096;i<nuse;i++){
        double g=gout[i];
        double eL=(xin100[2*i]+(g-1)*bpL[idx][i])-xref[idx][2*i], eR=(xin100[2*i+1]+(g-1)*bpR[idx][i])-xref[idx][2*i+1];
        sse+=eL*eL+eR*eR; sig+=xref[idx][2*i]*xref[idx][2*i]+xref[idx][2*i+1]*xref[idx][2*i+1];
        if(fabs(eL)>mx)mx=fabs(eL); if(fabs(eR)>mx)mx=fabs(eR);
    }
    if(out_mx)*out_mx=mx;
    return 10*log10(sig/sse);
}

static double eval_s8(int is_v100, int ktype, double W, const double r4[4], size_t nuse, double *out_mx) {
    double fs = 48000.0;
    double f0, g_db;
    const float *xin, *xref8;
    const double *sc8;
    if (!is_v100) {
        double pt_m=0.44221925735473633, u=0.25/pt_m;
        f0 = 400.0*pow(374.1657409667969/400.0, u);
        g_db = 18.0 + u*(8.0 - 18.0);
        xin = xin025; xref8 = xref8_025; sc8 = sc8_025;
    } else {
        f0 = 360.0; g_db = 3.5;
        xin = xin100; xref8 = xref8_100; sc8 = sc8_100;
    }
    double ratio=2.5, thresh=-14.695173263549805;
    double slope=1-1/ratio, t_lo=thresh-g_db/slope, G_max=pow(10.0, g_db/20.0);
    double Kh=tan(M_PI*sqrt(20.0*f0)/fs);
    double ca[2], cb[2];
    for(int k=0;k<2;k++){double ta=r4[2*k]*Kh, tb=r4[2*k+1]*Kh; ca[k]=(1-ta)/(1+ta); cb[k]=(1-tb)/(1+tb);}
    static float *gin=NULL, *gout=NULL;
    if(!gin){gin=malloc(nf*4); gout=malloc(nf*4);}
    double xa[2]={0},ya[2]={0},xb[2]={0},yb[2]={0}, env2=0;
    float cur_gt=(float)G_max;
    for(size_t i=0;i<nuse;i++){
        double va=sc8[i], vb=sc8[i];
        for(int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for(int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2=0.5*(va*va+vb*vb);
        if((i&15)==0){
            double lv=10*log10(env2+1e-30)-3.010299956639812;
            double cl = (ktype == 0)
                ? slope*(sk_q(thresh-lv,W)-sk_q(t_lo-lv,W))
                : slope*(sk_c(thresh-lv,W)-sk_c(t_lo-lv,W));
            cur_gt=(float)pow(10.0,cl/20.0);
        }
        gin[i]=cur_gt;
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    for(size_t pos=0;pos<nuse;pos+=512){size_t m=(pos+512<=nuse)?512:(nuse-pos); const float *pi[1]={gin+pos}; float *po[1]={gout+pos}; vDSP_biquadm(st,pi,1,po,1,(vDSP_Length)m);}
    vDSP_biquadm_DestroySetup(st);

    double K=2.0*M_PI*f0/fs, kp_old=K/G_max, kp_new=K/G_max, zLo=0,zRo=0,zLn=0,zRn=0;
    double g_ring[1024], g_sum=0; int g_idx=0, g_cnt=0, xf_len=961, xf_pos=961; double inv_xf=1.0/960.0;
    double sse=0, sig=0, mx=0;
    for(size_t pos=0;pos<nuse;pos+=512){
        size_t m=(pos+512<=nuse)?512:(nuse-pos);
        for(size_t k=0;k<m;k++){double gv=gout[pos+k]; if(gv<0.2)gv=0.2; if(g_cnt<1024){g_ring[g_idx]=gv;g_sum+=gv;g_cnt++;}else{g_sum+=gv-g_ring[g_idx];g_ring[g_idx]=gv;} g_idx=(g_idx+1)&1023;}
        if(xf_pos>=xf_len){ kp_new=K/(g_sum/(double)g_cnt); if(pos==0)kp_old=kp_new; zLn=zLo; zRn=zRo; xf_pos=0; }
        double pb0o=kp_old/(1+kp_old), pa1o=(kp_old-1)/(1+kp_old);
        double pb0n=kp_new/(1+kp_new), pa1n=(kp_new-1)/(1+kp_new);
        for(size_t k=0;k<m;k++){
            size_t i=pos+k; double xL=xin[2*i], xR=xin[2*i+1], G=gout[i];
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
    }
    if(out_mx)*out_mx=mx;
    return 10*log10(sig/sse);
}

int main(void) {
    FILE *f1=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32","rb");
    FILE *f2=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32","rb");
    FILE *f8a=fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32","rb");
    FILE *f8b=fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v100_ref.f32","rb");
    fseek(f1,0,SEEK_END); nf=ftell(f1)/8; rewind(f1);
    xin100=malloc(nf*8); xin025=malloc(nf*8); xref8_025=malloc(nf*8); xref8_100=malloc(nf*8);
    fread(xin100,4,nf*2,f1); fread(xin025,4,nf*2,f2); fread(xref8_025,4,nf*2,f8a); fread(xref8_100,4,nf*2,f8b);
    fclose(f1); fclose(f2); fclose(f8a); fclose(f8b);

    double fs=48000.0;
    /* Precompute sc8_025 and sc8_100 */
    double pt_m=0.44221925735473633, u=0.25/pt_m;
    double f0s[2] = {400.0*pow(374.1657409667969/400.0, u), 360.0};
    sc8_025=malloc(nf*8); sc8_100=malloc(nf*8);
    for(int j=0;j<2;j++){
        const float *xin = (j==0)?xin025:xin100;
        double *sc = (j==0)?sc8_025:sc8_100;
        double Ksc=tan(M_PI*f0s[j]/fs), dsc=1+Ksc/0.7071067811865476+Ksc*Ksc;
        double sb0=Ksc*Ksc/dsc, sb1=2*sb0, sb2=sb0, sa1=2*(Ksc*Ksc-1)/dsc, sa2=(1-Ksc/0.7071067811865476+Ksc*Ksc)/dsc;
        double sz1=0,sz2=0;
        for(size_t i=0;i<nf;i++){double xs=(double)xin[2*i]+(double)xin[2*i+1]; double y=sb0*xs+sz1; sz1=sb1*xs-sa1*y+sz2; sz2=sb2*xs-sa2*y; sc[i]=y;}
    }
    for(int idx=0;idx<4;idx++){
        xref[idx]=malloc(nf*8); bpL[idx]=malloc(nf*8); bpR[idx]=malloc(nf*8); sc15[idx]=malloc(nf*8);
        FILE *fr=fopen(s15[idx].path,"rb"); fread(xref[idx],4,nf*2,fr); fclose(fr);
        double K=tan(M_PI*s15[idx].f0/fs), d=1+K/s15[idx].Q+K*K;
        double b0=(K/s15[idx].Q)/d, b2=-b0, a1=2*(K*K-1)/d, a2=(1-K/s15[idx].Q+K*K)/d;
        double z1L=0,z2L=0,z1R=0,z2R=0,z1S=0,z2S=0;
        for(size_t i=0;i<nf;i++){
            double xL=xin100[2*i], xR=xin100[2*i+1];
            double yL=b0*xL+z1L; z1L=-a1*yL+z2L; z2L=b2*xL-a2*yL; bpL[idx][i]=yL;
            double yR=b0*xR+z1R; z1R=-a1*yR+z2R; z2R=b2*xR-a2*yR; bpR[idx][i]=yR;
            double xs=xL+xR; double yS=b0*xs+z1S; z1S=-a1*yS+z2S; z2S=b2*xs-a2*yS; sc15[idx][i]=yS;
        }
    }
    double Kl=tan(M_PI*20.0/fs), dl=1+Kl/0.651+Kl*Kl;
    clp[0]=(float)(Kl*Kl/dl); clp[1]=(float)(2*Kl*Kl/dl); clp[2]=clp[0]; clp[3]=(float)(2*(Kl*Kl-1)/dl); clp[4]=(float)((1-Kl/0.651+Kl*Kl)/dl);

    /* Jointly optimize universal r4[4] across ALL 6 refs (S8_v025, S8_v100, S10, S13, S2, S0)! */
    struct { const char *name; int kt; double W; } knees[3] = {
        {"quad W=4.0", 0, 4.0},
        {"quad W=4.5", 0, 4.5},
        {"cubic W=6.0", 1, 6.0},
    };
    for (int ki = 0; ki < 3; ki++) {
        double r4[4] = {0.11, 0.51, 1.60, 6.13};
        double cur = 0;
        /* Optimize on first 200k frames */
        #define SCORE(NU) (eval_s8(0,knees[ki].kt,knees[ki].W,r4,NU,NULL) + eval_s8(1,knees[ki].kt,knees[ki].W,r4,NU,NULL) + eval_s15(0,knees[ki].kt,knees[ki].W,r4,NU,NULL) + eval_s15(1,knees[ki].kt,knees[ki].W,r4,NU,NULL) + eval_s15(2,knees[ki].kt,knees[ki].W,r4,NU,NULL) + eval_s15(3,knees[ki].kt,knees[ki].W,r4,NU,NULL))
        cur = SCORE(200000);
        double step = 0.20;
        for (int it = 0; it < 45; it++) {
            int imp = 0;
            for (int k = 0; k < 4; k++) {
                double o = r4[k];
                for (int s = -1; s <= 1; s += 2) {
                    r4[k] = o * exp(s * step);
                    if (r4[k] < 0.02 || r4[k] > 20.0) { r4[k] = o; continue; }
                    double v = SCORE(200000);
                    if (v > cur) { cur = v; o = r4[k]; imp = 1; } else r4[k] = o;
                }
            }
            if (!imp) step *= 0.5;
            if (step < 5e-3) break;
        }
        double m8a, m8b, m10, m13, m2, m0;
        double v8a = eval_s8(0,knees[ki].kt,knees[ki].W,r4,nf,&m8a);
        double v8b = eval_s8(1,knees[ki].kt,knees[ki].W,r4,nf,&m8b);
        double v10 = eval_s15(0,knees[ki].kt,knees[ki].W,r4,nf,&m10);
        double v13 = eval_s15(1,knees[ki].kt,knees[ki].W,r4,nf,&m13);
        double v2  = eval_s15(2,knees[ki].kt,knees[ki].W,r4,nf,&m2);
        double v0  = eval_s15(3,knees[ki].kt,knees[ki].W,r4,nf,&m0);
        printf("%-11s | r4=[%.4f, %.4f, %.4f, %.4f] (rats %.2f, %.2f, %.2f)\n",
               knees[ki].name, r4[0], r4[1], r4[2], r4[3], r4[1]/r4[0], r4[2]/r4[1], r4[3]/r4[2]);
        printf("  S8_025=%5.2f(%.2e) S8_100=%5.2f(%.2e) S10=%5.2f(%.2e) S13=%5.2f(%.2e) S2=%5.2f(%.2e) S0=%5.2f(%.2e) | avg=%5.2f\n",
               v8a,m8a, v8b,m8b, v10,m10, v13,m13, v2,m2, v0,m0, (v8a+v8b+v10+v13+v2+v0)/6.0);
    }
    return 0;
}
