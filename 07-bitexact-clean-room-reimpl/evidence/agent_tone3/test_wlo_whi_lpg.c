#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double sk(double u, double W) {
    if (W <= 1e-9) return (u > 0.0) ? u : 0.0;
    if (u <= -0.5*W) return 0.0;
    if (u >=  0.5*W) return u;
    double t = u + 0.5*W;
    return (t*t)/(2.0*W);
}

typedef struct { const char *name, *path; double f0, Q, g_db, R, T; } Slot15;

static float *xin100, *xin025, *xref8, *xref[4];
static double *sc8, *bpL[4], *bpR[4], *sc15[4];
static size_t nf;
static Slot15 s15[4] = {
    {"S10( 206)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s10_ref.f32",      206.54730224609375, 3.0, -2.558959722518921, 2.5, -27.77104377746582},
    {"S13( 611)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s13_v100_ref.f32", 610.5720825195312,  2.0, -2.0,               2.0, -20.0},
    {"S 2( 948)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s2_v100_ref.f32",  948.3499755859375,  2.0, -2.5885653495788574,2.0, -17.07217788696289},
    {"S 0(1910)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s0_v100_ref.f32",  1910.005615234375,  1.6, -2.0,               2.0, -23.678184509277344},
};

static double eval_s15(int idx, const double clp[5], double W_lo, double W_hi, int hi_in_outdb, const double r4[4]) {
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
    for(size_t i=0;i<nf;i++){
        double va=sc15[idx][i], vb=sc15[idx][i];
        for(int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for(int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2=0.5*(va*va+vb*vb);
        if((i&15)==0){
            double lv=10*log10(env2+1e-30)-3.010299956639812;
            double cl;
            if (hi_in_outdb) {
                double cut = slope * sk(lv - sl->T, W_lo);
                cl = max_cut - sk(max_cut - cut, W_hi);
            } else {
                cl = slope * (sk(lv - sl->T, W_lo) - sk(lv - t_hi, W_hi));
            }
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
    double sse=0, sig=0;
    for(size_t i=4096;i<nf;i++){
        double g=gout[i];
        double eL=(xin100[2*i]+(g-1)*bpL[idx][i])-xref[idx][2*i], eR=(xin100[2*i+1]+(g-1)*bpR[idx][i])-xref[idx][2*i+1];
        sse+=eL*eL+eR*eR; sig+=xref[idx][2*i]*xref[idx][2*i]+xref[idx][2*i+1]*xref[idx][2*i+1];
    }
    return 10*log10(sig/sse);
}

static double eval_s8(const double clp[5], double W_lo, double W_hi, int hi_in_outdb, const double r4[4]) {
    double fs = 48000.0;
    double pt_m = 0.44221925735473633, u = 0.25 / pt_m;
    double f0 = 400.0 * pow(374.1657409667969 / 400.0, u);
    double g_db = 18.0 + u * (8.0 - 18.0);
    double ratio = 2.5, thresh = -14.695173263549805;
    double slope = 1.0 - 1.0/ratio, t_lo = thresh - g_db/slope, G_max = pow(10.0, g_db/20.0);

    double Kh = tan(M_PI * sqrt(20.0 * f0) / fs);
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
        if((i&15)==0){
            double lv=10*log10(env2+1e-30)-3.010299956639812;
            double cl;
            if (hi_in_outdb) {
                double b = slope * sk(thresh - lv, W_lo);
                cl = g_db - sk(g_db - b, W_hi);
            } else {
                cl = slope * (sk(thresh - lv, W_lo) - sk(t_lo - lv, W_hi));
            }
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
    double sse=0, sig=0;
    for(size_t pos=0;pos<nf;pos+=512){
        size_t m=(pos+512<=nf)?512:(nf-pos);
        for(size_t k=0;k<m;k++){double gv=gout[pos+k]; if(gv<0.2)gv=0.2; if(g_cnt<1024){g_ring[g_idx]=gv;g_sum+=gv;g_cnt++;}else{g_sum+=gv-g_ring[g_idx];g_ring[g_idx]=gv;} g_idx=(g_idx+1)&1023;}
        if(xf_pos >= xf_len){ kp_new = K / (g_sum / (double)g_cnt); if(pos==0) kp_old = kp_new; zLn=zLo; zRn=zRo; xf_pos=0; }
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
            }
        }
    }
    return 10*log10(sig/sse);
}

int main(void) {
    FILE *f1=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32","rb");
    FILE *f2=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32","rb");
    FILE *f8=fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32","rb");
    fseek(f1,0,SEEK_END); nf=ftell(f1)/8; rewind(f1);
    xin100=malloc(nf*8); xin025=malloc(nf*8); xref8=malloc(nf*8);
    fread(xin100,4,nf*2,f1); fread(xin025,4,nf*2,f2); fread(xref8,4,nf*2,f8);
    fclose(f1); fclose(f2); fclose(f8);

    double fs=48000.0;
    double pt_m=0.44221925735473633, u=0.25/pt_m;
    double f0_8=400.0*pow(374.1657409667969/400.0, u);
    double Ksc=tan(M_PI*f0_8/fs), dsc=1+Ksc/0.7071067811865476+Ksc*Ksc;
    double sb0=Ksc*Ksc/dsc, sb1=2*sb0, sb2=sb0, sa1=2*(Ksc*Ksc-1)/dsc, sa2=(1-Ksc/0.7071067811865476+Ksc*Ksc)/dsc;
    sc8=malloc(nf*8); double sz1=0,sz2=0;
    for(size_t i=0;i<nf;i++){double xs=(double)xin025[2*i]+(double)xin025[2*i+1]; double y=sb0*xs+sz1; sz1=sb1*xs-sa1*y+sz2; sz2=sb2*xs-sa2*y; sc8[i]=y;}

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

    double r4[4] = {0.1095, 0.5162, 1.6041, 6.1303};
    double Kl=tan(M_PI*20.0/fs), dl=1+Kl/0.651+Kl*Kl;
    double clp_651[5]={(float)(Kl*Kl/dl),(float)(2*Kl*Kl/dl),(float)(Kl*Kl/dl),(float)(2*(Kl*Kl-1)/dl),(float)((1-Kl/0.651+Kl*Kl)/dl)};

    /* 1. Test W_lo vs W_hi (output-dB composed vs input-dB subtracted!) */
    printf("=== 1. Separate (W_lo, W_hi) across ALL 5 enable_ar=0 slots ===\n");
    struct { double wlo, whi; int mode; } cfgs[] = {
        {4.0, 4.0, 0}, {4.5, 4.5, 0}, {5.0, 5.0, 0},
        {4.5, 2.0, 0}, {4.5, 2.5, 0}, {4.5, 3.0, 0}, {5.0, 2.0, 0}, {5.0, 2.5, 0}, {5.0, 3.0, 0},
        {4.5, 1.0, 1}, {4.5, 1.5, 1}, {5.0, 1.0, 1}, {5.0, 1.5, 1}, {5.0, 2.0, 1},
    };
    for(int i=0;i<14;i++){
        double v8  = eval_s8(clp_651, cfgs[i].wlo, cfgs[i].whi, cfgs[i].mode, r4);
        double v10 = eval_s15(0, clp_651, cfgs[i].wlo, cfgs[i].whi, cfgs[i].mode, r4);
        double v13 = eval_s15(1, clp_651, cfgs[i].wlo, cfgs[i].whi, cfgs[i].mode, r4);
        double v2  = eval_s15(2, clp_651, cfgs[i].wlo, cfgs[i].whi, cfgs[i].mode, r4);
        double v0  = eval_s15(3, clp_651, cfgs[i].wlo, cfgs[i].whi, cfgs[i].mode, r4);
        printf("  m=%d W=(%.1f,%.1f): S8=%5.2f | S10=%5.2f | S13=%5.2f | S2=%5.2f | S0=%5.2f | avg=%5.2f\n",
               cfgs[i].mode, cfgs[i].wlo, cfgs[i].whi, v8, v10, v13, v2, v0, (v8+v10+v13+v2+v0)/5.0);
    }

    /* 2. Test exact sum=114*2^-24 lp_g candidates (from our earlier crack_lpg_complete!) */
    printf("\n=== 2. Exact lp_g (sum=114*2^-24) candidates across ALL 5 slots (with W=(4.5, 2.5)) ===\n");
    double sum114 = 114.0 * ldexp(1.0, -24);
    double a1s[] = { -1.995981336, -1.995965, -1.995950, -1.995935, -1.995920, -1.995911717, -1.995900, (float)(2*(Kl*Kl-1)/dl) };
    double b0s[] = { 1.711e-6, 1.710e-6, 1.709e-6, 1.708e-6, 1.707e-6, 1.706e-6, (float)(Kl*Kl/dl) };
    for(int ia=0; ia<8; ia++){
        float a1f = (float)a1s[ia];
        float a2f = (float)(sum114 - 1.0 - (double)a1f);
        /* Pick best b0 around 1.708e-6..1.711e-6 */
        double best_avg = -1, best_b0 = 0, b_res[5]={0};
        for(int ib=0; ib<7; ib++){
            float b0f = (float)b0s[ib];
            double c[5] = {b0f, 2.0f*b0f, b0f, a1f, a2f};
            double v8=eval_s8(c,4.5,2.5,0,r4), v10=eval_s15(0,c,4.5,2.5,0,r4), v13=eval_s15(1,c,4.5,2.5,0,r4), v2=eval_s15(2,c,4.5,2.5,0,r4), v0=eval_s15(3,c,4.5,2.5,0,r4);
            double avg=(v8+v10+v13+v2+v0)/5.0;
            if(avg>best_avg){best_avg=avg; best_b0=b0f; b_res[0]=v8;b_res[1]=v10;b_res[2]=v13;b_res[3]=v2;b_res[4]=v0;}
        }
        printf("  a1=%.9f a2=%.9f b0=%.6e: S8=%5.2f S10=%5.2f S13=%5.2f S2=%5.2f S0=%5.2f | avg=%5.2f\n",
               a1f, a2f, best_b0, b_res[0], b_res[1], b_res[2], b_res[3], b_res[4], best_avg);
    }
    return 0;
}
