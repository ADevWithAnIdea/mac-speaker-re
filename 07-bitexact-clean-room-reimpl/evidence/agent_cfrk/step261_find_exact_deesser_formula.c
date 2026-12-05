#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static float *load_f32(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = (float *)malloc((size_t)sz); fread(p, 1, (size_t)sz, f); fclose(f); *out_n = (size_t)sz / 4; return p;
}

int main(void) {
    const uint32_t t_post[5] = {0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd8u, 0x3e8a4959u};
    const uint32_t t_pre[5]  = {0x3ec672e7u, 0xbe2ea8e2u, 0x3dd66598u, 0xbf1c042cu, 0xbd8cff31u};

    float fb0=u2f(t_post[0]), fb1=u2f(t_post[1]), fb2=u2f(t_post[2]), fa1=u2f(t_post[3]), fa2=u2f(t_post[4]);
    printf("f32 1/post: %08x %08x %08x %08x %08x\n",
           f2u(1.0f/fb0), f2u(fa1/fb0), f2u(fa2/fb0), f2u(fb1/fb0), f2u(fb2/fb0));
    printf("t_pre     : %08x %08x %08x %08x %08x\n",
           t_pre[0], t_pre[1], t_pre[2], t_pre[3], t_pre[4]);

    size_t n4=0, nr=0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de12.f32", &nr);
    size_t nf = n4/4;
    float *hL=malloc(nf*4), *hR=malloc(nf*4);
    for (size_t i=0;i<nf;i++){ hL[i]=in4[4*i+2]; hR[i]=in4[4*i+3]; }

    double det_c[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        float w0=(float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0), sw=sinf(w0), sp=(float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
        float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
        float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
        for(int ch=0;ch<2;ch++){det_c[s*10+ch*5]=b0f;det_c[s*10+ch*5+1]=b1f;det_c[s*10+ch*5+2]=b0f;det_c[s*10+ch*5+3]=a1f;det_c[s*10+ch*5+4]=a2f;}
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    double p2[10], b2a[10];
    for(int i=0;i<5;i++){p2[i]=p2[5+i]=(double)u2f(t_pre[i]); b2a[i]=b2a[5+i]=(double)u2f(t_post[i]);}
    vDSP_biquadm_Setup sp=vDSP_biquadm_CreateSetup(p2,1,2), sb=vDSP_biquadm_CreateSetup(b2a,1,2);
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    const double ONE=(double)(1.0f+1e-6f);
    float D=0; size_t diffs=0; double sig2=0, err2=0, maxa=0;
    for(size_t pos=0; pos<nf; pos+=512){
        size_t n=(nf-pos<512)?(nf-pos):512;
        float bL[512],bR[512],bpL[512],bpR[512]; memcpy(bL,hL+pos,n*4); memcpy(bR,hR+pos,n*4);
        const float *di[2]={bL,bR}; float *do_[2]={bpL,bpR}; vDSP_biquadm(det,di,1,do_,1,n);
        float eL,eR,beL,beR; vDSP_svesq(bL,1,&eL,n); vDSP_svesq(bR,1,&eR,n); vDSP_svesq(bpL,1,&beL,n); vDSP_svesq(bpR,1,&beR,n);
        float rf=sqrtf((eL+eR)/(float)(2*n)), rb=sqrtf((beL+beR)/(float)(2*n));
        float d=20.0f*log10f(rb/(rf+1e-6f)+1e-6f); float r=expf(-(float)n/4800.0f); D=fmaf(1.0f-r,d-D,D);
        float s_db=0.5f*(D+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf=(float)(pow(10.0,(double)s_db/20.0)*ONE), inv_sf=1.0f/sf;
        const float *i1[2]={bL,bR}; float *o1[2]={bL,bR}; vDSP_biquadm(sp,i1,1,o1,1,n);
        for(size_t i=0;i<n;i++){float uL=bL[i]*sf;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=bR[i]*sf;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; bL[i]=uL; bR[i]=uR;}
        vDSP_vpoly(sat_poly,1,bL,1,bL,1,n,3); vDSP_vpoly(sat_poly,1,bR,1,bR,1,n,3);
        for(size_t i=0;i<n;i++){bL[i]*=inv_sf; bR[i]*=inv_sf;}
        const float *i2[2]={bL,bR}; float *o2[2]={bL,bR}; vDSP_biquadm(sb,i2,1,o2,1,n);
        for(size_t i=0;i<n;i++){
            double rL=ref[(pos+i)*2], rR=ref[(pos+i)*2+1];
            double e0=fabs((double)bL[i]-rL), e1=fabs((double)bR[i]-rR);
            if(e0>maxa)maxa=e0; if(e1>maxa)maxa=e1; err2+=e0*e0+e1*e1; sig2+=rL*rL+rR*rR;
            if(f2u(bL[i])!=f2u((float)rL))diffs++; if(f2u(bR[i])!=f2u((float)rR))diffs++;
        }
    }
    printf("FULL system_sounds HF sat0 de12: diffs=%7zu/1226268  max_abs=%.3e  SNR=%.2f dB\n",
           diffs, maxa, 10.0*log10(sig2/(err2+1e-30)));

    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;
    const float f0=10000.0f, Q=1.0f, fs=48000.0f;
    printf("\n=== Pole formula check (target a1=bee14fd8, a2=3e8a4959) ===\n");
    float w0_a = (float)(2.0*PId*f0/fs), w0_b = 2.0f*PIf*f0/fs;
    double w0_d = 2.0*PId*f0/fs;
    float sig_a = w0_a/(2.0f*Q), sig_b = w0_b/(2.0f*Q);
    double sig_d = w0_d/(2.0*Q);
    printf("  expf(w0_a) sqrtf(w0*w0-sig*sig)      : a1=%08x a2=%08x\n",
           f2u(-2.0f*expf(-sig_a)*cosf(sqrtf(w0_a*w0_a - sig_a*sig_a))), f2u(expf(-2.0f*sig_a)));
    printf("  expf(w0_a) sqrtf(fmaf(-sig,sig,w0^2)): a1=%08x a2=%08x\n",
           f2u(-2.0f*expf(-sig_a)*cosf(sqrtf(fmaf(-sig_a,sig_a,w0_a*w0_a)))), f2u(expf(-2.0f*sig_a)));
    printf("  expf(w0_a) w0*sqrtf(1-0.25/Q^2)      : a1=%08x a2=%08x\n",
           f2u(-2.0f*expf(-sig_a)*cosf(w0_a*sqrtf(1.0f-0.25f/(Q*Q)))), f2u(expf(-2.0f*sig_a)));
    printf("  exp2f(w0_a) sqrtf(w0*w0-sig*sig)     : a1=%08x a2=%08x\n",
           f2u(-2.0f*exp2f(-sig_a*LOG2Ef)*cosf(sqrtf(w0_a*w0_a-sig_a*sig_a))), f2u(exp2f(-2.0f*sig_a*LOG2Ef)));
    printf("  expf(w0_a) sqrt(double)              : a1=%08x a2=%08x\n",
           f2u((float)(-2.0*exp(-(double)sig_a)*cos(sqrt((double)w0_a*(double)w0_a-(double)sig_a*(double)sig_a)))), f2u((float)exp(-2.0*(double)sig_a)));
    printf("  expf(w0_b) w0*sqrtf(1-0.25/Q^2)      : a1=%08x a2=%08x\n",
           f2u(-2.0f*expf(-sig_b)*cosf(w0_b*sqrtf(1.0f-0.25f/(Q*Q)))), f2u(expf(-2.0f*sig_b)));
    printf("  exp(w0_d)                            : a1=%08x a2=%08x\n",
           f2u((float)(-2.0*exp(-sig_d)*cos(sqrt(w0_d*w0_d-sig_d*sig_d)))), f2u((float)exp(-2.0*sig_d)));
    printf("  r=expf(-sig_a), a2=r*r               : a1=%08x a2=%08x\n",
           f2u(-2.0f*expf(-sig_a)*cosf(sqrtf(w0_a*w0_a-sig_a*sig_a))), f2u(expf(-sig_a)*expf(-sig_a)));
    float fn = f0 / fs;
    double w0_cd = 2.0 * PId * (double)fn;
    printf("  exp(w0_cd)                           : a1=%08x a2=%08x\n",
           f2u((float)(-2.0*exp(-w0_cd*0.5)*cos(w0_cd*sqrt(0.75)))), f2u((float)exp(-w0_cd)));
    return 0;
}
