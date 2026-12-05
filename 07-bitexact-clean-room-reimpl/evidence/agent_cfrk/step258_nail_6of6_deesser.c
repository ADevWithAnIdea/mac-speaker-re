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
    /* First test exact hit post={40251ee3, bfc94306, be35e2fb, bee14fd3, 3e8a4956} and neighbors on target[0..5]
     * AND also check pre[1] +-1 ULP! */
    const uint32_t target[6] = {0x3f000000u, 0x31a925bau, 0x32041208u, 0x31a66ec0u, 0x31a2b65au, 0xb1759da4u};
    uint32_t post_u[5] = {0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd3u, 0x3e8a4956u};
    double b0=u2f(post_u[0]), b1=u2f(post_u[1]), b2=u2f(post_u[2]), a1=u2f(post_u[3]), a2=u2f(post_u[4]);
    uint32_t pre_u[5] = {f2u((float)(1.0/b0)), f2u((float)(a1/b0)), f2u((float)(a2/b0)), f2u((float)(b1/b0)), f2u((float)(b2/b0))};
    printf("Candidate post: %08x %08x %08x %08x %08x\n", post_u[0], post_u[1], post_u[2], post_u[3], post_u[4]);
    printf("Candidate pre : %08x %08x %08x %08x %08x\n", pre_u[0], pre_u[1], pre_u[2], pre_u[3], pre_u[4]);

    /* Check +-1 ULP on pre[0..4] around candidate! */
    float xL[16]={0}, xR[16]={0}; xL[0]=0.5f; xR[0]=0.3f;
    uint32_t best_pre[5]; memcpy(best_pre, pre_u, 20);
    for(int e0=-1;e0<=1;e0++) for(int e1=-1;e1<=1;e1++) for(int e2=-1;e2<=1;e2++) for(int e3=-1;e3<=1;e3++) for(int e4=-1;e4<=1;e4++){
        double p2[10], b2a[10];
        uint32_t pu[5]={pre_u[0]+e0, pre_u[1]+e1, pre_u[2]+e2, pre_u[3]+e3, pre_u[4]+e4};
        for(int i=0;i<5;i++){p2[i]=p2[5+i]=(double)u2f(pu[i]); b2a[i]=b2a[5+i]=(double)u2f(post_u[i]);}
        vDSP_biquadm_Setup sp=vDSP_biquadm_CreateSetup(p2,1,2), sb=vDSP_biquadm_CreateSetup(b2a,1,2);
        float mL[16],mR[16],oL[16],oR[16];
        const float *i1[2]={xL,xR}; float *o1[2]={mL,mR}; vDSP_biquadm(sp,i1,1,o1,1,16);
        const float *i2[2]={mL,mR}; float *o2[2]={oL,oR}; vDSP_biquadm(sb,i2,1,o2,1,16);
        int ex=0; for(int k=0;k<6;k++) if(f2u(oL[k])==target[k]) ex++;
        if (ex == 6) {
            printf("6/6 EXACT MATCH! e=(%d,%d,%d,%d,%d) pre=%08x %08x %08x %08x %08x\n",
                   e0,e1,e2,e3,e4, pu[0],pu[1],pu[2],pu[3],pu[4]);
            memcpy(best_pre, pu, 20);
        }
        vDSP_biquadm_DestroySetup(sp); vDSP_biquadm_DestroySetup(sb);
    }

    /* NOW benchmark this exact (best_pre, post_u) on FULL system_sounds HF sat_only os=0 de=12 (1,226,268 samples)!! */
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
    for(int i=0;i<5;i++){p2[i]=p2[5+i]=(double)u2f(best_pre[i]); b2a[i]=b2a[5+i]=(double)u2f(post_u[i]);}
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
    return 0;
}
