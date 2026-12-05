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
    size_t n4=0, nr=0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nr);
    size_t nf = n4/4; int nblk = (int)((nf+511)/512);
    float *xL=malloc(nf*4), *xR=malloc(nf*4);
    for (size_t i=0;i<nf;i++){xL[i]=in4[4*i+2]; xR[i]=in4[4*i+3];}

    double det_c[2][30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        double K=tan(M_PI*fcs[s]/48000.0), K2=K*K, c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        float w0f=(float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0f), sw=sinf(w0f), sp=(float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
        float a2p=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1p=-(1.0f+a2p)*cw;
        float b0p=ishps[s]?(((1.0f-a1p)+a2p)*0.25f):(((1.0f+a2p)+a1p)*0.25f), b1p=ishps[s]?(-2.0f*b0p):(2.0f*b0p);
        for(int ch=0;ch<2;ch++){
            det_c[0][s*10+ch*5]=b0;  det_c[0][s*10+ch*5+1]=b1;  det_c[0][s*10+ch*5+2]=b0;  det_c[0][s*10+ch*5+3]=a1;  det_c[0][s*10+ch*5+4]=a2;
            det_c[1][s*10+ch*5]=b0p; det_c[1][s*10+ch*5+1]=b1p; det_c[1][s*10+ch*5+2]=b0p; det_c[1][s*10+ch*5+3]=a1p; det_c[1][s*10+ch*5+4]=a2p;
        }
    }
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    const double ONE = (double)(1.0f + 1e-6f);

    for (int cm=0; cm<2; cm++)
    for (int dbm=0; dbm<3; dbm++) /* 0=double 20*log10, 1=20.0f*log10f, 2=vDSP_vdbcon */
    for (int invm=0; invm<2; invm++) { /* 0=1.0f/sf, 1=(float)(1.0/sf_d) */
        vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c[cm], 3, 2);
        float D = 0.0f;
        size_t diffs = 0, bad_blks = 0;
        for (int b=0; b<nblk; b++) {
            size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
            float bpL[512], bpR[512];
            const float *ins[2]={xL+pos,xR+pos}; float *outs[2]={bpL,bpR};
            vDSP_biquadm(det,ins,1,outs,1,n);
            float eL,eR,bL,bR; vDSP_svesq(xL+pos,1,&eL,n); vDSP_svesq(xR+pos,1,&eR,n); vDSP_svesq(bpL,1,&bL,n); vDSP_svesq(bpR,1,&bR,n);
            float rf=sqrtf((eL+eR)/(float)(2*n)), rb=sqrtf((bL+bR)/(float)(2*n));
            float d = 0, one = 1.0f;
            if (dbm==0) d = (float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
            else if (dbm==1) d = 20.0f*log10f(rb/(rf+1e-6f)+1e-6f);
            else { float rat=rb/(rf+1e-6f)+1e-6f; vDSP_vdbcon(&rat,1,&one,&d,1,1,1); }
            float r = expf(-(float)n/4800.0f);
            D = fmaf(1.0f-r, d - D, D);
            float s_db = 0.5f*(D+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
            double sf_d = pow(10.0, (double)s_db/20.0) * ONE;
            float sf = (float)sf_d;
            float inv_sf = (invm==0) ? (1.0f/sf) : (float)(1.0/sf_d);
            float wL[512], wR[512];
            for(size_t i=0;i<n;i++){float uL=xL[pos+i]*sf;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=xR[pos+i]*sf;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; wL[i]=uL; wR[i]=uR;}
            vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
            int bd=0;
            for(size_t i=0;i<n;i++){
                if(f2u(wL[i]*inv_sf)!=f2u(ref[(pos+i)*2])){diffs++;bd=1;}
                if(f2u(wR[i]*inv_sf)!=f2u(ref[(pos+i)*2+1])){diffs++;bd=1;}
            }
            bad_blks += bd;
        }
        vDSP_biquadm_DestroySetup(det);
        printf("cm=%d dbm=%d invm=%d -> diffs=%6zu  bad_blks=%3zu\n", cm, dbm, invm, diffs, bad_blks);
    }
    return 0;
}
