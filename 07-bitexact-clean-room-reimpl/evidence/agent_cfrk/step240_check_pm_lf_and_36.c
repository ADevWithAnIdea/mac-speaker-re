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
    size_t n4=0, nrh=0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *refH = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nrh);
    size_t nf = n4/4; int nblk = (int)((nf+511)/512);
    float *hL=malloc(nf*4), *hR=malloc(nf*4);
    for (size_t i=0;i<nf;i++){ hL[i]=in4[4*i+2]; hR[i]=in4[4*i+3]; }

    double det_c[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        float w0=(float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0), sw=sinf(w0);
        float sp=(float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
        float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
        float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
        for(int ch=0;ch<2;ch++){det_c[s*10+ch*5]=b0f;det_c[s*10+ch*5+1]=b1f;det_c[s*10+ch*5+2]=b0f;det_c[s*10+ch*5+3]=a1f;det_c[s*10+ch*5+4]=a2f;}
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    const double ONE = (double)(1.0f + 1e-6f);

    float D = 0.0f;
    int d_miss = 0, sf_only_miss = 0, d_pos = 0, d_neg = 0;
    for (int b=0; b<nblk; b++) {
        size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
        float bpL[512], bpR[512]; const float *ins[2]={hL+pos,hR+pos}; float *outs[2]={bpL,bpR};
        vDSP_biquadm(det,ins,1,outs,1,n);
        float eL,eR,bL,bR; vDSP_svesq(hL+pos,1,&eL,n); vDSP_svesq(hR+pos,1,&eR,n); vDSP_svesq(bpL,1,&bL,n); vDSP_svesq(bpR,1,&bR,n);
        float rf=sqrtf((eL+eR)/(float)(2*n)), rb=sqrtf((bL+bR)/(float)(2*n));
        float d = 20.0f*log10f(rb/(rf+1e-6f)+1e-6f);
        float r = expf(-(float)n/4800.0f);
        D = fmaf(1.0f-r, d - D, D);
        float s_db = 0.5f*(D+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf = (float)(pow(10.0, (double)s_db/20.0)*ONE), inv_sf = 1.0f/sf;
        float wL[512], wR[512];
        for(size_t i=0;i<n;i++){float uL=hL[pos+i]*sf;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=hR[pos+i]*sf;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; wL[i]=uL; wR[i]=uR;}
        vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
        int bd=0;
        for(size_t i=0;i<n;i++) if(f2u(wL[i]*inv_sf)!=f2u(refH[(pos+i)*2])||f2u(wR[i]*inv_sf)!=f2u(refH[(pos+i)*2+1])){bd=1;break;}
        if (bd) {
            uint32_t hit=0;
            for(int du=-16;du<=16;du++){
                float s=u2f(f2u(sf)+(uint32_t)du), is=1.0f/s;
                for(size_t i=0;i<n;i++){float uL=hL[pos+i]*s;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=hR[pos+i]*s;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; wL[i]=uL; wR[i]=uR;}
                vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
                int bd2=0; for(size_t i=0;i<n;i++) if(f2u(wL[i]*is)!=f2u(refH[(pos+i)*2])||f2u(wR[i]*is)!=f2u(refH[(pos+i)*2+1])){bd2=1;break;}
                if(!bd2){hit=f2u(s);break;}
            }
            double D_req = 2.0*(20.0*log10((double)u2f(hit)/ONE))-30.0;
            double dD_ulp = (D - D_req) / fabs((double)u2f(f2u(D)+1) - (double)D);
            if (fabs(dD_ulp) > 0.5) {
                d_miss++; if(dD_ulp>0)d_pos++; else d_neg++;
                if (d_miss <= 20) printf("D-MISS #%2d blk=%4d du_sf=%+d D=%.7f D_req=%.7f dD=%+.2f ULP_D d=%.5f\n",
                                         d_miss, b, (int)f2u(sf)-(int)hit, D, D_req, dD_ulp, d);
            } else {
                sf_only_miss++;
            }
        }
    }
    printf("Summary: D-misses=%d (+:%d -:%d), sf-only misses=%d\n", d_miss, d_pos, d_neg, sf_only_miss);
    return 0;
}
