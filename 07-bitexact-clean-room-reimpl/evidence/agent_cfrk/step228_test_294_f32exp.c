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
    double det_c[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        double K=tan(M_PI*fcs[s]/48000.0), K2=K*K, c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        for(int ch=0;ch<2;ch++){det_c[s*10+ch*5]=b0;det_c[s*10+ch*5+1]=b1;det_c[s*10+ch*5+2]=b0;det_c[s*10+ch*5+3]=a1;det_c[s*10+ch*5+4]=a2;}
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float *bpL=malloc(nf*4), *bpR=malloc(nf*4);
    for(size_t pos=0;pos<nf;pos+=512){size_t n=(nf-pos<512)?(nf-pos):512; const float *ins[2]={xL+pos,xR+pos}; float *outs[2]={bpL+pos,bpR+pos}; vDSP_biquadm(det,ins,1,outs,1,n);}
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    uint32_t sf_or_list[512]; int nt=0; float Df0=0;
    for(int b=0;b<nblk;b++){
        size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
        float eL,eR,bL,bR; vDSP_svesq(xL+pos,1,&eL,n); vDSP_svesq(xR+pos,1,&eR,n); vDSP_svesq(bpL+pos,1,&bL,n); vDSP_svesq(bpR+pos,1,&bR,n);
        float rf=sqrtf((eL+eR)/(float)(2*n)), rb=sqrtf((bL+bR)/(float)(2*n));
        float d_f=(float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
        float r=expf(-(float)n/4800.0f); Df0=fmaf(1.0f-r,d_f-Df0,Df0);
        float s_db=0.5f*(Df0+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf0=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
        uint32_t hit=0; int cnt=0;
        for(int du=-16;du<=16;du++){
            float sf=u2f(f2u(sf0)+(uint32_t)du), inv_sf=1.0f/sf, wL[512], wR[512];
            for(size_t i=0;i<n;i++){float uL=xL[pos+i]*sf;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=xR[pos+i]*sf;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; wL[i]=uL; wR[i]=uR;}
            vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
            int bd=0; for(size_t i=0;i<n;i++) if(f2u(wL[i]*inv_sf)!=f2u(ref[(pos+i)*2])||f2u(wR[i]*inv_sf)!=f2u(ref[(pos+i)*2+1])){bd=1;break;}
            if(!bd){if(!cnt)hit=f2u(sf); cnt++;}
        }
        if(cnt==1 && hit>0x3f0ff5a3u && hit<0x3f800008u) sf_or_list[nt++]=hit;
    }

    const char *names[] = {
        "0:  pow(10, (double)(s_db/20.0f)) * (double)(1+1e-6f)",
        "1:  pow(10, (double)(s_db*0.05f)) * (double)(1+1e-6f)",
        "2:  (double)powf(10.0f, s_db/20.0f) * (double)(1+1e-6f)",
        "3:  (double)powf(10.0f, s_db*0.05f) * (double)(1+1e-6f)",
        "4:  (double)__exp10f(s_db/20.0f) * (double)(1+1e-6f)",
        "5:  (double)__exp10f(s_db*0.05f) * (double)(1+1e-6f)",
        "6:  (double)expf(s_db*0.11512925465f) * (double)(1+1e-6f)",
        "7:  pow(10, (double)((D+40.0f)*0.5f - 5.0f)/20.0) * (double)(1+1e-6f)",
        "8:  pow(10, (double)((D+40.0f)*0.025f - 0.25f)) * (double)(1+1e-6f)",
        "9:  pow(10, (double)(0.025f*(D+30.0f))) * (double)(1+1e-6f)",
        "10: pow(10, (double)((D+40.0f)*0.1f * 5.0f - 5.0f)/20.0) * (double)(1+1e-6f)",
        "11: pow(10, (double)((D+40.0f)/10.0f * 5.0f - 5.0f)/20.0) * (double)(1+1e-6f)",
        "12: pow(10, (double)((D+40.0f)/10.0f * 5.0f - 5.0f)/20.0f) * (double)(1+1e-6f)",
        "13: pow(10, (double)(fmaf((D+40.0f)*0.1f, 5.0f, -5.0f))/20.0) * (double)(1+1e-6f)",
        "14: pow(10, (double)(fmaf(D+40.0f, 0.5f, -5.0f))/20.0) * (double)(1+1e-6f)",
        "15: exp((double)(s_db * 0.11512925465f)) * (double)(1+1e-6f)",
        "16: (double)exp2f(s_db * 0.16609640474f) * (double)(1+1e-6f)",
        "17: exp2((double)(s_db * 0.16609640474f)) * (double)(1+1e-6f)",
        "18: pow(10, (double)((D-(-40.0f))*0.5f + (-5.0f))/20.0f) * (double)(1+1e-6f)",
        "19: pow(10, (double)fmaf(D, 0.025f, 0.75f)) * (double)(1+1e-6f)",
        "20: (double)powf(10.0f, (D+40.0f)*0.1f*0.25f - 0.25f) * (double)(1+1e-6f)",
        "21: pow(10, (double)(s_db/20.0f)) * (1.0 + 1e-6)",
    };
    const double ONE = (double)(1.0f + 1e-6f);
    for (int m=0; m<22; m++) {
        int hits = 0;
        for (int i=0; i<nt; i++) {
            double D_req = 2.0*(20.0*log10((double)u2f(sf_or_list[i])/ONE)) - 30.0;
            float D0 = (float)D_req;
            int ok = 0;
            for (int d=-1; d<=1; d++) {
                float D = u2f(f2u(D0) + (uint32_t)d);
                float s_db = 0.5f*(D + 30.0f);
                float sf = 0;
                switch (m) {
                    case 0: sf = (float)(pow(10.0, (double)(s_db/20.0f)) * ONE); break;
                    case 1: sf = (float)(pow(10.0, (double)(s_db*0.05f)) * ONE); break;
                    case 2: sf = (float)((double)powf(10.0f, s_db/20.0f) * ONE); break;
                    case 3: sf = (float)((double)powf(10.0f, s_db*0.05f) * ONE); break;
                    case 4: sf = (float)((double)__exp10f(s_db/20.0f) * ONE); break;
                    case 5: sf = (float)((double)__exp10f(s_db*0.05f) * ONE); break;
                    case 6: sf = (float)((double)expf(s_db*0.11512925465f) * ONE); break;
                    case 7: sf = (float)(pow(10.0, (double)((D+40.0f)*0.5f - 5.0f)/20.0) * ONE); break;
                    case 8: sf = (float)(pow(10.0, (double)((D+40.0f)*0.025f - 0.25f)) * ONE); break;
                    case 9: sf = (float)(pow(10.0, (double)(0.025f*(D+30.0f))) * ONE); break;
                    case 10: sf = (float)(pow(10.0, (double)((D+40.0f)*0.1f*5.0f - 5.0f)/20.0) * ONE); break;
                    case 11: sf = (float)(pow(10.0, (double)((D+40.0f)/10.0f*5.0f - 5.0f)/20.0) * ONE); break;
                    case 12: sf = (float)(pow(10.0, (double)(((D+40.0f)/10.0f*5.0f - 5.0f)/20.0f)) * ONE); break;
                    case 13: sf = (float)(pow(10.0, (double)(fmaf((D+40.0f)*0.1f, 5.0f, -5.0f))/20.0) * ONE); break;
                    case 14: sf = (float)(pow(10.0, (double)(fmaf(D+40.0f, 0.5f, -5.0f))/20.0) * ONE); break;
                    case 15: sf = (float)(exp((double)(s_db*0.11512925465f)) * ONE); break;
                    case 16: sf = (float)((double)exp2f(s_db*0.16609640474f) * ONE); break;
                    case 17: sf = (float)(exp2((double)(s_db*0.16609640474f)) * ONE); break;
                    case 18: sf = (float)(pow(10.0, (double)(((D+40.0f)*0.5f - 5.0f)/20.0f)) * ONE); break;
                    case 19: sf = (float)(pow(10.0, (double)fmaf(D, 0.025f, 0.75f)) * ONE); break;
                    case 20: sf = (float)((double)powf(10.0f, (D+40.0f)*0.1f*0.25f - 0.25f) * ONE); break;
                    case 21: sf = (float)(pow(10.0, (double)(s_db/20.0f)) * (1.0 + 1e-6)); break;
                }
                if (f2u(sf) == sf_or_list[i]) { ok = 1; break; }
            }
            if (ok) hits++;
        }
        printf("m=%2d: %3d/%3d | %s\n", m, hits, nt, names[m]);
    }
    return 0;
}
