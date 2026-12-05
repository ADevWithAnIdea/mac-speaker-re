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
static void make_coeffs(int mode, double out_c[30]) {
    const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        double b0,b1,b2,a1,a2;
        if (mode==0) {
            float w0=(float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0), sw=sinf(w0);
            float sp=(float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
            float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
            float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
            b0=b0f; b1=b1f; b2=b0f; a1=a1f; a2=a2f;
        } else if (mode==1) {
            float w0=2.0f*(float)M_PI*(float)fcs[s]/48000.0f, cw=cosf(w0), sw=sinf(w0);
            float sp=sinf((float)(2*ks[s]+1)*(float)M_PI/(2.0f*(float)ords[s]));
            float a2f=(1.0f-sp*sw)/(1.0f+sp*sw), a1f=-(1.0f+a2f)*cw;
            float b0f=ishps[s]?((1.0f-a1f+a2f)*0.25f):((1.0f+a1f+a2f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
            b0=b0f; b1=b1f; b2=b0f; a1=a1f; a2=a2f;
        } else if (mode==2) {
            double w0=2.0*M_PI*fcs[s]/48000.0, cw=cos(w0), sw=sin(w0);
            double sp=sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
            a2=(1.0-sp*sw)/(1.0+sp*sw); a1=-(1.0+a2)*cw;
            b0=ishps[s]?((1.0-a1+a2)*0.25):((1.0+a1+a2)*0.25); b1=ishps[s]?(-2.0*b0):(2.0*b0); b2=b0;
        } else if (mode==3) {
            float w0=2.0f*(float)M_PI*(float)fcs[s]/48000.0f, cw=cosf(w0), sw=sinf(w0);
            float sp=sinf((float)(2*ks[s]+1)*(float)M_PI/(2.0f*(float)ords[s]));
            float alp=sw*sp, a0=1.0f+alp;
            float b0f=(ishps[s]?(1.0f+cw):(1.0f-cw))*0.5f/a0;
            float b1f=(ishps[s]?-(1.0f+cw):(1.0f-cw))/a0;
            float a1f=-2.0f*cw/a0, a2f=(1.0f-alp)/a0;
            b0=b0f; b1=b1f; b2=b0f; a1=a1f; a2=a2f;
        } else if (mode==4) {
            float K=tanf((float)M_PI*(float)fcs[s]/48000.0f), K2=K*K;
            float c=2.0f*sinf((float)M_PI*(float)(2*ks[s]+1)/(2.0f*(float)ords[s]));
            float norm=1.0f/(1.0f+c*K+K2);
            float b0f=(ishps[s]?1.0f:K2)*norm, b1f=(ishps[s]?-2.0f:2.0f)*b0f;
            float a1f=2.0f*(K2-1.0f)*norm, a2f=(1.0f-c*K+K2)*norm;
            b0=b0f; b1=b1f; b2=b0f; a1=a1f; a2=a2f;
        } else if (mode==5) {
            double K=tan(M_PI*fcs[s]/48000.0), K2=K*K;
            double c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s]));
            double norm=1.0/(1.0+c*K+K2);
            b0=(ishps[s]?1.0:K2)*norm; b1=(ishps[s]?-2.0:2.0)*b0; b2=b0;
            a1=2.0*(K2-1.0)*norm; a2=(1.0-c*K+K2)*norm;
        } else {
            float w0=2.0f*(float)M_PI*(float)fcs[s]/48000.0f, cw=cosf(w0), sw=sinf(w0);
            float sp=sinf((float)(2*ks[s]+1)*(float)M_PI/(2.0f*(float)ords[s]));
            float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
            float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
            b0=b0f; b1=b1f; b2=b0f; a1=a1f; a2=a2f;
        }
        for(int ch=0;ch<2;ch++){
            out_c[s*10+ch*5+0]=b0; out_c[s*10+ch*5+1]=b1; out_c[s*10+ch*5+2]=b2;
            out_c[s*10+ch*5+3]=a1; out_c[s*10+ch*5+4]=a2;
        }
    }
}
int main(void) {
    size_t n4=0, nrh=0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *refH = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nrh);
    size_t nf = n4/4; int nblk = (int)((nf+511)/512);
    float *hL=malloc(nf*4), *hR=malloc(nf*4);
    for (size_t i=0;i<nf;i++){ hL[i]=in4[4*i+2]; hR[i]=in4[4*i+3]; }
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    const double ONE = (double)(1.0f + 1e-6f);
    const char *cm_names[] = {"PM_f32_fma", "PM_f32_nofma", "PM_double", "RBJ_f32", "Bilin_f32", "Bilin_dbl", "PM_f32_w0f"};
    const char *db_names[] = {"20*log10(d)", "20f*log10f(f)", "20f*log10f+nofma", "10f*log10f(ms)"};
    for (int cm=0; cm<7; cm++) {
        double c30[30]; make_coeffs(cm, c30);
        for (int dbm=0; dbm<4; dbm++) {
            vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(c30, 3, 2);
            float D = 0.0f; size_t diffs = 0, bad_blks = 0;
            for (int b=0; b<nblk; b++) {
                size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
                float bpL[512], bpR[512]; const float *ins[2]={hL+pos,hR+pos}; float *outs[2]={bpL,bpR};
                vDSP_biquadm(det,ins,1,outs,1,n);
                float eL,eR,bL,bR; vDSP_svesq(hL+pos,1,&eL,n); vDSP_svesq(hR+pos,1,&eR,n); vDSP_svesq(bpL,1,&bL,n); vDSP_svesq(bpR,1,&bR,n);
                float msf=(eL+eR)/(float)(2*n), msb=(bL+bR)/(float)(2*n);
                float rf=sqrtf(msf), rb=sqrtf(msb);
                float d = 0;
                if (dbm==0) d = (float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
                else if (dbm==1 || dbm==2) d = 20.0f*log10f(rb/(rf+1e-6f)+1e-6f);
                else d = 10.0f*log10f(msb/(msf+1e-12f)+1e-12f);
                float r = expf(-(float)n/4800.0f), omr = 1.0f - r;
                if (dbm==2) D = D + omr*(d - D);
                else D = fmaf(omr, d - D, D);
                float s_db = 0.5f*(D+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
                float sf = (float)(pow(10.0, (double)s_db/20.0)*ONE), inv_sf = 1.0f/sf;
                float wL[512], wR[512];
                for(size_t i=0;i<n;i++){float uL=hL[pos+i]*sf;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=hR[pos+i]*sf;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; wL[i]=uL; wR[i]=uR;}
                vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
                int bd=0;
                for(size_t i=0;i<n;i++){
                    if(f2u(wL[i]*inv_sf)!=f2u(refH[(pos+i)*2])){diffs++;bd=1;}
                    if(f2u(wR[i]*inv_sf)!=f2u(refH[(pos+i)*2+1])){diffs++;bd=1;}
                }
                bad_blks += bd;
            }
            vDSP_biquadm_DestroySetup(det);
            if (bad_blks <= 75) printf("%-12s | %-20s -> diffs=%5zu  bad_blks=%3zu\n", cm_names[cm], db_names[dbm], diffs, bad_blks);
        }
    }
    return 0;
}
