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
    float *ref = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/music_synth_v100_Poff/09_ControlFreak.f32", &nr);
    float *in4m = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/music_synth_v100_Poff/08_Tone3.f32", &n4);
    /* Check LF sat_only on music_synth (note: music_synth LF has lim active? No, check full LF via stage09_cfrk!) */
    /* Actually check blk 8 of system_sounds LF sat_only: compare PM_f32_fma + 20f*log10f vs Bilin_dbl + 20*log10 on blk 0..20 of LF! */
    size_t nf = 20 * 512;
    float *lL=malloc(nf*4), *lR=malloc(nf*4);
    for(size_t i=0;i<nf;i++){lL[i]=in4[4*i+0]; lR[i]=in4[4*i+1];}
    double c0[30], c1[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        double K=tan(M_PI*fcs[s]/48000.0), K2=K*K, c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        float w0=(float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0), sw=sinf(w0), sp=(float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
        float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
        float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
        for(int ch=0;ch<2;ch++){
            c0[s*10+ch*5]=b0;  c0[s*10+ch*5+1]=b1;  c0[s*10+ch*5+2]=b0;  c0[s*10+ch*5+3]=a1;  c0[s*10+ch*5+4]=a2;
            c1[s*10+ch*5]=b0f; c1[s*10+ch*5+1]=b1f; c1[s*10+ch*5+2]=b0f; c1[s*10+ch*5+3]=a1f; c1[s*10+ch*5+4]=a2f;
        }
    }
    vDSP_biquadm_Setup d0=vDSP_biquadm_CreateSetup(c0,3,2), d1=vDSP_biquadm_CreateSetup(c1,3,2);
    float D0=0, D1=0;
    const double ONE = (double)(1.0f+1e-6f);
    for(int b=0;b<15;b++){
        size_t pos=(size_t)b*512;
        float bpL0[512],bpR0[512],bpL1[512],bpR1[512];
        const float *ins[2]={lL+pos,lR+pos}; float *o0[2]={bpL0,bpR0}, *o1[2]={bpL1,bpR1};
        vDSP_biquadm(d0,ins,1,o0,1,512); vDSP_biquadm(d1,ins,1,o1,1,512);
        float eL,eR,bL0,bR0,bL1,bR1;
        vDSP_svesq(lL+pos,1,&eL,512); vDSP_svesq(lR+pos,1,&eR,512);
        vDSP_svesq(bpL0,1,&bL0,512); vDSP_svesq(bpR0,1,&bR0,512);
        vDSP_svesq(bpL1,1,&bL1,512); vDSP_svesq(bpR1,1,&bR1,512);
        float rf=sqrtf((eL+eR)/1024.0f), rb0=sqrtf((bL0+bR0)/1024.0f), rb1=sqrtf((bL1+bR1)/1024.0f);
        float db0=(float)(20.0*log10((double)rb0/((double)rf+1e-6)+1e-6));
        float db1=20.0f*log10f(rb1/(rf+1e-6f)+1e-6f);
        float r=expf(-512.0f/4800.0f);
        D0=fmaf(1.0f-r,db0-D0,D0); D1=fmaf(1.0f-r,db1-D1,D1);
        float s0=(float)(pow(10.0,fmax(-5.0,fmin(0.0,0.5*(D0+30.0)))/20.0)*ONE);
        float s1=(float)(pow(10.0,fmax(-5.0,fmin(0.0,0.5*(D1+30.0)))/20.0)*ONE);
        if (b>=4 && b<=12) printf("blk=%2d D0=%.7f D1=%.7f sf0=0x%08x sf1=0x%08x du=%+d\n", b, D0, D1, f2u(s0), f2u(s1), (int)f2u(s1)-(int)f2u(s0));
    }
    return 0;
}
