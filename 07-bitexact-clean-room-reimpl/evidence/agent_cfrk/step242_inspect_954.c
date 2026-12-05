#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static float *load_f32(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = (float *)malloc((size_t)sz); fread(p, 1, (size_t)sz, f); fclose(f); *out_n = (size_t)sz / 4; return p;
}
int main(void) {
    size_t n4=0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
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
    float D = 0.0f;
    for (int b=0; b<nblk; b++) {
        size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
        float bpL[512], bpR[512]; const float *ins[2]={hL+pos,hR+pos}; float *outs[2]={bpL,bpR};
        vDSP_biquadm(det,ins,1,outs,1,n);
        float eL,eR,bL,bR; vDSP_svesq(hL+pos,1,&eL,n); vDSP_svesq(hR+pos,1,&eR,n); vDSP_svesq(bpL,1,&bL,n); vDSP_svesq(bpR,1,&bR,n);
        float rf=sqrtf((eL+eR)/(float)(2*n)), rb=sqrtf((bL+bR)/(float)(2*n));
        float d = 20.0f*log10f(rb/(rf+1e-6f)+1e-6f);
        float r = expf(-(float)n/4800.0f);
        D = fmaf(1.0f-r, d - D, D);
        if ((b>=299 && b<=304) || (b>=950 && b<=956) || (b>=1062 && b<=1067)) {
            printf("blk=%4d rf=%.6e rb=%.6e rat=%.6e d=%10.5f D=%10.5f\n", b, rf, rb, rb/(rf+1e-6f), d, D);
        }
    }
    return 0;
}
