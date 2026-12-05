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
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de12.f32", &nr);
    size_t nf = n4/4;
    float *hL=malloc(nf*4), *hR=malloc(nf*4);
    for (size_t i=0;i<nf;i++){ hL[i]=in4[4*i+2]; hR[i]=in4[4*i+3]; }

    /* Run block 0 ONLY (512 frames, where sf = 1+1e-6f is KNOWN EXACTLY!) with exact double 3pt -> vDSP_biquadm(1,2) */
    double pre[5]  = {0.3875953283, -0.1705660669, 0.1046859472, -0.6094387170, -0.0688460765};
    double post[5] = {2.5800104526, -1.5723582612, -0.1776235975, -0.4400622442, 0.2700908381};
    double p2[10], b2[10]; for(int i=0;i<5;i++){p2[i]=p2[5+i]=pre[i]; b2[i]=b2[5+i]=post[i];}
    vDSP_biquadm_Setup sp=vDSP_biquadm_CreateSetup(p2,1,2), sb=vDSP_biquadm_CreateSetup(b2,1,2);
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);

    /* Find first block with amplitude > 0.01 */
    float sf = u2f(0x3f800008u), inv_sf = 1.0f/sf;
    for (int b=0; b<200; b++) {
        size_t pos=(size_t)b*512;
        float bL[512], bR[512]; memcpy(bL,hL+pos,512*4); memcpy(bR,hR+pos,512*4);
        const float *i1[2]={bL,bR}; float *o1[2]={bL,bR}; vDSP_biquadm(sp,i1,1,o1,1,512);
        for(int i=0;i<512;i++){bL[i]*=sf; bR[i]*=sf;}
        vDSP_vpoly(sat_poly,1,bL,1,bL,1,512,3); vDSP_vpoly(sat_poly,1,bR,1,bR,1,512,3);
        for(int i=0;i<512;i++){bL[i]*=inv_sf; bR[i]*=inv_sf;}
        const float *i2[2]={bL,bR}; float *o2[2]={bL,bR}; vDSP_biquadm(sb,i2,1,o2,1,512);
        float pk=0, maxe=0;
        for(int i=0;i<512;i++){
            if(fabsf(hL[pos+i])>pk)pk=fabsf(hL[pos+i]);
            float e=fabsf(bL[i]-ref[(pos+i)*2]); if(e>maxe)maxe=e;
        }
        if (b==0 || (pk > 0.05f && b < 40)) {
            printf("blk=%3d pk=%.5f maxe=%.3e (rel=%.3e)\n", b, pk, maxe, maxe/(pk+1e-30f));
            if (pk > 0.05f && b < 15) {
                for(int i=0;i<10;i++) {
                    float rL=ref[(pos+i)*2];
                    printf("  i=%3d x=%+.6f y=%+.8f(0x%08x) ref=%+.8f(0x%08x) du=%+d diff=%+.3e\n",
                           i, hL[pos+i], bL[i], f2u(bL[i]), rL, f2u(rL), (int)f2u(bL[i])-(int)f2u(rL), bL[i]-rL);
                }
            }
        }
    }
    return 0;
}
