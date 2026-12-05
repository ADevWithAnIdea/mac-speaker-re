#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
int main(void) {
    double pre[5]  = {0.3875953283, -0.1705660669, 0.1046859472, -0.6094387170, -0.0688460765};
    double post[5] = {2.5800104526, -1.5723582612, -0.1776235975, -0.4400622442, 0.2700908381};
    double p2[10], b2[10]; for(int i=0;i<5;i++){p2[i]=p2[5+i]=pre[i]; b2[i]=b2[5+i]=post[i];}
    vDSP_biquadm_Setup sp=vDSP_biquadm_CreateSetup(p2,1,2), sb=vDSP_biquadm_CreateSetup(b2,1,2);
    float xL[64]={0}, xR[64]={0}; xL[0]=0.5f; xR[0]=0.3f;
    float oL1[64], oR1[64], oL2[64], oR2[64], oL64[64], oR64[64], mL[64], mR[64];
    for(int p=0;p<64;p++){
        const float *i1[2]={xL+p,xR+p}; float *o1[2]={mL+p,mR+p}; vDSP_biquadm(sp,i1,1,o1,1,1);
        const float *i2[2]={mL+p,mR+p}; float *o2[2]={oL1+p,oR1+p}; vDSP_biquadm(sb,i2,1,o2,1,1);
    }
    vDSP_biquadm_ResetState(sp); vDSP_biquadm_ResetState(sb);
    for(int p=0;p<64;p+=2){
        const float *i1[2]={xL+p,xR+p}; float *o1[2]={mL+p,mR+p}; vDSP_biquadm(sp,i1,1,o1,1,2);
        const float *i2[2]={mL+p,mR+p}; float *o2[2]={oL2+p,oR2+p}; vDSP_biquadm(sb,i2,1,o2,1,2);
    }
    vDSP_biquadm_ResetState(sp); vDSP_biquadm_ResetState(sb);
    {
        const float *i1[2]={xL,xR}; float *o1[2]={mL,mR}; vDSP_biquadm(sp,i1,1,o1,1,64);
        const float *i2[2]={mL,mR}; float *o2[2]={oL64,oR64}; vDSP_biquadm(sb,i2,1,o2,1,64);
    }
    int d164=0, d264=0, first=-1;
    for(int i=0;i<64;i++){
        if(f2u(oL1[i])!=f2u(oL64[i])){d164++; if(first<0)first=2*i;}
        if(f2u(oR1[i])!=f2u(oR64[i])){d164++; if(first<0)first=2*i+1;}
        if(f2u(oL2[i])!=f2u(oL64[i])) d264++;
        if(f2u(oR2[i])!=f2u(oR64[i])) d264++;
    }
    printf("vDSP_biquadm(1,2): bs1 vs 64 diffs=%d (first=%d), bs2 vs 64 diffs=%d\n", d164, first, d264);
    /* Also check vDSP_biquadm(1, 2) with pre+post in ONE 2-section setup? Wait: waveshaper is in between! */
    /* Wait: check vDSP_biquadm(1, 1) (1 channel!) bs1 vs bs2 vs bs64! */
    vDSP_biquadm_Setup sp1=vDSP_biquadm_CreateSetup(pre,1,1), sb1=vDSP_biquadm_CreateSetup(post,1,1);
    for(int p=0;p<64;p++){
        const float *i1[1]={xL+p}; float *o1[1]={mL+p}; vDSP_biquadm(sp1,i1,1,o1,1,1);
        const float *i2[1]={mL+p}; float *o2[1]={oL1+p}; vDSP_biquadm(sb1,i2,1,o2,1,1);
    }
    vDSP_biquadm_ResetState(sp1); vDSP_biquadm_ResetState(sb1);
    for(int p=0;p<64;p+=2){
        const float *i1[1]={xL+p}; float *o1[1]={mL+p}; vDSP_biquadm(sp1,i1,1,o1,1,2);
        const float *i2[1]={mL+p}; float *o2[1]={oL2+p}; vDSP_biquadm(sb1,i2,1,o2,1,2);
    }
    vDSP_biquadm_ResetState(sp1); vDSP_biquadm_ResetState(sb1);
    {
        const float *i1[1]={xL}; float *o1[1]={mL}; vDSP_biquadm(sp1,i1,1,o1,1,64);
        const float *i2[1]={mL}; float *o2[1]={oL64}; vDSP_biquadm(sb1,i2,1,o2,1,64);
    }
    d164=0; d264=0;
    for(int i=0;i<64;i++){ if(f2u(oL1[i])!=f2u(oL64[i]))d164++; if(f2u(oL2[i])!=f2u(oL64[i]))d264++; }
    printf("vDSP_biquadm(1,1): bs1 vs 64 diffs=%d, bs2 vs 64 diffs=%d\n", d164, d264);
    return 0;
}
