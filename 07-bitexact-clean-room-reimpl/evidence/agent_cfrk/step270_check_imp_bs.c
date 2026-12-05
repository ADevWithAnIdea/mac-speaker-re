#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
};
int main(void) {
    float hf[49], he[25], ho[24], he2[25], ho2[24];
    for(int k=0;k<49;k++) hf[k]=(float)OS1_HALF[abs(k-24)];
    for(int j=0;j<25;j++){he[j]=hf[2*j]; he2[j]=2.0f*hf[2*j];}
    for(int j=0;j<24;j++){ho[j]=hf[2*j+1]; ho2[j]=2.0f*hf[2*j+1];}
    float x[256]={0}; x[100]=1.0f;
    float y1[256]={0}, y256[256]={0};
    for (int mode=0; mode<2; mode++) {
        int bs = mode ? 256 : 1;
        float *y = mode ? y256 : y1;
        float h1[32]={0}, heh[32]={0}, hoh[32]={0};
        for (int pos=0; pos<256; pos+=bs) {
            float p1[300]={0}, pe[300]={0}, po[300]={0}, ze[256], zo[256], ye[256], yo[256];
            memcpy(p1,h1,24*4); memcpy(p1+24,x+pos,bs*4); memcpy(h1,p1+bs,24*4);
            vDSP_conv(p1, 1, he2+24, -1, ze, 1, bs, 25);
            vDSP_conv(p1+1, 1, ho2+23, -1, zo, 1, bs, 24);
            memcpy(pe,heh,24*4); memcpy(pe+24,ze,bs*4); memcpy(heh,pe+bs,24*4);
            memcpy(po,hoh,24*4); memcpy(po+24,zo,bs*4); memcpy(hoh,po+bs,24*4);
            vDSP_conv(pe, 1, he+24, -1, ye, 1, bs, 25);
            vDSP_conv(po, 1, ho+23, -1, yo, 1, bs, 24);
            for(int i=0;i<bs;i++) y[pos+i]=ye[i]+yo[i];
        }
    }
    int d=0; for(int i=0;i<256;i++) if(f2u(y1[i])!=f2u(y256[i])) d++;
    printf("vDSP_conv polyphase (Pe=25,Po=24) bs1 vs bs256 on impulse: diffs=%d/256\n", d);
    return 0;
}
