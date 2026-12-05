#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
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
    FILE *f1 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_10k_bs1.f32", "rb");
    FILE *f4 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_10k_bs4.f32", "rb");
    FILE *f5 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_10k_bs512.f32", "rb");
    float o1[512], o4[512], o5[512];
    fread(o1, 4, 512, f1); fread(o4, 4, 512, f4); fread(o5, 4, 512, f5);
    fclose(f1); fclose(f4); fclose(f5);
    float x[512], hf[49], he[25], ho[24], he2[25], ho2[24];
    for (int i=0;i<512;i++) x[i] = 0.25f * sinf(2.0f*(float)M_PI*10000.0f*i/48000.0f);
    for (int k=0;k<49;k++) hf[k] = (float)OS1_HALF[abs(k-24)];
    for (int j=0;j<25;j++) { he[j]=hf[2*j]; he2[j]=2.0f*hf[2*j]; }
    for (int j=0;j<24;j++) { ho[j]=hf[2*j+1]; ho2[j]=2.0f*hf[2*j+1]; }
    float sf = 1.0f+1e-6f, inv_sf = 1.0f/sf;
    float pad1[512+24]={0}, ze[512], zo[512], pade[512+24]={0}, pado[512+24]={0}, ye[512], yo[512], y[512];
    for (int i=0;i<512;i++) pad1[24+i] = x[i]*sf;
    vDSP_conv(pad1, 1, he2+24, -1, ze, 1, 512, 25);
    vDSP_conv(pad1+1, 1, ho2+23, -1, zo, 1, 512, 24);
    memcpy(pade+24, ze, 512*4); memcpy(pado+24, zo, 512*4);
    vDSP_conv(pade, 1, he+24, -1, ye, 1, 512, 25);
    vDSP_conv(pado, 1, ho+23, -1, yo, 1, 512, 24);
    for (int i=0;i<512;i++) y[i] = (ye[i]+yo[i])*inv_sf;
    for (int i=48;i<56;i++) printf("i=%d: o5=%.9f(%08x) y=%.9f(%08x) diff=%+.2e\n", i, o5[i], f2u(o5[i]), y[i], f2u(y[i]), y[i]-o5[i]);
    /* Check y[48] and y[60]! */
    printf("i=48: o5=%08x y=%08x | i=60: o5=%08x y=%08x\n", f2u(o5[48]), f2u(y[48]), f2u(o5[60]), f2u(y[60]));
    /* WAIT A SECOND! Check if o4!=o1 at i%4==2 == 0 happens in vDSP_conv! */
    /* Run bs=1 and bs=4 with P=25+25 [ho,0] and print per i%4 counts! */
    float ho25[25]={0}, ho2_25[25]={0}, ho_l[25]={0};
    for (int j=0;j<24;j++) { ho25[j]=ho[j]; ho2_25[j]=ho2[j]; ho_l[j+1]=ho[j]; }
    float y1[512], y4[512];
    for (int bi=0;bi<2;bi++) {
        int bs = bi ? 4 : 1;
        float h1[24]={0}, heh[24]={0}, hoh[24]={0};
        for (int pos=0;pos<512;pos+=bs) {
            float p1[28]={0}, pe[28]={0}, po[28]={0}, zze[4], zzo[4], yye[4], yyo[4];
            memcpy(p1, h1, 24*4); for(int i=0;i<bs;i++) p1[24+i]=x[pos+i]*sf; memcpy(h1, p1+bs, 24*4);
            vDSP_conv(p1, 1, he2+24, -1, zze, 1, bs, 25);
            vDSP_conv(p1, 1, ho2_25+24, -1, zzo, 1, bs, 25);
            memcpy(pe, heh, 24*4); memcpy(pe+24, zze, bs*4); memcpy(heh, pe+bs, 24*4);
            memcpy(po, hoh, 24*4); memcpy(po+24, zzo, bs*4); memcpy(hoh, po+bs, 24*4);
            vDSP_conv(pe, 1, he+24, -1, yye, 1, bs, 25);
            vDSP_conv(po, 1, ho_l+24, -1, yyo, 1, bs, 25);
            for (int i=0;i<bs;i++) (bi?y4:y1)[pos+i] = (yye[i]+yyo[i])*inv_sf;
        }
    }
    printf("P=25+25 per i%%4 counts (4!=1): ");
    for (int r=0;r<4;r++) {
        int c=0; for(int i=48;i<512;i++) if(i%4==r && f2u(y4[i])!=f2u(y1[i])) c++;
        printf("r%d:%d ", r, c);
    }
    printf("\n");
    return 0;
}
