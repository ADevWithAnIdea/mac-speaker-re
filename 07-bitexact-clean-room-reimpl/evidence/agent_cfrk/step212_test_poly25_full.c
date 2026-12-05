#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
};

static float *load_f32(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = malloc((size_t)sz); fread(p, 1, (size_t)sz, f); fclose(f);
    *out_n = (size_t)sz / 4;
    return p;
}

int main(void) {
    size_t nf0, n4, nr;
    float *imp0 = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_imp_f0.f32", &nf0);
    float *in4  = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref  = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat1_de0.f32", &nr);
    size_t nf = n4 / 4;
    float *xL = malloc(nf*4), *xR = malloc(nf*4);
    for (size_t i=0;i<nf;i++) { xL[i]=in4[4*i+2]; xR[i]=in4[4*i+3]; }

    float hf[49], he[25], ho[25]={0}, he2[25], ho2[25]={0};
    for (int k=0;k<49;k++) {
        int d = abs(k-24);
        hf[k] = (d==24) ? (float)sqrt((double)imp0[0]*0.5) : (float)OS1_HALF[d];
    }
    for (int j=0;j<25;j++) { he[j]=hf[2*j]; he2[j]=2.0f*hf[2*j]; }
    for (int j=0;j<24;j++) { ho[j]=hf[2*j+1]; ho2[j]=2.0f*hf[2*j+1]; }

    /* Check imp0[0..48] with polyphase vDSP_conv (m=0: P=25+24, m=1: P=25+25 [ho,0], m=2: P=25+25 [0,ho]) at bs=512! */
    float ximp[512]={0}; ximp[100] = 1.0f;
    for (int m = 0; m < 3; m++) {
        float pad1[512+24]={0}, ze[512], zo[512], pade[512+24]={0}, pado[512+24]={0}, ye[512], yo[512], y[512];
        memcpy(pad1+24, ximp, 512*4);
        vDSP_conv(pad1, 1, he2+24, -1, ze, 1, 512, 25);
        if (m == 0) vDSP_conv(pad1+1, 1, ho2+23, -1, zo, 1, 512, 24);
        else if (m == 1) vDSP_conv(pad1, 1, ho2+24, -1, zo, 1, 512, 25);
        else {
            float ho2_l[25]={0}; for (int j=0;j<24;j++) ho2_l[j+1]=ho2[j];
            vDSP_conv(pad1, 1, ho2_l+24, -1, zo, 1, 512, 25);
        }
        memcpy(pade+24, ze, 512*4); memcpy(pado+24, zo, 512*4);
        vDSP_conv(pade, 1, he+24, -1, ye, 1, 512, 25);
        if (m == 0) vDSP_conv(pado, 1, ho+23, -1, yo, 1, 512, 24);
        else if (m == 1) {
            /* delay by 1: z_odd[n-1] -> pado-1! Wait: for m=1, ho2=[ho0..ho23, 0] puts zo[n] at n, so dn reads pado[24+i-1-j] = pado[23+i-j] -> ho=[0, ho0..ho23]! */
            float ho_l[25]={0}; for (int j=0;j<24;j++) ho_l[j+1]=ho[j];
            vDSP_conv(pado, 1, ho_l+24, -1, yo, 1, 512, 25);
        } else {
            /* m=2: ho2_l=[0, ho0..ho23] already delayed zo by 1 -> dn uses [ho0..ho23, 0]! */
            vDSP_conv(pado, 1, ho+24, -1, yo, 1, 512, 25);
        }
        vDSP_vadd(ye, 1, yo, 1, y, 1, 512);
        int ex = 0; float maxe = 0;
        for (int k=0;k<49;k++) {
            if (f2u(y[100+k])==f2u(imp0[k])) ex++;
            float e = fabsf(y[100+k]-imp0[k]); if (e>maxe) maxe=e;
        }
        printf("imp0 poly_conv m=%d: exact=%2d/49 max_err=%.3e | [23]=%08x [25]=%08x (or 3e7fbfab/3e7fbfa8)\n",
               m, ex, maxe, f2u(y[123]), f2u(y[125]));
    }

    /* Now test on FULL system_sounds HF sat_only os=1 de=0! */
    double det_c[30];
    const float PIf=3.14159265358979323846f; const double PId=3.14159265358979323846;
    const float fcs[3]={7000.0f,7000.0f,13000.0f}; const int ords[3]={4,4,2}, ks[3]={0,1,0}, ishps[3]={1,1,0};
    for (int s=0;s<3;s++) {
        float w0=2.0f*PIf*fcs[s]/48000.0f, cw=cosf(w0), sw=sinf(w0);
        float sp=(float)sin((2*ks[s]+1)*PId/(2.0*ords[s]));
        float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
        float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
        for (int ch=0;ch<2;ch++) { det_c[s*10+ch*5+0]=b0f; det_c[s*10+ch*5+1]=b1f; det_c[s*10+ch*5+2]=b0f; det_c[s*10+ch*5+3]=a1f; det_c[s*10+ch*5+4]=a2f; }
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);
    float ho_l[25]={0}, ho2_l[25]={0};
    for (int j=0;j<24;j++) { ho_l[j+1]=ho[j]; ho2_l[j+1]=ho2[j]; }

    for (int m = 0; m < 3; m++) {
        vDSP_biquadm_ResetState(det);
        float Df=0.0f;
        float h1[2][24]={{0}}, he_h[2][24]={{0}}, ho_h[2][24]={{0}};
        float inv_del[24]; for(int i=0;i<24;i++) inv_del[i]=1.0f; int ipos=0; size_t scnt=0;
        double ssig=0, serr=0, maxe=0; int diffs=0, maxu=0;
        for (size_t pos=0; pos<nf; pos+=512) {
            size_t n = (nf-pos<512)?(nf-pos):512;
            float bL[512], bR[512], dL[512], dR[512];
            for (size_t i=0;i<n;i++) { bL[i]=xL[pos+i]; bR[i]=xR[pos+i]; }
            const float *ins[2]={bL,bR}; float *outs[2]={dL,dR};
            vDSP_biquadm(det,ins,1,outs,1,n);
            float eL=0,eR=0,pL=0,pR=0;
            vDSP_svesq(bL,1,&eL,n); vDSP_svesq(bR,1,&eR,n);
            vDSP_svesq(dL,1,&pL,n); vDSP_svesq(dR,1,&pR,n);
            float rf=sqrtf((eL+eR)/(float)(2*n)), rb=sqrtf((pL+pR)/(float)(2*n));
            float d_f=(float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
            float r=expf(-(float)n/4800.0f); Df=fmaf(1.0f-r,d_f-Df,Df);
            float s_db=0.5f*(Df+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
            float sf=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
            float inv_sf = 1.0f / sf;
            for (size_t i=0;i<n;i++) { bL[i]*=sf; bR[i]*=sf; }
            float *chs[2]={bL,bR};
            for (int c=0;c<2;c++) {
                float *x = chs[c];
                float pad1[512+24], ze[512], zo[512], pade[512+24], pado[512+24], ye[512], yo[512];
                memcpy(pad1, h1[c], 24*4); memcpy(pad1+24, x, n*4); memcpy(h1[c], pad1+n, 24*4);
                vDSP_conv(pad1, 1, he2+24, -1, ze, 1, n, 25);
                if (m==0) vDSP_conv(pad1+1, 1, ho2+23, -1, zo, 1, n, 24);
                else if (m==1) vDSP_conv(pad1, 1, ho2+24, -1, zo, 1, n, 25);
                else vDSP_conv(pad1, 1, ho2_l+24, -1, zo, 1, n, 25);
                for (size_t i=0;i<n;i++) {
                    if(ze[i]>sat_clamp)ze[i]=sat_clamp; else if(ze[i]<-sat_clamp)ze[i]=-sat_clamp;
                    if(zo[i]>sat_clamp)zo[i]=sat_clamp; else if(zo[i]<-sat_clamp)zo[i]=-sat_clamp;
                }
                vDSP_vpoly(sat_poly,1,ze,1,ze,1,n,3);
                vDSP_vpoly(sat_poly,1,zo,1,zo,1,n,3);
                memcpy(pade, he_h[c], 24*4); memcpy(pade+24, ze, n*4); memcpy(he_h[c], pade+n, 24*4);
                memcpy(pado, ho_h[c], 24*4); memcpy(pado+24, zo, n*4); memcpy(ho_h[c], pado+n, 24*4);
                vDSP_conv(pade, 1, he+24, -1, ye, 1, n, 25);
                if (m==0) vDSP_conv(pado, 1, ho+23, -1, yo, 1, n, 24);
                else if (m==1) vDSP_conv(pado, 1, ho_l+24, -1, yo, 1, n, 25);
                else vDSP_conv(pado, 1, ho+24, -1, yo, 1, n, 25);
                vDSP_vadd(ye, 1, yo, 1, x, 1, n);
                for (size_t i=0;i<n;i++) if (scnt+i < 24) x[i] = 0.0f;
            }
            for (size_t i=0;i<n;i++) {
                float isf=inv_del[ipos]; inv_del[ipos]=inv_sf; if(++ipos==24) ipos=0;
                bL[i]*=isf; bR[i]*=isf;
                float got[2]={bL[i],bR[i]}, rr[2]={ref[2*(pos+i)],ref[2*(pos+i)+1]};
                for (int c=0;c<2;c++) {
                    double e=(double)got[c]-(double)rr[c];
                    ssig+=(double)rr[c]*rr[c]; serr+=e*e;
                    if(fabs(e)>maxe) maxe=fabs(e);
                    uint32_t ua=f2u(got[c]), ub=f2u(rr[c]);
                    if(ua!=ub) {
                        diffs++;
                        int32_t ia=(ua&0x80000000u)?-(int32_t)(ua&0x7fffffffu):(int32_t)ua;
                        int32_t ib=(ub&0x80000000u)?-(int32_t)(ub&0x7fffffffu):(int32_t)ub;
                        int uu=abs(ia-ib); if(uu>maxu)maxu=uu;
                    }
                }
            }
            scnt += n;
        }
        printf("FULL poly_conv m=%d: SNR=%.2f dB | max_abs=%.3e | diffs=%6d / %zu | max_ulp=%d\n",
               m, 10.0*log10(ssig/(serr+1e-30)), maxe, diffs, nr, maxu);
    }
    return 0;
}
