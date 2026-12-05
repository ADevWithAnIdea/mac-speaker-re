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

    /* Build float32 symmetric hf[49] from OS1_HALF (with exact edge h[0]=h[48]=sqrt(imp0[0]/2) and h[8]=h[16]=0!) */
    float hf[49], hf_rev[49];
    double hd[49];
    for (int k=0;k<49;k++) {
        int d = abs(k - 24);
        double v = OS1_HALF[d];
        if (d == 24) v = sqrt((double)imp0[0] * 0.5);
        hd[k] = v; hf[k] = (float)v;
    }
    for (int k=0;k<49;k++) hf_rev[k] = hf[48-k];

    /* Check imp0[0..48] with fixed z[200] buffer! */
    float z[200] = {0};
    for (int k=0;k<49;k++) z[48+k] = 2.0f * hf[k];
    for (int mode = 0; mode < 7; mode++) {
        float out[49];
        for (int m=0;m<49;m++) {
            float a = 0.0f;
            if (mode == 0) { for (int k=0;k<49;k++) a += hf[k]*z[48+2*m-k]; }
            else if (mode == 1) { for (int k=0;k<49;k++) a = fmaf(hf[k], z[48+2*m-k], a); }
            else if (mode == 2) { vDSP_dotpr(z+2*m, 1, hf_rev, 1, &a, 49); }
            else if (mode == 3) {
                /* polyphase dotpr (even 25 + odd 24) */
                float ze[25], zo[24], he[25], ho[24], se=0, so=0;
                for (int j=0;j<25;j++) { ze[j]=z[48+2*m-2*j]; he[j]=hf[2*j]; }
                for (int j=0;j<24;j++) { zo[j]=z[48+2*m-(2*j+1)]; ho[j]=hf[2*j+1]; }
                vDSP_dotpr(ze,1,he,1,&se,25); vDSP_dotpr(zo,1,ho,1,&so,24);
                a = se + so;
            } else if (mode == 4) {
                /* polyphase dotpr REVERSED (oldest-to-newest) */
                float ze[25], zo[24], he[25], ho[24], se=0, so=0;
                for (int j=0;j<25;j++) { ze[j]=z[2*m+2*j]; he[j]=hf[48-2*j]; }
                for (int j=0;j<24;j++) { zo[j]=z[2*m+2*j+1]; ho[j]=hf[47-2*j]; }
                vDSP_dotpr(ze,1,he,1,&se,25); vDSP_dotpr(zo,1,ho,1,&so,24);
                a = se + so;
            } else if (mode == 5) {
                /* strided vDSP_dotpr with stride 2! */
                float se=0, so=0;
                vDSP_dotpr(z+2*m, 2, hf_rev, 2, &se, 25);
                vDSP_dotpr(z+2*m+1, 2, hf_rev+1, 2, &so, 24);
                a = se + so;
            } else {
                /* double */
                double da = 0;
                for (int k=0;k<49;k++) da += hd[k] * (2.0 * hd[2*m - k >= 0 && 2*m - k < 49 ? 2*m - k : 0] * (2*m - k >= 0 && 2*m - k < 49));
                a = (float)da;
            }
            out[m] = a;
        }
        int ex = 0; float maxe = 0;
        for (int m=0;m<49;m++) {
            if (f2u(out[m])==f2u(imp0[m])) ex++;
            float e = fabsf(out[m]-imp0[m]); if (e>maxe) maxe=e;
        }
        printf("imp0 mode=%d: exact=%2d/49 max_err=%.3e | [23]=%08x [25]=%08x (or 3e7fbfab/3e7fbfa8)\n",
               mode, ex, maxe, f2u(out[23]), f2u(out[25]));
    }

    /* Now test modes 0..6 on FULL system_sounds HF sat_only os=1 de=0! */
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
    float he_rev[25], ho_rev[24], he2_rev[25], ho2_rev[24];
    for (int j=0;j<25;j++) { he_rev[j]=hf[48-2*j]; he2_rev[j]=2.0f*hf[48-2*j]; }
    for (int j=0;j<24;j++) { ho_rev[j]=hf[47-2*j]; ho2_rev[j]=2.0f*hf[47-2*j]; }

    for (int mode = 0; mode < 5; mode++) {
        /* 0=double vDSP_convD, 1=f32 vDSP_dotpr(49), 2=f32 polyphase dotpr(25+24), 3=f32 vDSP_conv(49), 4=f32 polyphase dotpr on 1x input (no zero-stuff!) */
        vDSP_biquadm_ResetState(det);
        float Df=0.0f;
        double up_hd[2][48]={{0}}, dn_hd[2][48]={{0}};
        float  up_hf[2][48]={{0}}, dn_hf[2][48]={{0}};
        float  up_1x[2][24]={{0}};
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
                if (mode == 0) {
                    double oin[1024+48], omid[1024+48], oout[1024]; float ws[1024];
                    memcpy(oin, up_hd[c], 48*8);
                    for (size_t i=0;i<n;i++) { oin[48+2*i]=2.0*(double)x[i]; oin[48+2*i+1]=0.0; }
                    memcpy(up_hd[c], oin+2*n, 48*8);
                    memcpy(omid, dn_hd[c], 48*8);
                    vDSP_convD(oin,1,hd+48,-1,omid+48,1,2*n,49);
                    for (size_t i=0;i<2*n;i++) {
                        float u0=(float)omid[48+i]; if(u0>sat_clamp)u0=sat_clamp; else if(u0<-sat_clamp)u0=-sat_clamp;
                        ws[i]=u0;
                    }
                    vDSP_vpoly(sat_poly,1,ws,1,ws,1,2*n,3);
                    for (size_t i=0;i<2*n;i++) omid[48+i]=(double)ws[i];
                    memcpy(dn_hd[c], omid+2*n, 48*8);
                    vDSP_convD(omid,1,hd+48,-1,oout,1,2*n,49);
                    for (size_t i=0;i<n;i++) x[i]=(scnt+i<24)?0.0f:(float)oout[2*i];
                } else if (mode == 4) {
                    /* Polyphase 1x -> 2x using 25-tap even + 24-tap odd dotpr on 1x buffer, then 49-tap dotpr downsample! */
                    float x1[512+24], omid[1024+48], ws[1024];
                    memcpy(x1, up_1x[c], 24*4); memcpy(x1+24, x, n*4); memcpy(up_1x[c], x1+n, 24*4);
                    memcpy(omid, dn_hf[c], 48*4);
                    for (size_t i=0;i<n;i++) {
                        float ze=0, zo=0;
                        vDSP_dotpr(x1+i, 1, he2_rev, 1, &ze, 25);
                        vDSP_dotpr(x1+i+1, 1, ho2_rev, 1, &zo, 24);
                        if (ze>sat_clamp) ze=sat_clamp; else if (ze<-sat_clamp) ze=-sat_clamp;
                        if (zo>sat_clamp) zo=sat_clamp; else if (zo<-sat_clamp) zo=-sat_clamp;
                        ws[2*i]=ze; ws[2*i+1]=zo;
                    }
                    vDSP_vpoly(sat_poly,1,ws,1,ws,1,2*n,3);
                    memcpy(omid+48, ws, 2*n*4); memcpy(dn_hf[c], omid+2*n, 48*4);
                    for (size_t i=0;i<n;i++) {
                        float se=0, so=0;
                        vDSP_dotpr(omid+2*i, 2, he_rev, 1, &se, 25);
                        vDSP_dotpr(omid+2*i+1, 2, ho_rev, 1, &so, 24);
                        x[i] = (scnt+i<24) ? 0.0f : (se + so);
                    }
                } else {
                    float oin[1024+48], omid[1024+48], ws[1024], oout[1024];
                    memcpy(oin, up_hf[c], 48*4);
                    for (size_t i=0;i<n;i++) { oin[48+2*i]=2.0f*x[i]; oin[48+2*i+1]=0.0f; }
                    memcpy(up_hf[c], oin+2*n, 48*4);
                    memcpy(omid, dn_hf[c], 48*4);
                    if (mode == 3) {
                        vDSP_conv(oin, 1, hf+48, -1, ws, 1, 2*n, 49);
                    } else {
                        for (size_t i=0;i<2*n;i++) {
                            float a = 0;
                            if (mode == 1) vDSP_dotpr(oin+i, 1, hf_rev, 1, &a, 49);
                            else {
                                float se=0, so=0;
                                vDSP_dotpr(oin+i, 2, he_rev, 1, &se, 25);
                                vDSP_dotpr(oin+i+1, 2, ho_rev, 1, &so, 24);
                                a = se + so;
                            }
                            ws[i] = a;
                        }
                    }
                    for (size_t i=0;i<2*n;i++) { if(ws[i]>sat_clamp)ws[i]=sat_clamp; else if(ws[i]<-sat_clamp)ws[i]=-sat_clamp; }
                    vDSP_vpoly(sat_poly,1,ws,1,ws,1,2*n,3);
                    memcpy(omid+48, ws, 2*n*4); memcpy(dn_hf[c], omid+2*n, 48*4);
                    if (mode == 3) {
                        vDSP_conv(omid, 1, hf+48, -1, oout, 1, 2*n, 49);
                        for (size_t i=0;i<n;i++) x[i]=(scnt+i<24)?0.0f:oout[2*i];
                    } else {
                        for (size_t i=0;i<n;i++) {
                            float a = 0;
                            if (mode == 1) vDSP_dotpr(omid+2*i, 1, hf_rev, 1, &a, 49);
                            else {
                                float se=0, so=0;
                                vDSP_dotpr(omid+2*i, 2, he_rev, 1, &se, 25);
                                vDSP_dotpr(omid+2*i+1, 2, ho_rev, 1, &so, 24);
                                a = se + so;
                            }
                            x[i]=(scnt+i<24)?0.0f:a;
                        }
                    }
                }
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
        printf("FULL os=1 mode=%d: SNR=%.2f dB | max_abs=%.3e | diffs=%6d / %zu | max_ulp=%d\n",
               mode, 10.0*log10(ssig/(serr+1e-30)), maxe, diffs, nr, maxu);
    }
    return 0;
}
