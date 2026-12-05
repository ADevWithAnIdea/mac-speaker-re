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
    /* Compare our ScalarBiquad vs vDSP_biquadm (with Tone3 peaking formula + variants) on ref_hf_sat0_de12.f32! */
    size_t n4=0, nr=0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de12.f32", &nr);
    if (!ref) { printf("ref_hf_sat0_de12.f32 not found\n"); return 1; }
    size_t nf = n4/4;
    float *hL=malloc(nf*4), *hR=malloc(nf*4);
    for (size_t i=0;i<nf;i++){ hL[i]=in4[4*i+2]; hR[i]=in4[4*i+3]; }

    /* Detector: PM_f32_fma + 20f*log10f */
    double det_c[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        float w0=(float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0), sw=sinf(w0), sp=(float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
        float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
        float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
        for(int ch=0;ch<2;ch++){det_c[s*10+ch*5]=b0f;det_c[s*10+ch*5+1]=b1f;det_c[s*10+ch*5+2]=b0f;det_c[s*10+ch*5+3]=a1f;det_c[s*10+ch*5+4]=a2f;}
    }

    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    const double ONE = (double)(1.0f + 1e-6f);

    /* Test 6 DeEsser coeff/engine modes on full system_sounds (1,226,268 samples):
     * 0: double 3pt -> vDSP_biquadm
     * 1: Tone3 (w0=dbl->f32, exp2f, f32 A/h, dbl solve/inv) -> vDSP_biquadm
     * 2: Tone3 (w0=f32, exp2f, f32 A/h, dbl solve/inv) -> vDSP_biquadm
     * 3: Tone3 (w0=dbl->f32, exp2f, f32 A/h, f32 inv) -> vDSP_biquadm
     * 4: double 3pt -> vDSP_biquadD (double biquad!)
     * 5: double 3pt -> ScalarBiquad (current)
     */
    for (int dm=0; dm<6; dm++) {
        double pre[5], post[5];
        if (dm==0 || dm==4 || dm==5) {
            double w0=2.0*PId*10000.0/48000.0, G=pow(10.0,12.0/20.0), sig=w0/2.0;
            double a1=-2.0*exp(-sig)*cos(sqrt(w0*w0-sig*sig)), a2=exp(-2.0*sig);
            double s32=sqrt(3.0)*0.5, r1=1+0.5*a1-0.5*a2, i1=s32*(a1+a2), r2=1-0.5*a1-0.5*a2, i2=s32*(a1-a2);
            double A1=r1*r1+i1*i1, A2=r2*r2+i2*i2, w1=PId/3.0, w2=2.0*PId/3.0;
            double d1=w0*w0-w1*w1, d2=w0*w0-w2*w2, n1=w0*w1*G, k1=w0*w1, n2=w0*w2*G, k2=w0*w2;
            double h1sq=(d1*d1+n1*n1)/(d1*d1+k1*k1), h2sq=(d2*d2+n2*n2)/(d2*d2+k2*k2);
            double s0=1+a1+a2, M0=s0*s0, M1=A1*h1sq, M2=A2*h2sq;
            double B1=M0-2*M1+2*M2, B2=2*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
            double sB1=sqrt(B1), W=0.5*(s0+sB1), b1=0.5*(s0-sB1), b0=0.5*(W+sqrt(W*W+B2)), b2=W-b0;
            post[0]=b0; post[1]=b1; post[2]=b2; post[3]=a1; post[4]=a2;
            pre[0]=1/b0; pre[1]=a1/b0; pre[2]=a2/b0; pre[3]=b1/b0; pre[4]=b2/b0;
        } else {
            float w0 = (dm==2) ? (2.0f*PIf*10000.0f/48000.0f) : (float)(2.0*PId*10000.0/48000.0);
            float G = powf(10.0f, 0.05f*12.0f), sig = w0*0.5f, sw = 0.5f;
            float a1 = -2.0f*exp2f(-sig*LOG2Ef)*cosf(w0*sqrtf(1.0f-sw*sw));
            float a2 = exp2f(-2.0f*sig*LOG2Ef);
            const float s32 = 0.8660254037844386f;
            float r1=1+0.5f*a1-0.5f*a2, i1=s32*(a1+a2), r2=1-0.5f*a1-0.5f*a2, i2=s32*(a1-a2);
            float A1f=fmaf(i1,i1,r1*r1), A2f=fmaf(i2,i2,r2*r2);
            float w1=PIf/3.0f, w2=2.0f*PIf/3.0f;
            float d1=fmaf(-w1,w1,w0*w0), d2=fmaf(-w2,w2,w0*w0);
            float n1=w0*w1*G, k1=w0*w1, n2=w0*w2*G, k2=w0*w2;
            float h1=sqrtf(fmaf(n1,n1,d1*d1)/fmaf(k1,k1,d1*d1)), h2=sqrtf(fmaf(n2,n2,d2*d2)/fmaf(k2,k2,d2*d2));
            double s0=1+(double)a1+(double)a2, M0=s0*s0;
            double M1=(double)A1f*((double)h1*(double)h1), M2=(double)A2f*((double)h2*(double)h2);
            double B1=M0-2*M1+2*M2, B2=2*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
            double sB1=sqrt(B1), W=0.5*(s0+sB1), b1=0.5*(s0-sB1), b0=0.5*(W+sqrt(W*W+B2)), b2=W-b0;
            if (dm==3) {
                float fb0=(float)b0, fb1=(float)b1, fb2=(float)b2;
                post[0]=fb0; post[1]=fb1; post[2]=fb2; post[3]=a1; post[4]=a2;
                pre[0]=1.0f/fb0; pre[1]=a1/fb0; pre[2]=a2/fb0; pre[3]=fb1/fb0; pre[4]=fb2/fb0;
            } else {
                post[0]=b0; post[1]=b1; post[2]=b2; post[3]=a1; post[4]=a2;
                pre[0]=1/b0; pre[1]=(double)a1/b0; pre[2]=(double)a2/b0; pre[3]=b1/b0; pre[4]=b2/b0;
            }
        }

        double pre2[10], post2[10];
        for (int i=0;i<5;i++){pre2[i]=pre2[5+i]=pre[i]; post2[i]=post2[5+i]=post[i];}
        vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
        vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
        vDSP_biquad_SetupD spd = vDSP_biquad_CreateSetupD(pre, 1);
        vDSP_biquad_SetupD sbd = vDSP_biquad_CreateSetupD(post, 1);
        double dly_pL[4]={0}, dly_pR[4]={0}, dly_bL[4]={0}, dly_bR[4]={0};
        double z1p[2]={0}, z2p[2]={0}, z1b[2]={0}, z2b[2]={0};

        vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
        float D = 0.0f;
        size_t diffs = 0; double sig2=0, err2=0, maxa=0;
        for (size_t pos=0; pos<nf; pos+=512) {
            size_t n = (nf-pos<512)?(nf-pos):512;
            float bL[512], bR[512], bpL[512], bpR[512];
            memcpy(bL, hL+pos, n*4); memcpy(bR, hR+pos, n*4);
            const float *di[2]={bL,bR}; float *do_[2]={bpL,bpR};
            vDSP_biquadm(det, di, 1, do_, 1, n);
            float eL,eR,beL,beR; vDSP_svesq(bL,1,&eL,n); vDSP_svesq(bR,1,&eR,n); vDSP_svesq(bpL,1,&beL,n); vDSP_svesq(bpR,1,&beR,n);
            float rf=sqrtf((eL+eR)/(float)(2*n)), rb=sqrtf((beL+beR)/(float)(2*n));
            float d = 20.0f*log10f(rb/(rf+1e-6f)+1e-6f);
            float r = expf(-(float)n/4800.0f); D = fmaf(1.0f-r, d-D, D);
            float s_db=0.5f*(D+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
            float sf=(float)(pow(10.0,(double)s_db/20.0)*ONE), inv_sf=1.0f/sf;

            if (dm <= 3) {
                const float *i1[2]={bL,bR}; float *o1[2]={bL,bR}; vDSP_biquadm(sp,i1,1,o1,1,n);
            } else if (dm == 4) {
                double tL[512], tR[512];
                for(size_t i=0;i<n;i++){tL[i]=bL[i];tR[i]=bR[i];}
                vDSP_biquadD(spd,dly_pL,tL,1,tL,1,n); vDSP_biquadD(spd,dly_pR,tR,1,tR,1,n);
                for(size_t i=0;i<n;i++){bL[i]=(float)tL[i];bR[i]=(float)tR[i];}
            } else {
                for(size_t i=0;i<n;i++){
                    double x0=bL[i], y0=pre[0]*x0+z1p[0]; z1p[0]=pre[1]*x0-pre[3]*y0+z2p[0]; z2p[0]=pre[2]*x0-pre[4]*y0; bL[i]=(float)y0;
                    double x1=bR[i], y1=pre[0]*x1+z1p[1]; z1p[1]=pre[1]*x1-pre[3]*y1+z2p[1]; z2p[1]=pre[2]*x1-pre[4]*y1; bR[i]=(float)y1;
                }
            }
            for(size_t i=0;i<n;i++){float uL=bL[i]*sf;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=bR[i]*sf;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; bL[i]=uL; bR[i]=uR;}
            vDSP_vpoly(sat_poly,1,bL,1,bL,1,n,3); vDSP_vpoly(sat_poly,1,bR,1,bR,1,n,3);
            for(size_t i=0;i<n;i++){bL[i]*=inv_sf; bR[i]*=inv_sf;}
            if (dm <= 3) {
                const float *i2[2]={bL,bR}; float *o2[2]={bL,bR}; vDSP_biquadm(sb,i2,1,o2,1,n);
            } else if (dm == 4) {
                double tL[512], tR[512];
                for(size_t i=0;i<n;i++){tL[i]=bL[i];tR[i]=bR[i];}
                vDSP_biquadD(sbd,dly_bL,tL,1,tL,1,n); vDSP_biquadD(sbd,dly_bR,tR,1,tR,1,n);
                for(size_t i=0;i<n;i++){bL[i]=(float)tL[i];bR[i]=(float)tR[i];}
            } else {
                for(size_t i=0;i<n;i++){
                    double x0=bL[i], y0=post[0]*x0+z1b[0]; z1b[0]=post[1]*x0-post[3]*y0+z2b[0]; z2b[0]=post[2]*x0-post[4]*y0; bL[i]=(float)y0;
                    double x1=bR[i], y1=post[0]*x1+z1b[1]; z1b[1]=post[1]*x1-post[3]*y1+z2b[1]; z2b[1]=post[2]*x1-post[4]*y1; bR[i]=(float)y1;
                }
            }
            for(size_t i=0;i<n;i++){
                double rL=ref[(pos+i)*2], rR=ref[(pos+i)*2+1];
                double e0=fabs((double)bL[i]-rL), e1=fabs((double)bR[i]-rR);
                if(e0>maxa)maxa=e0; if(e1>maxa)maxa=e1;
                err2 += e0*e0 + e1*e1; sig2 += rL*rL + rR*rR;
                if(f2u(bL[i])!=f2u((float)rL)) diffs++;
                if(f2u(bR[i])!=f2u((float)rR)) diffs++;
            }
        }
        printf("dm=%d -> diffs=%7zu  max_abs=%.3e  SNR=%.2f dB\n", dm, diffs, maxa, 10.0*log10(sig2/(err2+1e-30)));
        vDSP_biquadm_DestroySetup(sp); vDSP_biquadm_DestroySetup(sb);
        vDSP_biquad_DestroySetupD(spd); vDSP_biquad_DestroySetupD(sbd);
        vDSP_biquadm_DestroySetup(det);
    }
    return 0;
}
