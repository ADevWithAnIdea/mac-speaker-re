#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    /* Exact oracle bs=1 flav=0 impulse response from step220 (x[0]=1.0, de=12dB @ 10kHz Q=1) */
    const uint32_t o_t[6] = {0x3f800000, 0x322925ba, 0x32841208, 0x32266ec0, 0x3222b65a, 0xb1f59da4};
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;
    const float f0 = 10000.0f, Q = 1.0f, dB = 12.0f, fs = 48000.0f;
    const float sf = u2f(0x3f800008u), inv_sf = 1.0f / sf;

    int best_ex = 0;
    for (int use_sf=0; use_sf<2; use_sf++)
    for (int w0_m=0; w0_m<2; w0_m++)
    for (int pole_m=0; pole_m<5; pole_m++) /* 4 = Q_eff=Q/G -> Qp=Q_eff*G Tone3 exact */
    for (int solv_m=0; solv_m<4; solv_m++)
    for (int inv_m=0; inv_m<2; inv_m++)
    for (int G_m=0; G_m<2; G_m++) {
        double w0d = 2.0 * PId * (double)f0 / (double)fs;
        float  w0f = (w0_m==0) ? (float)w0d : (2.0f * PIf * f0 / fs);
        double Gd = (G_m==0) ? (double)powf(10.0f, 0.05f*dB) : pow(10.0, 0.05*(double)dB);
        float  Gf = (float)Gd;
        float Q_in = (pole_m==4) ? (Q / Gf) : Q;
        float Qp = (pole_m==4) ? (Q_in * Gf) : Q;

        double a1d, a2d;
        if (pole_m==0 || pole_m==4) {
            float sig=w0f/(2.0f*Qp), sw=sig/w0f;
            a1d = (double)(-2.0f * exp2f(-sig*LOG2Ef) * cosf(w0f*sqrtf(1.0f-sw*sw)));
            a2d = (double)(exp2f(-2.0f*sig*LOG2Ef));
        } else if (pole_m==1) {
            float sig=w0f/(2.0f*Q);
            a1d = (double)(-2.0f * expf(-sig) * cosf(sqrtf(w0f*w0f - sig*sig)));
            a2d = (double)(expf(-2.0f*sig));
        } else if (pole_m==2) {
            double sig=w0d/(2.0*(double)Q);
            a1d = (double)(float)(-2.0 * exp(-sig) * cos(sqrt(w0d*w0d - sig*sig)));
            a2d = (double)(float)(exp(-2.0*sig));
        } else {
            double sig=w0d/(2.0*(double)Q);
            a1d = -2.0 * exp(-sig) * cos(sqrt(w0d*w0d - sig*sig));
            a2d = exp(-2.0*sig);
        }

        double b0d, b1d, b2d;
        if (solv_m == 0 || solv_m == 1) {
            float a1=(float)a1d, a2=(float)a2d;
            const float s32 = 0.8660254037844386f;
            float r1=1.0f+0.5f*a1-0.5f*a2, i1=s32*(a1+a2);
            float r2=1.0f-0.5f*a1-0.5f*a2, i2=s32*(a1-a2);
            float A1 = (solv_m==1) ? fmaf(i1,i1,r1*r1) : (r1*r1+i1*i1);
            float A2 = (solv_m==1) ? fmaf(i2,i2,r2*r2) : (r2*r2+i2*i2);
            float w1=PIf/3.0f, w2=2.0f*PIf/3.0f;
            float d1 = (solv_m==1) ? fmaf(-w1,w1,w0f*w0f) : (w0f*w0f-w1*w1);
            float d2 = (solv_m==1) ? fmaf(-w2,w2,w0f*w0f) : (w0f*w0f-w2*w2);
            float n1 = (pole_m==4) ? ((w0f*w1)/Q_in) : (w0f*w1*Gf/Q);
            float k1 = (w0f*w1)/Qp;
            float n2 = (pole_m==4) ? ((w0f*w2)/Q_in) : (w0f*w2*Gf/Q);
            float k2 = (w0f*w2)/Qp;
            float h1sq = (solv_m==1) ? (fmaf(n1,n1,d1*d1)/fmaf(k1,k1,d1*d1)) : ((d1*d1+n1*n1)/(d1*d1+k1*k1));
            float h2sq = (solv_m==1) ? (fmaf(n2,n2,d2*d2)/fmaf(k2,k2,d2*d2)) : ((d2*d2+n2*n2)/(d2*d2+k2*k2));
            float s0=1.0f+a1+a2, M0=s0*s0, M1=A1*h1sq, M2=A2*h2sq;
            float B1=M0-2.0f*M1+2.0f*M2, B2=2.0f*M1-(4.0f/3.0f)*M0-(2.0f/3.0f)*M2;
            float sB1=sqrtf(B1), W=0.5f*(s0+sB1), b1=0.5f*(s0-sB1);
            float b0=0.5f*(W+sqrtf(W*W+B2)), b2=W-b0;
            b0d=b0; b1d=b1; b2d=b2; a1d=a1; a2d=a2;
        } else if (solv_m == 2) {
            float a1=(float)a1d, a2=(float)a2d;
            const float s32 = 0.8660254037844386f;
            float r1=1.0f+0.5f*a1-0.5f*a2, i1=s32*(a1+a2);
            float r2=1.0f-0.5f*a1-0.5f*a2, i2=s32*(a1-a2);
            float A1f=fmaf(i1,i1,r1*r1), A2f=fmaf(i2,i2,r2*r2);
            float w1=PIf/3.0f, w2=2.0f*PIf/3.0f;
            float d1=fmaf(-w1,w1,w0f*w0f), d2=fmaf(-w2,w2,w0f*w0f);
            float n1 = (pole_m==4) ? ((w0f*w1)/Q_in) : (w0f*w1*Gf/Q);
            float k1 = (w0f*w1)/Qp;
            float n2 = (pole_m==4) ? ((w0f*w2)/Q_in) : (w0f*w2*Gf/Q);
            float k2 = (w0f*w2)/Qp;
            float h1=sqrtf(fmaf(n1,n1,d1*d1)/fmaf(k1,k1,d1*d1));
            float h2=sqrtf(fmaf(n2,n2,d2*d2)/fmaf(k2,k2,d2*d2));
            double s0=1.0+(double)a1+(double)a2, M0=s0*s0;
            double M1=(double)A1f*((double)h1*(double)h1), M2=(double)A2f*((double)h2*(double)h2);
            double B1=M0-2.0*M1+2.0*M2, B2=2.0*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
            double sB1=sqrt(B1), W=0.5*(s0+sB1);
            b1d=0.5*(s0-sB1); b0d=0.5*(W+sqrt(W*W+B2)); b2d=W-b0d;
        } else {
            double s32=sqrt(3.0)*0.5;
            double r1=1.0+0.5*a1d-0.5*a2d, i1=s32*(a1d+a2d);
            double r2=1.0-0.5*a1d-0.5*a2d, i2=s32*(a1d-a2d);
            double A1=r1*r1+i1*i1, A2=r2*r2+i2*i2;
            double w1=PId/3.0, w2=2.0*PId/3.0;
            double d1=w0d*w0d-w1*w1, d2=w0d*w0d-w2*w2;
            double n1=w0d*w1*Gd/Q, k1=w0d*w1/Q, n2=w0d*w2*Gd/Q, k2=w0d*w2/Q;
            double h1sq=(d1*d1+n1*n1)/(d1*d1+k1*k1), h2sq=(d2*d2+n2*n2)/(d2*d2+k2*k2);
            double s0=1.0+a1d+a2d, M0=s0*s0, M1=A1*h1sq, M2=A2*h2sq;
            double B1=M0-2.0*M1+2.0*M2, B2=2.0*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
            double sB1=sqrt(B1), W=0.5*(s0+sB1);
            b1d=0.5*(s0-sB1); b0d=0.5*(W+sqrt(W*W+B2)); b2d=W-b0d;
        }

        double pre[5], post[5];
        if (inv_m == 0) {
            post[0]=b0d; post[1]=b1d; post[2]=b2d; post[3]=a1d; post[4]=a2d;
            pre[0]=1.0/b0d; pre[1]=a1d/b0d; pre[2]=a2d/b0d; pre[3]=b1d/b0d; pre[4]=b2d/b0d;
        } else {
            float fb0=(float)b0d, fb1=(float)b1d, fb2=(float)b2d, fa1=(float)a1d, fa2=(float)a2d;
            post[0]=fb0; post[1]=fb1; post[2]=fb2; post[3]=fa1; post[4]=fa2;
            pre[0]=1.0f/fb0; pre[1]=fa1/fb0; pre[2]=fa2/fb0; pre[3]=fb1/fb0; pre[4]=fb2/fb0;
        }
        double pre2[10], post2[10];
        for (int i=0;i<5;i++){pre2[i]=pre2[5+i]=pre[i]; post2[i]=post2[5+i]=post[i];}
        vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
        vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
        float xL[20]={0}, xR[20]={0}, mL[20]={0}, mR[20]={0}, oL[20]={0}, oR[20]={0};
        xL[0] = 1.0f;
        for (int p=0;p<16;p++) {
            const float *i1[2]={xL+p,xR+p}; float *o1[2]={mL+p,mR+p}; vDSP_biquadm(sp,i1,1,o1,1,1);
            if (use_sf) { mL[p] = (mL[p] * sf) * inv_sf; mR[p] = (mR[p] * sf) * inv_sf; }
            const float *i2[2]={mL+p,mR+p}; float *o2[2]={oL+p,oR+p}; vDSP_biquadm(sb,i2,1,o2,1,1);
        }
        int ex=0; double maxe=0;
        for(int k=0;k<6;k++) {
            if(f2u(oL[k])==o_t[k]) ex++;
            double e=fabs((double)oL[k]-(double)u2f(o_t[k]));
            if(e>maxe) maxe=e;
        }
        if (ex > best_ex) best_ex = ex;
        if (ex >= 2 || maxe < 2e-8) {
            printf("sf=%d w0=%d pole=%d solv=%d inv=%d G=%d -> ex=%d/6 maxe=%.2e | y1..4=%08x %08x %08x %08x\n",
                   use_sf, w0_m, pole_m, solv_m, inv_m, G_m, ex, maxe,
                   f2u(oL[1]), f2u(oL[2]), f2u(oL[3]), f2u(oL[4]));
        }
        vDSP_biquadm_DestroySetup(sp); vDSP_biquadm_DestroySetup(sb);
    }
    printf("best_ex = %d/6\n", best_ex);
    return 0;
}
