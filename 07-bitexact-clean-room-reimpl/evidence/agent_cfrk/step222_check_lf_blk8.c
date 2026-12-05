#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
int main(void) {
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", "rb");
    fseek(fi, 0, SEEK_END); size_t n4 = (size_t)ftell(fi)/4; fseek(fi, 0, SEEK_SET);
    float *in4 = malloc(n4*4); fread(in4, 4, n4, fi); fclose(fi);
    /* Only need first 12 blocks (6144 frames) of LF (ch0, ch1)! */
    size_t nf = 6144;
    float xL[6144], xR[6144];
    for (size_t i=0;i<nf;i++) { xL[i]=in4[4*i+0]; xR[i]=in4[4*i+1]; }
    /* Compare det_D at blk 0..10 for:
     * 0: vDSP_biquadD (double bilinear, high-Q first)
     * 1: vDSP_biquadm (Proakis/Mitra, high-Q first)
     * 2: vDSP_biquadm (double bilinear, high-Q first)
     * 3: vDSP_biquadm (double bilinear, low-Q first)
     */
    const float PIf=3.14159265358979323846f;
    const float fcs[3]={7000.0f,7000.0f,13000.0f}; const int ords[3]={4,4,2}; const int ishps[3]={1,1,0};
    for (int m=0;m<4;m++) {
        double c15[15], c30[30];
        int ks[3] = { m==3?1:0, m==3?0:1, 0 };
        for (int s=0;s<3;s++) {
            double b0,b1,b2,a1,a2;
            if (m==1) {
                float w0=2.0f*PIf*fcs[s]/48000.0f, cw=cosf(w0), sw=sinf(w0);
                float sp=(float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
                float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
                float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f);
                b0=b0f; b1=ishps[s]?(-2.0f*b0f):(2.0f*b0f); b2=b0f; a1=a1f; a2=a2f;
            } else {
                double K=tan(M_PI*fcs[s]/48000.0), K2=K*K, c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
                b0=(ishps[s]?1.0:K2)*norm; b1=(ishps[s]?-2.0:2.0)*b0; b2=b0; a1=2.0*(K2-1.0)*norm; a2=(1.0-c*K+K2)*norm;
            }
            c15[s*5+0]=b0; c15[s*5+1]=b1; c15[s*5+2]=b2; c15[s*5+3]=a1; c15[s*5+4]=a2;
            for (int ch=0;ch<2;ch++) { c30[s*10+ch*5+0]=b0; c30[s*10+ch*5+1]=b1; c30[s*10+ch*5+2]=b2; c30[s*10+ch*5+3]=a1; c30[s*10+ch*5+4]=a2; }
        }
        vDSP_biquad_SetupD sd = vDSP_biquad_CreateSetupD(c15, 3);
        vDSP_biquadm_Setup sm = vDSP_biquadm_CreateSetup(c30, 3, 2);
        double del[2][8]={{0}};
        float Df = 0.0f;
        for (int b=0;b<10;b++) {
            float bL[512], bR[512];
            if (m==0) {
                double di[512], do0[512];
                for (int i=0;i<512;i++) di[i]=xL[b*512+i]; vDSP_biquadD(sd,del[0],di,1,do0,1,512); for (int i=0;i<512;i++) bL[i]=(float)do0[i];
                for (int i=0;i<512;i++) di[i]=xR[b*512+i]; vDSP_biquadD(sd,del[1],di,1,do0,1,512); for (int i=0;i<512;i++) bR[i]=(float)do0[i];
            } else {
                const float *ins[2]={xL+b*512,xR+b*512}; float *outs[2]={bL,bR};
                vDSP_biquadm(sm,ins,1,outs,1,512);
            }
            float eL=0,eR=0,pL=0,pR=0;
            vDSP_svesq(xL+b*512,1,&eL,512); vDSP_svesq(xR+b*512,1,&eR,512);
            vDSP_svesq(bL,1,&pL,512); vDSP_svesq(bR,1,&pR,512);
            float rf=sqrtf((eL+eR)/1024.0f), rb=sqrtf((pL+pR)/1024.0f);
            float d_f=(float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
            float r=expf(-512.0f/4800.0f); Df=fmaf(1.0f-r, d_f-Df, Df);
            if (b==8) {
                float s_db=0.5f*(Df+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
                float sf=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
                printf("m=%d blk8: rf=%.4e rb=%.4e d_f=%.6f Df=%.6f sf=%08x\n", m, rf, rb, d_f, Df, f2u(sf));
            }
        }
        vDSP_biquad_DestroySetupD(sd); vDSP_biquadm_DestroySetup(sm);
    }
    return 0;
}
