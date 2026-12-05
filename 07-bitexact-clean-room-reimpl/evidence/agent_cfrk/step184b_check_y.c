#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
int main(void) {
    const uint32_t y64[9] = {0x3f5ebefe,0x3f63598f,0x3f6751b9,0x3f6abf6e,0x3f6db6ec,0x3f70493a,0x3f7284cf,0x3f7475f6,0x3f762716};
    const uint32_t y128[4] = {0x3f6001d9,0x3f6841d5,0x3f6e6aca,0x3f730c7b};
    const uint32_t y256[2] = {0x3f6a2af9,0x3f74219e};
    const uint32_t y512[1] = {0x3f6dbcc4};
    double det_c[30];
    const float fcs[3]={7000.0f,7000.0f,13000.0f}; const int ords[3]={4,4,2}, ks[3]={0,1,0}, ishps[3]={1,1,0};
    for (int s=0;s<3;s++) {
        double K=tan(M_PI*fcs[s]/48000.0), K2=K*K, c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        for (int ch=0;ch<2;ch++) { det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0; det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2; }
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float xL[4096], xR[4096], bL[4096], bR[4096];
    for (int i=0;i<4096;i++) { xL[i]=1.0f; xR[i]=1.0f; }
    float poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    int bss[4]={64,128,256,512}, starts[4]={22,11,6,3}, cnts[4]={9,4,2,1};
    const uint32_t *ys[4]={y64,y128,y256,y512};
    for (int bi=0;bi<4;bi++) {
        int bs=bss[bi]; vDSP_biquadm_ResetState(det); float Df=0.0f;
        printf("bs=%3d y_du: ", bs);
        for (int b=0;b<4096/bs;b++) {
            const float *ins[2]={xL+b*bs, xR+b*bs}; float *outs[2]={bL+b*bs, bR+b*bs};
            vDSP_biquadm(det, ins, 1, outs, 1, bs);
            float eL=0,eR=0,pL=0,pR=0;
            vDSP_svesq(ins[0],1,&eL,bs); vDSP_svesq(ins[1],1,&eR,bs);
            vDSP_svesq(outs[0],1,&pL,bs); vDSP_svesq(outs[1],1,&pR,bs);
            float rf=sqrtf((eL+eR)/(float)(2*bs)), rb=sqrtf((pL+pR)/(float)(2*bs));
            float rat=rb/(rf+1e-6f)+1e-6f, one=1.0f, d_f=0;
            vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1);
            float r=expf(-(float)bs/4800.0f);
            Df = fmaf(1.0f-r, d_f-Df, Df);
            if (b>=starts[bi] && b<starts[bi]+cnts[bi]) {
                float s_db=0.5f*(Df+30.0f);
                float sf=powf(10.0f, s_db/20.0f)*(1.0f+1e-6f);
                float u=sf, w=0; vDSP_vpoly(poly,1,&u,1,&w,1,1,3);
                float y=w*(1.0f/sf);
                printf("b%d:%+d ", b, (int)f2u(y)-(int)ys[bi][b-starts[bi]]);
            }
        }
        printf("\n");
    }
    return 0;
}
