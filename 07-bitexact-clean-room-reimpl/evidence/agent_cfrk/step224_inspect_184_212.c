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
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = (float *)malloc((size_t)sz);
    fread(p, 1, (size_t)sz, f); fclose(f);
    *out_n = (size_t)sz / 4;
    return p;
}

int main(void) {
    size_t n4 = 0, nr = 0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nr);
    size_t nf = n4 / 4;
    int nblk = (int)((nf + 511) / 512);
    float *xL = malloc(nf*4), *xR = malloc(nf*4);
    for (size_t i = 0; i < nf; i++) { xL[i] = in4[4*i+2]; xR[i] = in4[4*i+3]; }

    const double PId = 3.14159265358979323846;
    double det_c[30];
    const double fcs[3]={7000.0,7000.0,13000.0}; const int ords[3]={4,4,2}, ks[3]={0,1,0}, ishps[3]={1,1,0};
    for (int s=0;s<3;s++) {
        double K=tan(PId*fcs[s]/48000.0), K2=K*K, c=2.0*sin(PId*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        for (int ch=0;ch<2;ch++) {
            det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
            det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
        }
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float *bpL = malloc(nf*4), *bpR = malloc(nf*4);
    for (size_t pos=0;pos<nf;pos+=512) {
        size_t n=(nf-pos<512)?(nf-pos):512;
        const float *ins[2]={xL+pos,xR+pos}; float *outs[2]={bpL+pos,bpR+pos};
        vDSP_biquadm(det,ins,1,outs,1,n);
    }

    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);

    /* Compare float32 vs double smoother on blocks 180..215 and print exact D_req! */
    float Df = 0.0f;
    double Dd = 0.0;
    for (int b=0; b<nblk; b++) {
        size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
        float eL, eR, bL, bR;
        vDSP_svesq(xL+pos,1,&eL,n); vDSP_svesq(xR+pos,1,&eR,n);
        vDSP_svesq(bpL+pos,1,&bL,n); vDSP_svesq(bpR+pos,1,&bR,n);
        float rf = sqrtf((eL+eR)/(float)(2*n)), rb = sqrtf((bL+bR)/(float)(2*n));
        double d_d = 20.0*log10((double)rb/((double)rf+1e-6)+1e-6);
        float d_f = (float)d_d;
        float r_f = expf(-(float)n/4800.0f);
        double r_d = exp(-(double)n/4800.0);
        Df = fmaf(1.0f-r_f, d_f - Df, Df);
        Dd = (1.0 - r_d)*d_d + r_d*Dd;

        if (b >= 184 && b <= 212) {
            float s_db = 0.5f*(Df+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
            float sf0 = (float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
            uint32_t sf_or = 0; int cnt = 0;
            for (int du=-16;du<=16;du++) {
                float sf=u2f(f2u(sf0)+(uint32_t)du), inv_sf=1.0f/sf;
                float wL[512], wR[512];
                for (size_t i=0;i<n;i++) {
                    float uL=xL[pos+i]*sf; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                    float uR=xR[pos+i]*sf; if(uR>sat_clamp)uR=sat_clamp; else if(uR<-sat_clamp)uR=-sat_clamp;
                    wL[i]=uL; wR[i]=uR;
                }
                vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
                int bd=0;
                for (size_t i=0;i<n;i++) if (f2u(wL[i]*inv_sf)!=f2u(ref[(pos+i)*2]) || f2u(wR[i]*inv_sf)!=f2u(ref[(pos+i)*2+1])) { bd=1; break; }
                if (!bd) { if(!cnt) sf_or=f2u(sf); cnt++; }
            }
            double D_req = 2.0 * (20.0 * log10((double)u2f(sf_or) / (double)(1.0f+1e-6f))) - 30.0;
            /* Also check closest float32 Df to D_req */
            float sf_d = (float)(pow(10.0, fmax(-5.0, fmin(0.0, 0.5*(Dd+30.0)))/20.0)*(double)(1.0f+1e-6f));
            printf("b=%3d cnt=%2d sf_or=0x%08x sf_f=0x%08x(%+d) sf_d=0x%08x(%+d) | D_req=%12.8f Df-Dr=%+9.2e Dd-Dr=%+9.2e | d=%.5f\n",
                   b, cnt, sf_or, f2u(sf0), (int)f2u(sf0)-(int)sf_or, f2u(sf_d), (int)f2u(sf_d)-(int)sf_or,
                   D_req, (double)Df - D_req, Dd - D_req, d_d);
        }
    }
    return 0;
}
