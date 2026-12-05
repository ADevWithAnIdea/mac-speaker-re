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

    /* Compare BOTH cm=0 (Proakis/Mitra) and cm=1 (double bilinear) */
    double det_c[2][30];
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float fcs[3]={7000.0f,7000.0f,13000.0f}; const int ords[3]={4,4,2}, ks[3]={0,1,0}, ishps[3]={1,1,0};
    for (int s=0;s<3;s++) {
        float w0 = 2.0f*PIf*fcs[s]/48000.0f, cw=cosf(w0), sw=sinf(w0);
        float sp = (float)sin((2*ks[s]+1)*PId/(2.0*ords[s]));
        float a2f = fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f = -(1.0f+a2f)*cw;
        float b0f = ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f = ishps[s]?(-2.0f*b0f):(2.0f*b0f);
        double K=tan(PId*fcs[s]/48000.0), K2=K*K, c=2.0*sin(PId*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        for (int ch=0;ch<2;ch++) {
            det_c[0][s*10+ch*5+0]=b0f; det_c[0][s*10+ch*5+1]=b1f; det_c[0][s*10+ch*5+2]=b0f; det_c[0][s*10+ch*5+3]=a1f; det_c[0][s*10+ch*5+4]=a2f;
            det_c[1][s*10+ch*5+0]=b0;  det_c[1][s*10+ch*5+1]=b1;  det_c[1][s*10+ch*5+2]=b0;  det_c[1][s*10+ch*5+3]=a1;  det_c[1][s*10+ch*5+4]=a2;
        }
    }
    float *bpL[2], *bpR[2];
    for (int cm=0;cm<2;cm++) {
        vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c[cm], 3, 2);
        bpL[cm]=malloc(nf*4); bpR[cm]=malloc(nf*4);
        for (size_t pos=0;pos<nf;pos+=512) {
            size_t n=(nf-pos<512)?(nf-pos):512;
            const float *ins[2]={xL+pos,xR+pos}; float *outs[2]={bpL[cm]+pos,bpR[cm]+pos};
            vDSP_biquadm(det,ins,1,outs,1,n);
        }
    }

    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);
    uint32_t *sf_or_u = calloc((size_t)nblk, 4);
    float *eL_a = malloc(nblk*4), *eR_a = malloc(nblk*4);
    float *bL_a[2], *bR_a[2];
    for (int cm=0;cm<2;cm++) { bL_a[cm]=malloc(nblk*4); bR_a[cm]=malloc(nblk*4); }
    float Df0 = 0.0f;
    for (int b=0;b<nblk;b++) {
        size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
        vDSP_svesq(xL+pos,1,&eL_a[b],n); vDSP_svesq(xR+pos,1,&eR_a[b],n);
        for (int cm=0;cm<2;cm++) { vDSP_svesq(bpL[cm]+pos,1,&bL_a[cm][b],n); vDSP_svesq(bpR[cm]+pos,1,&bR_a[cm][b],n); }
        float rf=sqrtf((eL_a[b]+eR_a[b])/(float)(2*n)), rb=sqrtf((bL_a[1][b]+bR_a[1][b])/(float)(2*n));
        float rat=rb/(rf+1e-6f)+1e-6f, one=1.0f, d_f=0;
        vDSP_vdbcon(&rat,1,&one,&d_f,1,1,1);
        float r=expf(-(float)n/4800.0f); Df0=fmaf(1.0f-r,d_f-Df0,Df0);
        float s_db=0.5f*(Df0+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf0=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
        for (int du=-12;du<=12;du++) {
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
            if (!bd) { sf_or_u[b]=f2u(sf); break; }
        }
    }

    const char *db_names[] = {
        "0: vdbcon(rb/(rf+1e-6f)+1e-6f, F=1)",
        "1: 20*log10f(rb/(rf+1e-6f)+1e-6f)",
        "2: 20*log10(d_rb/(d_rf+1e-6)+1e-6)",
        "3: 8.6858896f*logf(rb/(rf+1e-6f)+1e-6f)",
        "4: 6.0205999f*log2f(rb/(rf+1e-6f)+1e-6f)",
        "5: 10*log10f(ms_b/(ms_f+1e-12f)+1e-12f)",
        "6: vdbcon(ms_b/(ms_f+1e-12f)+1e-12f, F=0)",
        "7: 20*log10f(rb+1e-6f*rf)...",
        "8: 20*log10f(rb+1e-12f)-20*log10f(rf+1e-6f)",
        "9: 20*log10(d_rb/(d_rf+1e-6f)+1e-6f)",
        "10: (float)(20.0*log10((double)rat_f))",
        "11: 10*log10(d_msb/(d_msf+1e-12)+1e-12)",
        "12: 20*log10f((rb+1e-6f)/(rf+1e-6f))",
    };

    for (int cm=0;cm<2;cm++)
    for (int dbm=0;dbm<13;dbm++)
    for (int smm=0;smm<3;smm++) /* 0=fmaf(1-r,d-D,D), 1=r*D+(1-r)*d, 2=fmaf(r,D,(1-r)*d) */
    for (int sfm=0;sfm<3;sfm++) { /* 0=dpow*(double)(1+1e-6f), 1=powf*(1+1e-6f), 2=(float)pow*(1+1e-6f) */
        float Df = 0.0f;
        int miss=0, pos_m=0, neg_m=0, max_du=0;
        for (int b=0;b<nblk;b++) {
            size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
            float ms_f = (eL_a[b]+eR_a[b])/(float)(2*n);
            float ms_b = (bL_a[cm][b]+bR_a[cm][b])/(float)(2*n);
            float rf = sqrtf(ms_f), rb = sqrtf(ms_b);
            float d_f = 0;
            float rat = rb/(rf+1e-6f) + 1e-6f;
            float one = 1.0f;
            switch (dbm) {
                case 0: vDSP_vdbcon(&rat,1,&one,&d_f,1,1,1); break;
                case 1: d_f = 20.0f * log10f(rat); break;
                case 2: d_f = (float)(20.0 * log10((double)rb/((double)rf+1e-6)+1e-6)); break;
                case 3: d_f = 8.685889638065035f * logf(rat); break;
                case 4: d_f = 6.020599913279624f * log2f(rat); break;
                case 5: d_f = 10.0f * log10f(ms_b/(ms_f+1e-12f)+1e-12f); break;
                case 6: { float pr = ms_b/(ms_f+1e-12f)+1e-12f; vDSP_vdbcon(&pr,1,&one,&d_f,1,1,0); } break;
                case 7: { float r2 = (rb + 1e-6f*(rf+1e-6f))/(rf+1e-6f); d_f = 20.0f*log10f(r2); } break;
                case 8: { d_f = 20.0f*log10f(rb+1e-12f) - 20.0f*log10f(rf+1e-6f); if(d_f<-120.0f)d_f=-120.0f; } break;
                case 9: d_f = (float)(20.0 * log10((double)rb/((double)rf+(double)1e-6f)+(double)1e-6f)); break;
                case 10: d_f = (float)(20.0 * log10((double)rat)); break;
                case 11: d_f = (float)(10.0 * log10((double)ms_b/((double)ms_f+1e-12)+1e-12)); break;
                case 12: d_f = 20.0f * log10f((rb+1e-6f)/(rf+1e-6f)); break;
            }
            float r = expf(-(float)n/4800.0f), omr = 1.0f - r;
            if (smm==0) Df = fmaf(omr, d_f - Df, Df);
            else if (smm==1) Df = r*Df + omr*d_f;
            else Df = fmaf(r, Df, omr*d_f);
            float s_db = 0.5f*(Df+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
            float sf = 0;
            if (sfm==0) sf = (float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
            else if (sfm==1) sf = powf(10.0f, s_db/20.0f)*(1.0f+1e-6f);
            else sf = (float)pow(10.0,(double)s_db/20.0)*(1.0f+1e-6f);
            int du = (int)f2u(sf) - (int)sf_or_u[b];
            if (du) { miss++; if(du>0)pos_m++; else neg_m++; if(abs(du)>max_du)max_du=abs(du); }
        }
        if (miss <= 95) {
            printf("cm=%d sm=%d sf=%d %-42s -> miss=%3d (+:%2d -:%2d max=%d)\n",
                   cm, smm, sfm, db_names[dbm], miss, pos_m, neg_m, max_du);
        }
    }
    return 0;
}
