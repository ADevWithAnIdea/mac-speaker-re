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

static void make_sec(int cm, float fc, int ord, int k, int ishp, double out[5]) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    if (cm == 0) {
        /* Proakis/Mitra FMA (stage08_tone3 exact!) */
        float w0 = 2.0f*PIf*fc/48000.0f, cw=cosf(w0), sw=sinf(w0);
        float sp = (float)sin((2*k+1)*PId/(2.0*ord));
        float a2f = fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f = -(1.0f+a2f)*cw;
        float b0f = ishp?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f = ishp?(-2.0f*b0f):(2.0f*b0f);
        out[0]=b0f; out[1]=b1f; out[2]=b0f; out[3]=a1f; out[4]=a2f;
    } else if (cm == 1) {
        /* double bilinear */
        double K=tan(PId*fc/48000.0), K2=K*K, c=2.0*sin(PId*(2*k+1)/(2.0*ord)), norm=1.0/(1.0+c*K+K2);
        double b0=(ishp?1.0:K2)*norm;
        out[0]=b0; out[1]=(ishp?-2.0:2.0)*b0; out[2]=b0; out[3]=2.0*(K2-1.0)*norm; out[4]=(1.0-c*K+K2)*norm;
    } else {
        /* float32 bilinear */
        float K=tanf(PIf*fc/48000.0f), K2=K*K, c=2.0f*sinf(PIf*(2*k+1)/(2.0f*ord)), norm=1.0f/(1.0f+c*K+K2);
        float b0=(ishp?1.0f:K2)*norm;
        out[0]=b0; out[1]=(ishp?-2.0f:2.0f)*b0; out[2]=b0; out[3]=2.0f*(K2-1.0f)*norm; out[4]=(1.0f-c*K+K2)*norm;
    }
}

int main(void) {
    size_t n4 = 0, nr = 0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nr);
    size_t nf = n4 / 4;
    int nblk = (int)((nf + 511) / 512);
    float *xL = malloc(nf*4), *xR = malloc(nf*4);
    for (size_t i = 0; i < nf; i++) { xL[i] = in4[4*i+2]; xR[i] = in4[4*i+3]; }

    /* Extract exact sf_or_u[b] */
    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);
    uint32_t *sf_or_u = calloc((size_t)nblk, 4);
    float *eL_a = malloc(nblk*4), *eR_a = malloc(nblk*4);
    {
        double s3[3][5], c30[30];
        make_sec(0, 7000, 4, 0, 1, s3[0]); make_sec(0, 7000, 4, 1, 1, s3[1]); make_sec(0, 13000, 2, 0, 0, s3[2]);
        for (int s=0;s<3;s++) { memcpy(c30+s*10, s3[s], 40); memcpy(c30+s*10+5, s3[s], 40); }
        vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(c30, 3, 2);
        float Df0 = 0.0f;
        for (int b=0;b<nblk;b++) {
            size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
            float bL[512], bR[512];
            const float *ins[2]={xL+pos,xR+pos}; float *outs[2]={bL,bR};
            vDSP_biquadm(det,ins,1,outs,1,n);
            vDSP_svesq(xL+pos,1,&eL_a[b],n); vDSP_svesq(xR+pos,1,&eR_a[b],n);
            float p1=0, p2=0; vDSP_svesq(bL,1,&p1,n); vDSP_svesq(bR,1,&p2,n);
            float rf=sqrtf((eL_a[b]+eR_a[b])/(float)(2*n)), rb=sqrtf((p1+p2)/(float)(2*n));
            float d_f = (float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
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
        vDSP_biquadm_DestroySetup(det);
    }

    /* Test all 6 section permutations + 2-call split (HPF2 -> LPF1, LPF1 -> HPF2) x 3 coef modes x 2 db modes! */
    const int perms[6][3] = {{0,1,2},{1,0,2},{2,0,1},{2,1,0},{0,2,1},{1,2,0}};
    const char *pnames[6] = {"H0-H1-L","H1-H0-L","L-H0-H1","L-H1-H0","H0-L-H1","H1-L-H0"};
    float *bpL = malloc(nf*4), *bpR = malloc(nf*4), *mL = malloc(nf*4), *mR = malloc(nf*4);

    for (int cm = 0; cm < 3; cm++) {
        double s3[3][5];
        make_sec(cm, 7000, 4, 0, 1, s3[0]);
        make_sec(cm, 7000, 4, 1, 1, s3[1]);
        make_sec(cm, 13000, 2, 0, 0, s3[2]);
        for (int pi = 0; pi < 8; pi++) {
            const char *tag = (pi < 6) ? pnames[pi] : (pi == 6 ? "2call(H0H1->L)" : "2call(L->H0H1)");
            if (pi < 6) {
                double c30[30];
                for (int s=0;s<3;s++) { memcpy(c30+s*10, s3[perms[pi][s]], 40); memcpy(c30+s*10+5, s3[perms[pi][s]], 40); }
                vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(c30, 3, 2);
                for (size_t pos=0;pos<nf;pos+=512) {
                    size_t n=(nf-pos<512)?(nf-pos):512;
                    const float *ins[2]={xL+pos,xR+pos}; float *outs[2]={bpL+pos,bpR+pos};
                    vDSP_biquadm(det,ins,1,outs,1,n);
                }
                vDSP_biquadm_DestroySetup(det);
            } else {
                double c20[20], c10[10];
                memcpy(c20+0, s3[0], 40); memcpy(c20+5, s3[0], 40);
                memcpy(c20+10, s3[1], 40); memcpy(c20+15, s3[1], 40);
                memcpy(c10+0, s3[2], 40); memcpy(c10+5, s3[2], 40);
                vDSP_biquadm_Setup sh = vDSP_biquadm_CreateSetup(c20, 2, 2);
                vDSP_biquadm_Setup sl = vDSP_biquadm_CreateSetup(c10, 1, 2);
                for (size_t pos=0;pos<nf;pos+=512) {
                    size_t n=(nf-pos<512)?(nf-pos):512;
                    if (pi == 6) {
                        const float *i1[2]={xL+pos,xR+pos}; float *o1[2]={mL+pos,mR+pos};
                        vDSP_biquadm(sh,i1,1,o1,1,n);
                        const float *i2[2]={mL+pos,mR+pos}; float *o2[2]={bpL+pos,bpR+pos};
                        vDSP_biquadm(sl,i2,1,o2,1,n);
                    } else {
                        const float *i1[2]={xL+pos,xR+pos}; float *o1[2]={mL+pos,mR+pos};
                        vDSP_biquadm(sl,i1,1,o1,1,n);
                        const float *i2[2]={mL+pos,mR+pos}; float *o2[2]={bpL+pos,bpR+pos};
                        vDSP_biquadm(sh,i2,1,o2,1,n);
                    }
                }
                vDSP_biquadm_DestroySetup(sh); vDSP_biquadm_DestroySetup(sl);
            }
            for (int dbm = 0; dbm < 3; dbm++) {
                float Df = 0.0f; int miss=0, pm=0, nm=0, maxd=0;
                for (int b=0;b<nblk;b++) {
                    size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
                    float p1=0, p2=0; vDSP_svesq(bpL+pos,1,&p1,n); vDSP_svesq(bpR+pos,1,&p2,n);
                    float rf=sqrtf((eL_a[b]+eR_a[b])/(float)(2*n)), rb=sqrtf((p1+p2)/(float)(2*n));
                    float d_f = 0;
                    if (dbm == 0) { float rat=rb/(rf+1e-6f)+1e-6f, one=1.0f; vDSP_vdbcon(&rat,1,&one,&d_f,1,1,1); }
                    else if (dbm == 1) { d_f = 20.0f * log10f(rb/(rf+1e-6f)+1e-6f); }
                    else { d_f = (float)(20.0 * log10((double)rb/((double)rf+1e-6)+1e-6)); }
                    float r=expf(-(float)n/4800.0f); Df = fmaf(1.0f-r, d_f-Df, Df);
                    float s_db=0.5f*(Df+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
                    float sf=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
                    int du = (int)f2u(sf) - (int)sf_or_u[b];
                    if (du) { miss++; if(du>0)pm++; else nm++; if(abs(du)>maxd)maxd=abs(du); }
                }
                if (miss <= 105) {
                    printf("cm=%d %-15s db=%d -> miss=%3d (+:%2d -:%2d max=%d)\n", cm, tag, dbm, miss, pm, nm, maxd);
                }
            }
        }
    }
    return 0;
}
