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

/* Check bs=1 vs bs=2 vs bs=4 vs bs=8 vs bs=512 for vDSP_biquad(1), vDSP_biquadm(1,2), vDSP_deq22, and test ALL on ref_hf_sat0_de12! */
int main(void) {
    double pre[5]  = {0.3875953283, -0.1705660669, 0.1046859472, -0.6094387170, -0.0688460765};
    double post[5] = {2.5800104526, -1.5723582612, -0.1776235975, -0.4400622442, 0.2700908381};

    /* 1. Fingerprint bs=1,2,4,8 on vDSP_biquad(1) vs vDSP_biquadm(1,2) vs vDSP_deq22 */
    vDSP_biquad_Setup sp1 = vDSP_biquad_CreateSetup(pre, 1);
    vDSP_biquad_Setup sb1 = vDSP_biquad_CreateSetup(post, 1);
    float x[32]={0}; x[0]=1.0f;
    int bss[4] = {1, 2, 4, 8};
    printf("=== vDSP_biquad(1) bs fingerprint ===\n");
    for (int bi=0; bi<4; bi++) {
        int bs = bss[bi];
        float m[32]={0}, o[32]={0}, dp[4]={0}, db[4]={0};
        for (int p=0;p<32;p+=bs) {
            vDSP_biquad(sp1, dp, x+p, 1, m+p, 1, bs);
            vDSP_biquad(sb1, db, m+p, 1, o+p, 1, bs);
        }
        printf("  bs=%d: y[0..5]=%08x %08x %08x %08x %08x %08x  y[11,12]=%08x %08x\n",
               bs, f2u(o[0]), f2u(o[1]), f2u(o[2]), f2u(o[3]), f2u(o[4]), f2u(o[5]), f2u(o[11]), f2u(o[12]));
    }
    printf("=== vDSP_deq22 bs fingerprint ===\n");
    float pf[5]={(float)pre[0],(float)pre[1],(float)pre[2],(float)pre[3],(float)pre[4]};
    float bf[5]={(float)post[0],(float)post[1],(float)post[2],(float)post[3],(float)post[4]};
    for (int bi=0; bi<4; bi++) {
        int bs = bss[bi];
        float m[36]={0}, o[36]={0}, xin[36]={0};
        xin[2]=1.0f;
        for (int p=0;p<32;p+=bs) {
            vDSP_deq22(xin+p, 1, pf, m+p, 1, bs);
            vDSP_deq22(m+p, 1, bf, o+p, 1, bs);
        }
        printf("  bs=%d: y[0..5]=%08x %08x %08x %08x %08x %08x  y[11,12]=%08x %08x\n",
               bs, f2u(o[2]), f2u(o[3]), f2u(o[4]), f2u(o[5]), f2u(o[6]), f2u(o[7]), f2u(o[13]), f2u(o[14]));
    }
    printf("Oracle:  y[0..5]=3f800000 322925ba 32841208 32266ec0 3222b65a b1f59da4\n");

    /* 2. Now benchmark ALL engines on first 120 blocks of ref_hf_sat0_de12.f32! */
    size_t n4=0, nr=0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de12.f32", &nr);
    size_t nf = n4/4; int nblk = 120;
    float *hL=malloc(nf*4), *hR=malloc(nf*4);
    for (size_t i=0;i<nf;i++){ hL[i]=in4[4*i+2]; hR[i]=in4[4*i+3]; }

    /* Compute sfs */
    float sfs[120];
    double det_c[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        float w0=(float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0), sw=sinf(w0), sp=(float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
        float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
        float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
        for(int ch=0;ch<2;ch++){det_c[s*10+ch*5]=b0f;det_c[s*10+ch*5+1]=b1f;det_c[s*10+ch*5+2]=b0f;det_c[s*10+ch*5+3]=a1f;det_c[s*10+ch*5+4]=a2f;}
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float D=0; const double ONE=(double)(1.0f+1e-6f); double sig2=0;
    for(int b=0;b<nblk;b++){
        size_t pos=(size_t)b*512; float bpL[512], bpR[512]; const float *di[2]={hL+pos,hR+pos}; float *do_[2]={bpL,bpR};
        vDSP_biquadm(det,di,1,do_,1,512);
        float eL,eR,bL,bR; vDSP_svesq(hL+pos,1,&eL,512); vDSP_svesq(hR+pos,1,&eR,512); vDSP_svesq(bpL,1,&bL,512); vDSP_svesq(bpR,1,&bR,512);
        float rf=sqrtf((eL+eR)/1024.0f), rb=sqrtf((bL+bR)/1024.0f);
        float d=20.0f*log10f(rb/(rf+1e-6f)+1e-6f); float r=expf(-512.0f/4800.0f); D=fmaf(1.0f-r,d-D,D);
        float s_db=0.5f*(D+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        sfs[b]=(float)(pow(10.0,(double)s_db/20.0)*ONE);
        for(int i=0;i<512;i++){double r0=ref[(pos+i)*2], r1=ref[(pos+i)*2+1]; sig2+=r0*r0+r1*r1;}
    }

    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    const char *enames[] = {"vDSP_biquad(1)", "vDSP_deq22", "f32_TDF2_fma", "f32_DF2_fma", "f32_DF1_fma"};
    for (int em=0; em<5; em++) {
        float dpL[4]={0}, dpR[4]={0}, dbL[4]={0}, dbR[4]={0};
        float xhL[2]={0}, xhR[2]={0}, yhL[2]={0}, yhR[2]={0};
        float xh2L[2]={0}, xh2R[2]={0}, yh2L[2]={0}, yh2R[2]={0};
        size_t diffs=0; double err2=0;
        for(int b=0;b<nblk;b++){
            size_t pos=(size_t)b*512; float bL[512], bR[512];
            memcpy(bL, hL+pos, 512*4); memcpy(bR, hR+pos, 512*4);
            if (em==0) {
                vDSP_biquad(sp1, dpL, bL, 1, bL, 1, 512);
                vDSP_biquad(sp1, dpR, bR, 1, bR, 1, 512);
            } else if (em==1) {
                float pL[514], pR[514], qL[514], qR[514];
                pL[0]=xhL[0]; pL[1]=xhL[1]; memcpy(pL+2,bL,512*4); xhL[0]=pL[512]; xhL[1]=pL[513];
                pR[0]=xhR[0]; pR[1]=xhR[1]; memcpy(pR+2,bR,512*4); xhR[0]=pR[512]; xhR[1]=pR[513];
                qL[0]=yhL[0]; qL[1]=yhL[1]; qR[0]=yhR[0]; qR[1]=yhR[1];
                vDSP_deq22(pL, 1, pf, qL, 1, 512); vDSP_deq22(pR, 1, pf, qR, 1, 512);
                yhL[0]=qL[512]; yhL[1]=qL[513]; yhR[0]=qR[512]; yhR[1]=qR[513];
                memcpy(bL, qL+2, 512*4); memcpy(bR, qR+2, 512*4);
            } else if (em==2) {
                for(int i=0;i<512;i++){
                    float x0=bL[i], y0=fmaf(pf[0],x0,dpL[0]); dpL[0]=fmaf(-pf[3],y0,fmaf(pf[1],x0,dpL[1])); dpL[1]=fmaf(pf[2],x0,-pf[4]*y0); bL[i]=y0;
                    float x1=bR[i], y1=fmaf(pf[0],x1,dpR[0]); dpR[0]=fmaf(-pf[3],y1,fmaf(pf[1],x1,dpR[1])); dpR[1]=fmaf(pf[2],x1,-pf[4]*y1); bR[i]=y1;
                }
            } else if (em==3) {
                for(int i=0;i<512;i++){
                    float w0=bL[i]-pf[3]*dpL[0]-pf[4]*dpL[1]; bL[i]=pf[0]*w0+pf[1]*dpL[0]+pf[2]*dpL[1]; dpL[1]=dpL[0]; dpL[0]=w0;
                    float w1=bR[i]-pf[3]*dpR[0]-pf[4]*dpR[1]; bR[i]=pf[0]*w1+pf[1]*dpR[0]+pf[2]*dpR[1]; dpR[1]=dpR[0]; dpR[0]=w1;
                }
            } else {
                for(int i=0;i<512;i++){
                    float x0=bL[i], y0=pf[0]*x0+pf[1]*xhL[0]+pf[2]*xhL[1]-pf[3]*yhL[0]-pf[4]*yhL[1]; xhL[1]=xhL[0]; xhL[0]=x0; yhL[1]=yhL[0]; yhL[0]=y0; bL[i]=y0;
                    float x1=bR[i], y1=pf[0]*x1+pf[1]*xhR[0]+pf[2]*xhR[1]-pf[3]*yhR[0]-pf[4]*yhR[1]; xhR[1]=xhR[0]; xhR[0]=x1; yhR[1]=yhR[0]; yhR[0]=y1; bR[i]=y1;
                }
            }
            float sf=sfs[b], inv_sf=1.0f/sf;
            for(int i=0;i<512;i++){float uL=bL[i]*sf;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=bR[i]*sf;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; bL[i]=uL; bR[i]=uR;}
            vDSP_vpoly(sat_poly,1,bL,1,bL,1,512,3); vDSP_vpoly(sat_poly,1,bR,1,bR,1,512,3);
            for(int i=0;i<512;i++){bL[i]*=inv_sf; bR[i]*=inv_sf;}
            if (em==0) {
                vDSP_biquad(sb1, dbL, bL, 1, bL, 1, 512);
                vDSP_biquad(sb1, dbR, bR, 1, bR, 1, 512);
            } else if (em==1) {
                float pL[514], pR[514], qL[514], qR[514];
                pL[0]=xh2L[0]; pL[1]=xh2L[1]; memcpy(pL+2,bL,512*4); xh2L[0]=pL[512]; xh2L[1]=pL[513];
                pR[0]=xh2R[0]; pR[1]=xh2R[1]; memcpy(pR+2,bR,512*4); xh2R[0]=pR[512]; xh2R[1]=pR[513];
                qL[0]=yh2L[0]; qL[1]=yh2L[1]; qR[0]=yh2R[0]; qR[1]=yh2R[1];
                vDSP_deq22(pL, 1, bf, qL, 1, 512); vDSP_deq22(pR, 1, bf, qR, 1, 512);
                yh2L[0]=qL[512]; yh2L[1]=qL[513]; yh2R[0]=qR[512]; yh2R[1]=qR[513];
                memcpy(bL, qL+2, 512*4); memcpy(bR, qR+2, 512*4);
            } else if (em==2) {
                for(int i=0;i<512;i++){
                    float x0=bL[i], y0=fmaf(bf[0],x0,dbL[0]); dbL[0]=fmaf(-bf[3],y0,fmaf(bf[1],x0,dbL[1])); dbL[1]=fmaf(bf[2],x0,-bf[4]*y0); bL[i]=y0;
                    float x1=bR[i], y1=fmaf(bf[0],x1,dbR[0]); dbR[0]=fmaf(-bf[3],y1,fmaf(bf[1],x1,dbR[1])); dbR[1]=fmaf(bf[2],x1,-bf[4]*y1); bR[i]=y1;
                }
            } else if (em==3) {
                for(int i=0;i<512;i++){
                    float w0=bL[i]-bf[3]*dbL[0]-bf[4]*dbL[1]; bL[i]=bf[0]*w0+bf[1]*dbL[0]+bf[2]*dbL[1]; dbL[1]=dbL[0]; dbL[0]=w0;
                    float w1=bR[i]-bf[3]*dbR[0]-bf[4]*dbR[1]; bR[i]=bf[0]*w1+bf[1]*dbR[0]+bf[2]*dbR[1]; dbR[1]=dbR[0]; dbR[0]=w1;
                }
            } else {
                for(int i=0;i<512;i++){
                    float x0=bL[i], y0=bf[0]*x0+bf[1]*xh2L[0]+bf[2]*xh2L[1]-bf[3]*yh2L[0]-bf[4]*yh2L[1]; xh2L[1]=xh2L[0]; xh2L[0]=x0; yh2L[1]=yh2L[0]; yh2L[0]=y0; bL[i]=y0;
                    float x1=bR[i], y1=bf[0]*x1+bf[1]*xh2R[0]+bf[2]*xh2R[1]-bf[3]*yh2R[0]-bf[4]*yh2R[1]; xh2R[1]=xh2R[0]; xh2R[0]=x1; yh2R[1]=yh2R[0]; yh2R[0]=y1; bR[i]=y1;
                }
            }
            for(int i=0;i<512;i++){
                double e0=(double)bL[i]-(double)ref[(pos+i)*2], e1=(double)bR[i]-(double)ref[(pos+i)*2+1];
                err2+=e0*e0+e1*e1;
                if(f2u(bL[i])!=f2u(ref[(pos+i)*2]))diffs++;
                if(f2u(bR[i])!=f2u(ref[(pos+i)*2+1]))diffs++;
            }
        }
        printf("Engine %-15s: diffs=%6zu/122880  SNR=%.2f dB\n", enames[em], diffs, 10.0*log10(sig2/(err2+1e-30)));
    }
    return 0;
}
