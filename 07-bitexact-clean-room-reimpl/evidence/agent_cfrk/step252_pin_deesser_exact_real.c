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

/* First: evaluate SNR/diffs of 10-float (pre[5], post[5]) on 64k samples of system_sounds HF sat0 de12
 * Wait: even better! Use blocks 0..40 (20,480 frames) where s_db == 0 or -5 (known EXACT sf!) */
static double eval_pair(const float *hL, const float *hR, const float *ref, const float *sfs, int nblk,
                        const uint32_t pre_u[5], const uint32_t post_u[5], size_t *out_diffs) {
    double p2[10], b2[10];
    for(int i=0;i<5;i++){ p2[i]=p2[5+i]=(double)u2f(pre_u[i]); b2[i]=b2[5+i]=(double)u2f(post_u[i]); }
    vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(p2, 1, 2);
    vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(b2, 1, 2);
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    size_t diffs = 0; double err2 = 0;
    for (int b=0; b<nblk; b++) {
        size_t pos = (size_t)b*512;
        float bL[512], bR[512];
        memcpy(bL, hL+pos, 512*4); memcpy(bR, hR+pos, 512*4);
        const float *i1[2]={bL,bR}; float *o1[2]={bL,bR}; vDSP_biquadm(sp,i1,1,o1,1,512);
        float sf = sfs[b], inv_sf = 1.0f/sf;
        for(int i=0;i<512;i++){float uL=bL[i]*sf;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=bR[i]*sf;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; bL[i]=uL; bR[i]=uR;}
        vDSP_vpoly(sat_poly,1,bL,1,bL,1,512,3); vDSP_vpoly(sat_poly,1,bR,1,bR,1,512,3);
        for(int i=0;i<512;i++){bL[i]*=inv_sf; bR[i]*=inv_sf;}
        const float *i2[2]={bL,bR}; float *o2[2]={bL,bR}; vDSP_biquadm(sb,i2,1,o2,1,512);
        for(int i=0;i<512;i++){
            double e0=(double)bL[i]-(double)ref[(pos+i)*2], e1=(double)bR[i]-(double)ref[(pos+i)*2+1];
            err2 += e0*e0 + e1*e1;
            if(f2u(bL[i])!=f2u(ref[(pos+i)*2])) diffs++;
            if(f2u(bR[i])!=f2u(ref[(pos+i)*2+1])) diffs++;
        }
    }
    vDSP_biquadm_DestroySetup(sp); vDSP_biquadm_DestroySetup(sb);
    if (out_diffs) *out_diffs = diffs;
    return err2;
}

int main(void) {
    size_t n4=0, nr=0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de12.f32", &nr);
    size_t nf = n4/4;
    float *hL=malloc(nf*4), *hR=malloc(nf*4);
    for (size_t i=0;i<nf;i++){ hL[i]=in4[4*i+2]; hR[i]=in4[4*i+3]; }

    /* Precompute sfs for first 120 blocks (all silence or loud transients!) */
    int nblk = 120;
    float sfs[120];
    double det_c[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        float w0=(float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0), sw=sinf(w0), sp=(float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
        float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
        float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
        for(int ch=0;ch<2;ch++){det_c[s*10+ch*5]=b0f;det_c[s*10+ch*5+1]=b1f;det_c[s*10+ch*5+2]=b0f;det_c[s*10+ch*5+3]=a1f;det_c[s*10+ch*5+4]=a2f;}
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float D = 0.0f; const double ONE = (double)(1.0f+1e-6f);
    double sig2 = 0;
    for(int b=0;b<nblk;b++){
        size_t pos=(size_t)b*512;
        float bpL[512], bpR[512]; const float *di[2]={hL+pos,hR+pos}; float *do_[2]={bpL,bpR};
        vDSP_biquadm(det,di,1,do_,1,512);
        float eL,eR,bL,bR; vDSP_svesq(hL+pos,1,&eL,512); vDSP_svesq(hR+pos,1,&eR,512); vDSP_svesq(bpL,1,&bL,512); vDSP_svesq(bpR,1,&bR,512);
        float rf=sqrtf((eL+eR)/1024.0f), rb=sqrtf((bL+bR)/1024.0f);
        float d=20.0f*log10f(rb/(rf+1e-6f)+1e-6f); float r=expf(-512.0f/4800.0f);
        D=fmaf(1.0f-r,d-D,D);
        float s_db=0.5f*(D+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        sfs[b]=(float)(pow(10.0,(double)s_db/20.0)*ONE);
        for(int i=0;i<512;i++){double r0=ref[(pos+i)*2], r1=ref[(pos+i)*2+1]; sig2+=r0*r0+r1*r1;}
    }

    /* Start from dm=0 (exact double 3pt) */
    uint32_t post_u[5] = {0x40251ee4u, 0xbfc94309u, 0xbe35e2f6u, 0xbee14fd7u, 0x3e8a4959u};
    uint32_t pre_u[5]  = {0x3ec672e7u, 0xbe2ea8e0u, 0x3dd66596u, 0xbf1c042du, 0xbd8cff2cu};
    size_t diffs = 0;
    double best_e = eval_pair(hL, hR, ref, sfs, nblk, pre_u, post_u, &diffs);
    printf("Init: diffs=%zu/%d  SNR=%.2f dB\n", diffs, nblk*1024, 10.0*log10(sig2/(best_e+1e-30)));

    /* Coordinate descent over all 10 uint32_t coefficients (+-8 ULP, then +-1 ULP)! */
    for (int round=0; round<6; round++) {
        int improved = 0;
        for (int idx=0; idx<10; idx++) {
            uint32_t *arr = (idx < 5) ? post_u : pre_u;
            int j = idx % 5;
            uint32_t orig = arr[j], best_v = orig;
            int step = (round < 2) ? 6 : 2;
            for (int d=-step; d<=step; d++) {
                if (d == 0) continue;
                arr[j] = orig + (uint32_t)d;
                size_t dd = 0;
                double e = eval_pair(hL, hR, ref, sfs, nblk, pre_u, post_u, &dd);
                if (e < best_e) { best_e = e; best_v = arr[j]; diffs = dd; improved = 1; }
            }
            arr[j] = best_v;
        }
        printf("Round %d: diffs=%zu/%d  SNR=%.2f dB | post=%08x %08x %08x %08x %08x | pre=%08x %08x %08x %08x %08x\n",
               round, diffs, nblk*1024, 10.0*log10(sig2/(best_e+1e-30)),
               post_u[0], post_u[1], post_u[2], post_u[3], post_u[4],
               pre_u[0], pre_u[1], pre_u[2], pre_u[3], pre_u[4]);
        if (!improved) break;
    }
    return 0;
}
