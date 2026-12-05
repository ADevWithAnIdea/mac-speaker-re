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

static double eval_10(const float *hL, const float *hR, const float *ref,
                      const uint32_t pre_u[5], const uint32_t post_u[5], size_t *out_diffs) {
    double p2[10], b2a[10];
    for(int i=0;i<5;i++){p2[i]=p2[5+i]=(double)u2f(pre_u[i]); b2a[i]=b2a[5+i]=(double)u2f(post_u[i]);}
    vDSP_biquadm_Setup sp=vDSP_biquadm_CreateSetup(p2,1,2), sb=vDSP_biquadm_CreateSetup(b2a,1,2);
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0};
    float sf=u2f(0x3f800008u), inv_sf=1.0f/sf;
    size_t diffs=0; double err2=0;
    for(int b=0;b<15;b++){
        size_t pos=(size_t)b*512;
        float bL[512], bR[512]; memcpy(bL,hL+pos,512*4); memcpy(bR,hR+pos,512*4);
        const float *i1[2]={bL,bR}; float *o1[2]={bL,bR}; vDSP_biquadm(sp,i1,1,o1,1,512);
        for(int i=0;i<512;i++){bL[i]*=sf; bR[i]*=sf;}
        vDSP_vpoly(sat_poly,1,bL,1,bL,1,512,3); vDSP_vpoly(sat_poly,1,bR,1,bR,1,512,3);
        for(int i=0;i<512;i++){bL[i]*=inv_sf; bR[i]*=inv_sf;}
        const float *i2[2]={bL,bR}; float *o2[2]={bL,bR}; vDSP_biquadm(sb,i2,1,o2,1,512);
        if (b >= 5) {
            for(int i=0;i<512;i++){
                double e0=(double)bL[i]-(double)ref[(pos+i)*2], e1=(double)bR[i]-(double)ref[(pos+i)*2+1];
                err2 += e0*e0 + e1*e1;
                if(f2u(bL[i])!=f2u(ref[(pos+i)*2])) diffs++;
                if(f2u(bR[i])!=f2u(ref[(pos+i)*2+1])) diffs++;
            }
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
    double sig2 = 0;
    for(int b=5;b<15;b++) for(int i=0;i<512;i++){double r0=ref[(b*512+i)*2],r1=ref[(b*512+i)*2+1]; sig2+=r0*r0+r1*r1;}

    uint32_t post_u[5] = {0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd9u, 0x3e8a4959u};
    double b0=u2f(post_u[0]), b1=u2f(post_u[1]), b2=u2f(post_u[2]), a1=u2f(post_u[3]), a2=u2f(post_u[4]);
    uint32_t pre_u[5] = {f2u((float)(1.0/b0)), f2u((float)(a1/b0)), f2u((float)(a2/b0)), f2u((float)(b1/b0)), f2u((float)(b2/b0))};

    size_t diffs=0;
    double best_e = eval_10(hL, hR, ref, pre_u, post_u, &diffs);
    printf("Start: diffs=%5zu/10240 SNR=%.2f dB\n", diffs, 10.0*log10(sig2/(best_e+1e-30)));

    /* Alternate: coupled post moves AND individual pre moves! */
    for (int round=0; round<8; round++) {
        int imp = 0;
        /* 1. Individual pre[0..4] moves */
        for (int j=0; j<5; j++) {
            uint32_t orig = pre_u[j], bv = orig;
            for (int d=-3; d<=3; d++) {
                if (!d) continue;
                pre_u[j] = orig + (uint32_t)d;
                size_t dd=0; double e = eval_10(hL, hR, ref, pre_u, post_u, &dd);
                if (e < best_e) { best_e = e; bv = pre_u[j]; diffs = dd; imp = 1; }
            }
            pre_u[j] = bv;
        }
        /* 2. Individual post[0..4] moves */
        for (int j=0; j<5; j++) {
            uint32_t orig = post_u[j], bv = orig;
            for (int d=-3; d<=3; d++) {
                if (!d) continue;
                post_u[j] = orig + (uint32_t)d;
                size_t dd=0; double e = eval_10(hL, hR, ref, pre_u, post_u, &dd);
                if (e < best_e) { best_e = e; bv = post_u[j]; diffs = dd; imp = 1; }
            }
            post_u[j] = bv;
        }
        /* 3. Coupled (post[j] +d, pre[mirror] +-d) */
        const int map_pre[5] = {0, 3, 4, 1, 2};
        for (int j=0; j<5; j++) {
            uint32_t op = post_u[j], oq = pre_u[map_pre[j]];
            uint32_t bp = op, bq = oq;
            for (int dp=-2; dp<=2; dp++)
            for (int dq=-2; dq<=2; dq++) {
                if (!dp && !dq) continue;
                post_u[j] = op + (uint32_t)dp;
                pre_u[map_pre[j]] = oq + (uint32_t)dq;
                size_t dd=0; double e = eval_10(hL, hR, ref, pre_u, post_u, &dd);
                if (e < best_e) { best_e = e; bp = post_u[j]; bq = pre_u[map_pre[j]]; diffs = dd; imp = 1; }
            }
            post_u[j] = bp; pre_u[map_pre[j]] = bq;
        }
        printf("R%d: diffs=%5zu/10240 SNR=%.2f dB | post=%08x %08x %08x %08x %08x | pre=%08x %08x %08x %08x %08x\n",
               round, diffs, 10.0*log10(sig2/(best_e+1e-30)),
               post_u[0], post_u[1], post_u[2], post_u[3], post_u[4],
               pre_u[0], pre_u[1], pre_u[2], pre_u[3], pre_u[4]);
        if (!imp || diffs == 0) break;
    }
    return 0;
}
