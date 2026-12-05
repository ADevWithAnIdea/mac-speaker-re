#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Test refining TP_P18_K[0..11] and TP_P38_K[0..11] (+-4 ULP) jointly on:
 *  - system_sounds LF lim_only TP=1 blk 187..190 (where ALL 71 diffs live!)
 *  - LOUD multi-tone (16,384 frames, lim_only TP=1, heavy peak limiting across all 4 phases!)
 * Compare BOTH P=12 (IF=-1) AND P=16 (lz=4, IF=+1)!
 */
static float *load_f32(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = (float *)malloc((size_t)sz); fread(p, 1, (size_t)sz, f); fclose(f); *out_n = (size_t)sz / 4; return p;
}

static void run_lim_tp(const float *in2, float *out2, size_t nf, const uint32_t p18u[12], const uint32_t p38u[12], int use_p16) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    float T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    int L = 24, H = 74;
    float w_hs[24];
    double sw = 0; for (int k=0;k<24;k++) sw += sin(M_PI*(k+1)/25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k=0;k<24;k++) w_hs[k] = (float)sin(M_PI*(k+1)/25.0) * inv_sw;

    float tp[4][16] = {{0}};
    if (!use_p16) {
        for (int m=0;m<12;m++) {
            tp[0][m] = u2f(p18u[11-m]);
            tp[1][m] = u2f(p38u[11-m]);
            tp[2][m] = u2f(p38u[m]);
            tp[3][m] = u2f(p18u[m]);
        }
    } else {
        /* F = [h11..h0, 0,0,0,0] with IF=+1 (matched bs==16 and mod16 sign!) */
        for (int m=0;m<12;m++) {
            tp[0][m] = u2f(p18u[m]);
            tp[1][m] = u2f(p38u[m]);
            tp[2][m] = u2f(p38u[11-m]);
            tp[3][m] = u2f(p18u[11-m]);
        }
    }
    float tp_hist[2][15] = {{0}};
    float dL[24]={0}, dR[24]={0}; int dpos=0;
    float g_ring[74]; for(int i=0;i<74;i++) g_ring[i]=1.0f;
    int gpos=0;
    float g_hist[23]; for(int i=0;i<23;i++) g_hist[i]=1.0f;
    int idle=0;
    int hist_len = use_p16 ? 15 : 11;

    for (size_t pos=0; pos<nf; pos+=512) {
        size_t n = (nf-pos<512)?(nf-pos):512;
        float bL[512], bR[512], pk[512];
        int active=0;
        for(size_t i=0;i<n;i++){
            bL[i]=in2[(pos+i)*2]; bR[i]=in2[(pos+i)*2+1];
            float al=fabsf(bL[i]), ar=fabsf(bR[i]), p=al>ar?al:ar;
            pk[i]=p; if(p>T_eff) active=1;
        }
        float *chs[2]={bL, bR};
        for(int c=0;c<2;c++){
            float pad[560]={0}, out[512];
            memcpy(pad, tp_hist[c], (size_t)hist_len*4);
            memcpy(pad+hist_len, chs[c], n*4);
            memcpy(tp_hist[c], pad+n, (size_t)hist_len*4);
            for(int p=0;p<4;p++){
                if (!use_p16) vDSP_conv(pad, 1, tp[p]+11, -1, out, 1, n, 12);
                else vDSP_conv(pad + 4, 1, tp[p], 1, out, 1, n, 16);
                for(size_t i=0;i<n;i++){
                    float a=fabsf(out[i]);
                    if(a>pk[i]){pk[i]=a; if(a>T_eff)active=1;}
                }
            }
        }
        for(size_t i=0;i<n;i++){
            float oL=dL[dpos], oR=dR[dpos]; dL[dpos]=bL[i]; dR[dpos]=bR[i];
            if(++dpos==L) dpos=0;
            bL[i]=oL; bR[i]=oR;
            if(!active && (fabsf(oL)>T_eff || fabsf(oR)>T_eff)) active=1;
        }
        if (active || idle < 2) {
            float gh[512+23], gsm[512];
            memcpy(gh, g_hist, 23*4);
            for(size_t i=0;i<n;i++){
                float gi = (pk[i]>T_eff)?(T_eff/pk[i]):1.0f;
                g_ring[gpos]=gi; if(++gpos==H) gpos=0;
                float gm=1.0f; for(int k=0;k<H;k++) if(g_ring[k]<gm) gm=g_ring[k];
                gh[23+i]=gm;
            }
            memcpy(g_hist, gh+n, 23*4);
            vDSP_conv(gh, 1, w_hs+23, -1, gsm, 1, n, 24);
            float mg=1.0f;
            for(size_t i=0;i<n;i++){ float g=gsm[i]; if(g<mg)mg=g; bL[i]*=g; bR[i]*=g; }
            if(mg<0.99f) idle=1; else if(idle<2) idle++;
        }
        for(size_t i=0;i<n;i++){ out2[(pos+i)*2]=bL[i]; out2[(pos+i)*2+1]=bR[i]; }
    }
}

static void score_pair(const float *ref, const float *out, size_t n2, int *nd, int *mu, double *err2) {
    int d=0, m=0; double e2=0;
    for(size_t i=0;i<n2;i++){
        uint32_t ux=f2u(ref[i]), uy=f2u(out[i]);
        if(ux!=uy){
            d++;
            int32_t ix=(ux&0x80000000u)?-(int32_t)(ux&0x7fffffffu):(int32_t)ux;
            int32_t iy=(uy&0x80000000u)?-(int32_t)(uy&0x7fffffffu):(int32_t)uy;
            int u=abs(ix-iy); if(u>m)m=u;
            double e=(double)out[i]-(double)ref[i]; e2+=e*e;
        }
    }
    *nd=d; *mu=m; *err2=e2;
}

int main(void) {
    size_t nl=0, nr=0, nsb=0, nsbr=0;
    float *loud_in  = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_loud_in.f32", &nl);
    float *loud_ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_loud_ref.f32", &nr);
    float *b188_in  = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_b188_in.f32", &nsb);
    float *b188_ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_b188_ref.f32", &nsbr);
    float *outL = malloc(nl*4), *outB = malloc(nsb*4);

    const float p18_init[12] = {
        -0.0089850520f,  0.0161201730f, -0.0288049400f,  0.0515317510f,
        -0.1107269770f,  1.0523042679f,  0.1486490970f, -0.0643485110f,
         0.0359400550f, -0.0212733970f,  0.0118919110f,  0.0018498190f
    };
    const float p38_init[12] = {
        -0.0204806120f,  0.0358079229f, -0.0630272933f,  0.1099342965f,
        -0.2168296041f,  0.8440631978f,  0.5034253087f, -0.1802288757f,
         0.0964567931f, -0.0560242219f,  0.0317118381f, -0.0315797272f
    };

    for (int use_p16=0; use_p16<2; use_p16++) {
        uint32_t p18u[12], p38u[12];
        for(int i=0;i<12;i++){ p18u[i]=f2u(p18_init[i]); p38u[i]=f2u(p38_init[i]); }
        int ndL, muL, ndB, muB; double eL, eB;
        run_lim_tp(loud_in, outL, nl/2, p18u, p38u, use_p16); score_pair(loud_ref, outL, nl, &ndL, &muL, &eL);
        run_lim_tp(b188_in, outB, nsb/2, p18u, p38u, use_p16); score_pair(b188_ref, outB, nsb, &ndB, &muB, &eB);
        double best_cost = eL + 10.0*eB;
        printf("\n=== use_p16=%d INIT: LOUD nd=%4d mu=%d (e=%.2e) | b188 nd=%3d mu=%d (e=%.2e) ===\n",
               use_p16, ndL, muL, eL, ndB, muB, eB);

        for (int round=0; round<4; round++) {
            int imp=0;
            for (int which=0; which<2; which++) {
                uint32_t *arr = which ? p38u : p18u;
                for (int j=0; j<12; j++) {
                    uint32_t orig=arr[j], bv=orig;
                    for (int d=-5; d<=5; d++) {
                        if (!d) continue;
                        arr[j] = orig + (uint32_t)d;
                        int dL2, mL2, dB2, mB2; double eL2, eB2;
                        run_lim_tp(loud_in, outL, nl/2, p18u, p38u, use_p16); score_pair(loud_ref, outL, nl, &dL2, &mL2, &eL2);
                        run_lim_tp(b188_in, outB, nsb/2, p18u, p38u, use_p16); score_pair(b188_ref, outB, nsb, &dB2, &mB2, &eB2);
                        double cost = eL2 + 10.0*eB2;
                        if (cost < best_cost) { best_cost=cost; bv=arr[j]; ndL=dL2; muL=mL2; eL=eL2; ndB=dB2; muB=mB2; eB=eB2; imp=1; }
                    }
                    arr[j] = bv;
                }
            }
            printf("  R%d: LOUD nd=%4d mu=%d (e=%.2e) | b188 nd=%3d mu=%d (e=%.2e)\n", round, ndL, muL, eL, ndB, muB, eB);
            if (!imp) break;
        }
        printf("  Final P18 hex:"); for(int i=0;i<12;i++) printf(" 0x%08x", p18u[i]); printf("\n");
        printf("  Final P38 hex:"); for(int i=0;i<12;i++) printf(" 0x%08x", p38u[i]); printf("\n");
    }
    return 0;
}
