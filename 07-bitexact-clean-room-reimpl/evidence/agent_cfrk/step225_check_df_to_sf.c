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

    /* Extract exact sf_or for every block where cnt == 1 and sf_or is strictly between -5dB and 0dB */
    uint32_t *sf_or_u = calloc((size_t)nblk, 4);
    int *sf_or_cnt = calloc((size_t)nblk, sizeof(int));
    float *eL_a=malloc(nblk*4), *eR_a=malloc(nblk*4), *bL_a=malloc(nblk*4), *bR_a=malloc(nblk*4);
    float Df0 = 0.0f;
    for (int b=0;b<nblk;b++) {
        size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
        vDSP_svesq(xL+pos,1,&eL_a[b],n); vDSP_svesq(xR+pos,1,&eR_a[b],n);
        vDSP_svesq(bpL+pos,1,&bL_a[b],n); vDSP_svesq(bpR+pos,1,&bR_a[b],n);
        float rf=sqrtf((eL_a[b]+eR_a[b])/(float)(2*n)), rb=sqrtf((bL_a[b]+bR_a[b])/(float)(2*n));
        float d_f = (float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
        float r=expf(-(float)n/4800.0f); Df0=fmaf(1.0f-r,d_f-Df0,Df0);
        float s_db=0.5f*(Df0+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf0=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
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
            if (!bd) { if(!sf_or_cnt[b]) sf_or_u[b]=f2u(sf); sf_or_cnt[b]++; }
        }
    }

    /* Check: for EVERY transition block (sf_or strictly between 0x3f0ff5a3 and 0x3f800008, cnt==1),
     * how far is D_req from the NEAREST float32 value?! */
    int n_trans = 0, near_f32 = 0, mid_f32 = 0;
    double sum_abs_frac = 0.0;
    for (int b=0; b<nblk; b++) {
        if (sf_or_cnt[b] == 1 && sf_or_u[b] > 0x3f0ff5a3u && sf_or_u[b] < 0x3f800008u) {
            double D_req = 2.0 * (20.0 * log10((double)u2f(sf_or_u[b]) / (double)(1.0f+1e-6f))) - 30.0;
            float D_f32 = (float)D_req;
            double ulp = (double)(u2f(f2u(D_f32)+1) - D_f32); /* negative, take abs */
            if (ulp < 0) ulp = -ulp;
            double frac = fabs(D_req - (double)D_f32) / ulp; /* in [0, 0.5] */
            n_trans++;
            sum_abs_frac += frac;
            if (frac < 0.25) near_f32++; else mid_f32++;
        }
    }
    printf("Transition blocks (cnt==1): %d | near f32 (<0.25 ULP): %d | mid (0.25..0.5 ULP): %d | avg frac=%.4f (uniform=0.25, quantized_f32~0.14)\n",
           n_trans, near_f32, mid_f32, sum_abs_frac / n_trans);

    /* Now check the SAME test for:
     * (A) D_req quantized as float32 D in [-40, -30]
     * (B) s_db_req = 0.5*(D_req + 30) quantized as float32 in [-5, 0]
     * (C) D_req + 40 in [0, 10]
     * (D) D_req / 20 in [-2, -1.5]
     * (E) D_req * ln(10)/20 (natural log ratio)
     */
    double s_A=0, s_B=0, s_C=0, s_D=0, s_E=0;
    for (int b=0; b<nblk; b++) {
        if (sf_or_cnt[b] == 1 && sf_or_u[b] > 0x3f0ff5a3u && sf_or_u[b] < 0x3f800008u) {
            double D_req = 2.0 * (20.0 * log10((double)u2f(sf_or_u[b]) / (double)(1.0f+1e-6f))) - 30.0;
            double vals[5] = { D_req, 0.5*(D_req+30.0), D_req+40.0, D_req/20.0, D_req*log(10.0)/20.0 };
            double *sums[5] = { &s_A, &s_B, &s_C, &s_D, &s_E };
            for (int k=0;k<5;k++) {
                float f = (float)vals[k];
                double ulp = fabs((double)u2f(f2u(f)+1) - (double)f);
                *sums[k] += fabs(vals[k] - (double)f) / ulp;
            }
        }
    }
    printf("Avg frac to f32 grid: D=%.4f  s_db=%.4f  D+40=%.4f  D/20=%.4f  ln_ratio=%.4f\n",
           s_A/n_trans, s_B/n_trans, s_C/n_trans, s_D/n_trans, s_E/n_trans);

    /* Wait: also test whether sf_or can be produced from float32 Df_exact = (float)D_req! */
    int exact_from_f32_D = 0, exact_from_f32_D_powf = 0, exact_from_f32_D_expf = 0;
    for (int b=0; b<nblk; b++) {
        if (sf_or_cnt[b] == 1 && sf_or_u[b] > 0x3f0ff5a3u && sf_or_u[b] < 0x3f800008u) {
            double D_req = 2.0 * (20.0 * log10((double)u2f(sf_or_u[b]) / (double)(1.0f+1e-6f))) - 30.0;
            float Df = (float)D_req;
            float s_db = 0.5f*(Df + 30.0f);
            float sf1 = (float)(pow(10.0, (double)s_db/20.0) * (double)(1.0f+1e-6f));
            float sf2 = powf(10.0f, s_db/20.0f) * (1.0f+1e-6f);
            float sf3 = expf(s_db * 0.11512925464970229f) * (1.0f+1e-6f);
            if (f2u(sf1) == sf_or_u[b]) exact_from_f32_D++;
            if (f2u(sf2) == sf_or_u[b]) exact_from_f32_D_powf++;
            if (f2u(sf3) == sf_or_u[b]) exact_from_f32_D_expf++;
        }
    }
    printf("Exact match from nearest f32 D: dpow=%d/%d  powf=%d/%d  expf=%d/%d\n",
           exact_from_f32_D, n_trans, exact_from_f32_D_powf, n_trans, exact_from_f32_D_expf, n_trans);
    return 0;
}
