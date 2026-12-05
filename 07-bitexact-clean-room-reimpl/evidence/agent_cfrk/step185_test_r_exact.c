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
    /* Print candidate r values for n=512 */
    float r_expf = expf(-512.0f / 4800.0f);
    float r_expd = (float)exp(-512.0 / 4800.0);
    float r_1s   = expf(-1.0f / 4800.0f);
    float r_powf = powf(r_1s, 512.0f);
    float r_mul  = expf(-512.0f * (1.0f / 4800.0f));
    float r_sr   = expf(-512.0f / (0.1f * 48000.0f));
    float r_tau  = expf(-((512.0f / 48000.0f) / 0.1f));
    printf("r_expf = %08x (%.10f)\n", f2u(r_expf), r_expf);
    printf("r_expd = %08x (%.10f)\n", f2u(r_expd), r_expd);
    printf("r_powf = %08x (%.10f)  [r_1s=%08x]\n", f2u(r_powf), r_powf, f2u(r_1s));
    printf("r_mul  = %08x (%.10f)\n", f2u(r_mul), r_mul);
    printf("r_sr   = %08x (%.10f)\n", f2u(r_sr), r_sr);
    printf("r_tau  = %08x (%.10f)\n", f2u(r_tau), r_tau);

    size_t n4 = 0, nr = 0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nr);
    size_t nf = n4 / 4;
    int nblk = (int)((nf + 511) / 512);
    float *xL = malloc(nf*4), *xR = malloc(nf*4);
    for (size_t i = 0; i < nf; i++) { xL[i] = in4[4*i+2]; xR[i] = in4[4*i+3]; }

    /* Setup vDSP_biquadm (double bilinear) */
    double det_c[30];
    const float fcs[3]={7000.0f,7000.0f,13000.0f}; const int ords[3]={4,4,2}, ks[3]={0,1,0}, ishps[3]={1,1,0};
    for (int s=0;s<3;s++) {
        double K=tan(M_PI*fcs[s]/48000.0), K2=K*K, c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        for (int ch=0;ch<2;ch++) { det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0; det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2; }
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float *bpL = malloc(nf*4), *bpR = malloc(nf*4);
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t n = (nf - pos < 512) ? (nf - pos) : 512;
        const float *ins[2] = {xL+pos, xR+pos}; float *outs[2] = {bpL+pos, bpR+pos};
        vDSP_biquadm(det, ins, 1, outs, 1, n);
    }

    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);

    /* Extract exact sf_or_u[b] */
    uint32_t *sf_or_u = calloc((size_t)nblk, 4);
    float *rf_arr = malloc((size_t)nblk * 4), *rb_arr = malloc((size_t)nblk * 4);
    float Df0 = 0.0f;
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512, n = (nf - pos < 512) ? (nf - pos) : 512;
        float eL=0, eR=0, b1=0, b2=0;
        vDSP_svesq(xL+pos,1,&eL,n); vDSP_svesq(xR+pos,1,&eR,n);
        vDSP_svesq(bpL+pos,1,&b1,n); vDSP_svesq(bpR+pos,1,&b2,n);
        rf_arr[b] = sqrtf((eL+eR)/(float)(2*n)); rb_arr[b] = sqrtf((b1+b2)/(float)(2*n));
        float rat = rb_arr[b]/(rf_arr[b]+1e-6f)+1e-6f, one=1.0f, d_f=0;
        vDSP_vdbcon(&rat,1,&one,&d_f,1,1,1);
        float r = expf(-(float)n/4800.0f);
        Df0 = fmaf(1.0f-r, d_f-Df0, Df0);
        float s_db = 0.5f*(Df0+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf0 = (float)(pow(10.0, (double)s_db/20.0)*(double)(1.0f+1e-6f));
        for (int du = -12; du <= 12; du++) {
            float sf = u2f(f2u(sf0)+(uint32_t)du), inv_sf = 1.0f/sf;
            float wL[512], wR[512];
            for (size_t i=0;i<n;i++) {
                float uL=xL[pos+i]*sf; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                float uR=xR[pos+i]*sf; if(uR>sat_clamp)uR=sat_clamp; else if(uR<-sat_clamp)uR=-sat_clamp;
                wL[i]=uL; wR[i]=uR;
            }
            vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
            int bd = 0;
            for (size_t i=0;i<n;i++) if (f2u(wL[i]*inv_sf)!=f2u(ref[(pos+i)*2]) || f2u(wR[i]*inv_sf)!=f2u(ref[(pos+i)*2+1])) { bd=1; break; }
            if (!bd) { sf_or_u[b] = f2u(sf); break; }
        }
    }

    /* Sweep dr in -10..+30 ULP around r_expf, and test BOTH sf=powf*(1+1e-6f) and sf=double pow*(double)(1+1e-6f) */
    for (int sfm = 0; sfm < 2; sfm++) {
      for (int dbm = 0; dbm < 2; dbm++) {
        printf("\n=== sfm=%d (%s), dbm=%d (%s) ===\n", sfm, sfm?"powf":"dpow", dbm, dbm?"20*log10(d)":"vdbcon");
        for (int dr = -4; dr <= 16; dr++) {
            float Df = 0.0f;
            int miss = 0, pos_m = 0, neg_m = 0;
            for (int b = 0; b < nblk; b++) {
                size_t pos = (size_t)b * 512, n = (nf - pos < 512) ? (nf - pos) : 512;
                float d_f = 0;
                if (dbm == 0) {
                    float rat = rb_arr[b]/(rf_arr[b]+1e-6f)+1e-6f, one=1.0f;
                    vDSP_vdbcon(&rat,1,&one,&d_f,1,1,1);
                } else {
                    d_f = (float)(20.0 * log10((double)rb_arr[b]/((double)rf_arr[b]+1e-6)+1e-6));
                }
                float r = u2f(f2u(expf(-(float)n/4800.0f)) + (uint32_t)dr);
                Df = fmaf(1.0f-r, d_f-Df, Df);
                float s_db = 0.5f*(Df+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
                float sf = sfm ? (powf(10.0f, s_db/20.0f)*(1.0f+1e-6f))
                               : (float)(pow(10.0, (double)s_db/20.0)*(double)(1.0f+1e-6f));
                int du = (int)f2u(sf) - (int)sf_or_u[b];
                if (du != 0) { miss++; if (du > 0) pos_m++; else neg_m++; }
            }
            printf("  dr=%+3d (r=%08x): miss=%3d (+:%2d -:%2d)\n", dr, f2u(r_expf)+(uint32_t)dr, miss, pos_m, neg_m);
        }
      }
    }
    return 0;
}
