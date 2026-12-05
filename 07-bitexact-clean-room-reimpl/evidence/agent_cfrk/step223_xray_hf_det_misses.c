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

    /* Double bilinear coeffs -> vDSP_biquadm(3, 2) high-Q first */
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

    /* Extract exact oracle sf per block (and count how many blocks have unique sf) */
    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);
    uint32_t *sf_or_u = calloc((size_t)nblk, 4);
    int *sf_or_cnt = calloc((size_t)nblk, sizeof(int));
    float *eL_a=malloc(nblk*4), *eR_a=malloc(nblk*4), *bL_a=malloc(nblk*4), *bR_a=malloc(nblk*4);
    float *rmsL_a=malloc(nblk*4), *rmsR_a=malloc(nblk*4), *brmsL_a=malloc(nblk*4), *brmsR_a=malloc(nblk*4);
    float *pk_a=malloc(nblk*4);

    float Df0 = 0.0f;
    int zero_sf_cnt = 0;
    for (int b=0;b<nblk;b++) {
        size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
        vDSP_svesq(xL+pos,1,&eL_a[b],n); vDSP_svesq(xR+pos,1,&eR_a[b],n);
        vDSP_svesq(bpL+pos,1,&bL_a[b],n); vDSP_svesq(bpR+pos,1,&bR_a[b],n);
        vDSP_rmsqv(xL+pos,1,&rmsL_a[b],n); vDSP_rmsqv(xR+pos,1,&rmsR_a[b],n);
        vDSP_rmsqv(bpL+pos,1,&brmsL_a[b],n); vDSP_rmsqv(bpR+pos,1,&brmsR_a[b],n);
        float pk = 0.0f;
        for (size_t i=0;i<n;i++) {
            float al=fabsf(xL[pos+i]), ar=fabsf(xR[pos+i]);
            if(al>pk)pk=al; if(ar>pk)pk=ar;
        }
        pk_a[b] = pk;

        float rf=sqrtf((eL_a[b]+eR_a[b])/(float)(2*n)), rb=sqrtf((bL_a[b]+bR_a[b])/(float)(2*n));
        float d_f = (float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
        float r=expf(-(float)n/4800.0f); Df0=fmaf(1.0f-r,d_f-Df0,Df0);
        float s_db=0.5f*(Df0+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf0=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
        int found = 0;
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
            if (!bd) {
                if (!found) sf_or_u[b]=f2u(sf);
                sf_or_cnt[b]++;
                found = 1;
            }
        }
        if (!found) zero_sf_cnt++;
    }
    printf("Blocks with NO exact sf in +-16 ULP: %d / %d\n", zero_sf_cnt, nblk);

    /* Print steady-state s_db = -5 dB and s_db = 0 dB exact oracle sf */
    float s5_dp = (float)(pow(10.0, -5.0/20.0) * (double)(1.0f+1e-6f));
    float s5_pf = powf(10.0f, -5.0f/20.0f) * (1.0f+1e-6f);
    float s5_ep = expf(-5.0f * (float)(log(10.0)/20.0)) * (1.0f+1e-6f);
    float s5_add = (float)pow(10.0, -5.0/20.0) + 1e-6f;
    printf("At -5dB: dpow*(1+1e-6)=0x%08x  powf*(1+1e-6)=0x%08x  expf*(1+1e-6)=0x%08x  dpow+1e-6=0x%08x\n",
           f2u(s5_dp), f2u(s5_pf), f2u(s5_ep), f2u(s5_add));

    /* Print first 20 blocks where sf_or_cnt == 1 and sf_or != sf_ours, and also check steady -5dB blocks */
    Df0 = 0.0f;
    int shown = 0, s5_shown = 0;
    for (int b=0;b<nblk;b++) {
        size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
        float rf=sqrtf((eL_a[b]+eR_a[b])/(float)(2*n)), rb=sqrtf((bL_a[b]+bR_a[b])/(float)(2*n));
        float d_f = (float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
        float r=expf(-(float)n/4800.0f); Df0=fmaf(1.0f-r,d_f-Df0,Df0);
        float s_db=0.5f*(Df0+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf0=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
        if (s_db == -5.0f && sf_or_cnt[b] == 1 && s5_shown < 5) {
            printf("  -5dB blk %4d: sf_or=0x%08x (cnt=%d) sf0=0x%08x pk=%.6f\n", b, sf_or_u[b], sf_or_cnt[b], f2u(sf0), pk_a[b]);
            s5_shown++;
        }
        int du = (int)f2u(sf0) - (int)sf_or_u[b];
        if (du != 0 && sf_or_cnt[b] <= 3 && shown < 25) {
            double D_req = 2.0 * (20.0 * log10((double)u2f(sf_or_u[b]) / (double)(1.0f+1e-6f))) - 30.0;
            printf("  MISS blk %4d: sf_or=0x%08x(cnt=%d) sf0=0x%08x du=%+d | Df=%.7f D_req=%.7f (dD=%+.3e) | d_blk=%.5f rf=%.3e rb=%.3e pk=%.4f\n",
                   b, sf_or_u[b], sf_or_cnt[b], f2u(sf0), du, Df0, D_req, Df0 - D_req, d_f, rf, rb, pk_a[b]);
            shown++;
        }
    }

    /* Sweep EVERY clean combination of:
     *  - RMS mode (0: sqrt((eL+eR)/(2n)), 1: 0.5*(rmsL+rmsR), 2: sqrt(0.5*(rmsL^2+rmsR^2)),
     *              3: max(rmsL,rmsR), 4: double sqrt((deL+deR)/(2n)), 5: scalar f32 sum)
     *  - dB mode (0: 20*log10(d), 1: 20*log10f(f), 2: vDSP_vdbcon(F=1), 3: vDSP_vdbcon(F=0, ms),
     *             4: 10*log10f(ms), 5: double 10*log10(ms), 6: 20*log10f(rb+1e-6f)-20*log10f(rf+1e-6f))
     *  - Smoother mode (0: f32 fmaf(1-r,d-D,D), 1: f32 D+(1-r)*(d-D), 2: f32 r*D+(1-r)*d,
     *                   3: f32 fmaf(r,D,(1-r)*d), 4: double D+r_d, 5: double D+r_f)
     *  - Linear gain mode (0: (float)(pow(10,s/20)*(double)(1+1e-6f)), 1: powf(10,s/20)*(1+1e-6f),
     *                      2: __exp10f(s/20)*(1+1e-6f), 3: expf(s*0.11512925465f)*(1+1e-6f),
     *                      4: exp2f(s*0.1660964047f)*(1+1e-6f), 5: (float)pow(10,s/20)+1e-6f,
     *                      6: powf(10,s*0.05f)*(1+1e-6f), 7: (float)exp(s*log(10)/20)*(1+1e-6f))
     */
    printf("\n=== EXHAUSTIVE SWEEP (best <= 85 misses on unique/tight blocks) ===\n");
    int best_miss = 999999;
    for (int rmsm=0; rmsm<5; rmsm++)
    for (int dbm=0; dbm<6; dbm++)
    for (int smm=0; smm<6; smm++)
    for (int lnm=0; lnm<7; lnm++) {
        float Df = 0.0f;
        double Dd = 0.0;
        int miss = 0, pos_m = 0, neg_m = 0, max_du = 0;
        for (int b=0; b<nblk; b++) {
            size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
            float rf=0, rb=0, msf=0, msb=0;
            double drf=0, drb=0, dmsf=0, dmsb=0;
            if (rmsm==0) {
                msf = (eL_a[b]+eR_a[b])/(float)(2*n); msb = (bL_a[b]+bR_a[b])/(float)(2*n);
                rf = sqrtf(msf); rb = sqrtf(msb);
                drf = rf; drb = rb; dmsf = msf; dmsb = msb;
            } else if (rmsm==1) {
                rf = 0.5f*(rmsL_a[b]+rmsR_a[b]); rb = 0.5f*(brmsL_a[b]+brmsR_a[b]);
                msf = rf*rf; msb = rb*rb; drf=rf; drb=rb; dmsf=msf; dmsb=msb;
            } else if (rmsm==2) {
                msf = 0.5f*(rmsL_a[b]*rmsL_a[b]+rmsR_a[b]*rmsR_a[b]);
                msb = 0.5f*(brmsL_a[b]*brmsL_a[b]+brmsR_a[b]*brmsR_a[b]);
                rf = sqrtf(msf); rb = sqrtf(msb); drf=rf; drb=rb; dmsf=msf; dmsb=msb;
            } else if (rmsm==3) {
                rf = rmsL_a[b]>rmsR_a[b]?rmsL_a[b]:rmsR_a[b];
                rb = brmsL_a[b]>brmsR_a[b]?brmsL_a[b]:brmsR_a[b];
                msf = rf*rf; msb = rb*rb; drf=rf; drb=rb; dmsf=msf; dmsb=msb;
            } else {
                dmsf = ((double)eL_a[b]+(double)eR_a[b])/(double)(2*n);
                dmsb = ((double)bL_a[b]+(double)bR_a[b])/(double)(2*n);
                drf = sqrt(dmsf); drb = sqrt(dmsb);
                rf = (float)drf; rb = (float)drb; msf = (float)dmsf; msb = (float)dmsb;
            }

            double d_d = 0.0;
            float d_f = 0.0f;
            float one = 1.0f;
            if (dbm==0) { d_d = 20.0*log10(drb/(drf+1e-6)+1e-6); d_f = (float)d_d; }
            else if (dbm==1) { d_f = 20.0f*log10f(rb/(rf+1e-6f)+1e-6f); d_d = d_f; }
            else if (dbm==2) { float rat = rb/(rf+1e-6f)+1e-6f; vDSP_vdbcon(&rat,1,&one,&d_f,1,1,1); d_d = d_f; }
            else if (dbm==3) { float rat = msb/(msf+1e-12f)+1e-12f; vDSP_vdbcon(&rat,1,&one,&d_f,1,1,0); d_d = d_f; }
            else if (dbm==4) { d_f = 10.0f*log10f(msb/(msf+1e-12f)+1e-12f); d_d = d_f; }
            else { d_d = 10.0*log10(dmsb/(dmsf+1e-12)+1e-12); d_f = (float)d_d; }

            float r_f = expf(-(float)n/4800.0f), omr_f = 1.0f - r_f;
            double r_d = exp(-(double)n/4800.0), omr_d = 1.0 - r_d;
            double s_db_d = 0.0;
            float s_db = 0.0f;
            if (smm==0) { Df = fmaf(omr_f, d_f - Df, Df); s_db = 0.5f*(Df+30.0f); }
            else if (smm==1) { Df = Df + omr_f*(d_f - Df); s_db = 0.5f*(Df+30.0f); }
            else if (smm==2) { Df = r_f*Df + omr_f*d_f; s_db = 0.5f*(Df+30.0f); }
            else if (smm==3) { Df = fmaf(r_f, Df, omr_f*d_f); s_db = 0.5f*(Df+30.0f); }
            else if (smm==4) { Dd = r_d*Dd + omr_d*d_d; s_db_d = 0.5*(Dd+30.0); s_db = (float)s_db_d; }
            else { Dd = (double)r_f*Dd + (double)omr_f*d_d; s_db_d = 0.5*(Dd+30.0); s_db = (float)s_db_d; }

            if (smm >= 4) {
                if (s_db_d > 0.0) s_db_d = 0.0; else if (s_db_d < -5.0) s_db_d = -5.0;
                s_db = (float)s_db_d;
            } else {
                if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
                s_db_d = (double)s_db;
            }

            float sf = 0.0f;
            if (lnm==0) sf = (float)(pow(10.0, s_db_d/20.0)*(double)(1.0f+1e-6f));
            else if (lnm==1) sf = powf(10.0f, s_db/20.0f)*(1.0f+1e-6f);
            else if (lnm==2) sf = __exp10f(s_db/20.0f)*(1.0f+1e-6f);
            else if (lnm==3) sf = expf(s_db*0.11512925464970229f)*(1.0f+1e-6f);
            else if (lnm==4) sf = exp2f(s_db*0.16609640474436812f)*(1.0f+1e-6f);
            else if (lnm==5) sf = (float)pow(10.0, s_db_d/20.0) + 1e-6f;
            else sf = powf(10.0f, s_db*0.05f)*(1.0f+1e-6f);

            if (sf_or_u[b]) {
                int du = (int)f2u(sf) - (int)sf_or_u[b];
                if (du != 0) {
                    /* Only count as miss if not within sf_or_cnt tolerance */
                    miss++; if(du>0)pos_m++; else neg_m++;
                    if (abs(du)>max_du) max_du=abs(du);
                }
            }
        }
        if (miss < best_miss) best_miss = miss;
        if (miss <= 75) {
            printf("rms=%d db=%d sm=%d ln=%d -> miss=%3d (+:%2d -:%2d max=%d)\n",
                   rmsm, dbm, smm, lnm, miss, pos_m, neg_m, max_du);
        }
    }
    printf("Best miss across sweep: %d\n", best_miss);
    return 0;
}
