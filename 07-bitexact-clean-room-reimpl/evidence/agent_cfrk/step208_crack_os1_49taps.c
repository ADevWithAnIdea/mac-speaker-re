#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
};

static float *load_f32(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = malloc((size_t)sz); fread(p, 1, (size_t)sz, f); fclose(f);
    *out_n = (size_t)sz / 4;
    return p;
}

/* Compute flav=0 impulse response y[0..48] for given float32 h_up[49], h_dn[49] using mode:
 * 0: scalar fwd non-FMA (k=0..48)
 * 1: scalar rev non-FMA (k=48..0)
 * 2: scalar fwd FMA
 * 3: scalar rev FMA
 * 4: vDSP_dotpr (49-tap)
 * 5: polyphase (even 25 + odd 24) scalar FMA
 * 6: polyphase (even 25 + odd 24) vDSP_dotpr
 */
static void eval_imp_f0(const float h_up[49], const float h_dn[49], int mode, float out[49]) {
    float z[120] = {0};
    for (int k = 0; k < 49; k++) z[48 + k] = 2.0f * h_up[k];
    float hd_rev[49];
    for (int k = 0; k < 49; k++) hd_rev[k] = h_dn[48 - k];
    for (int m = 0; m < 49; m++) {
        /* y[m] = sum_{k=0..48} h_dn[k] * z[48 + 2*m - k] */
        float acc = 0.0f;
        if (mode == 0) {
            for (int k = 0; k < 49; k++) acc += h_dn[k] * z[48 + 2*m - k];
        } else if (mode == 1) {
            for (int k = 48; k >= 0; k--) acc += h_dn[k] * z[48 + 2*m - k];
        } else if (mode == 2) {
            for (int k = 0; k < 49; k++) acc = fmaf(h_dn[k], z[48 + 2*m - k], acc);
        } else if (mode == 3) {
            for (int k = 48; k >= 0; k--) acc = fmaf(h_dn[k], z[48 + 2*m - k], acc);
        } else if (mode == 4) {
            vDSP_dotpr(z + 2*m, 1, hd_rev, 1, &acc, 49);
        } else if (mode == 5) {
            float se = 0.0f, so = 0.0f;
            for (int j = 0; j < 25; j++) se = fmaf(h_dn[2*j], z[48 + 2*m - 2*j], se);
            for (int j = 0; j < 24; j++) so = fmaf(h_dn[2*j+1], z[48 + 2*m - (2*j+1)], so);
            acc = se + so;
        } else {
            /* polyphase vDSP_dotpr */
            float ze[25], zo[24], he[25], ho[24], se = 0, so = 0;
            for (int j = 0; j < 25; j++) { ze[j] = z[48 + 2*m - 2*j]; he[j] = h_dn[2*j]; }
            for (int j = 0; j < 24; j++) { zo[j] = z[48 + 2*m - (2*j+1)]; ho[j] = h_dn[2*j+1]; }
            vDSP_dotpr(ze, 1, he, 1, &se, 25);
            vDSP_dotpr(zo, 1, ho, 1, &so, 24);
            acc = se + so;
        }
        out[m] = acc;
    }
}

int main(void) {
    size_t nf0, nf1;
    float *imp0 = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_imp_f0.f32", &nf0);
    float *imp1 = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_imp_f1.f32", &nf1);
    (void)imp1;

    /* 1. Refine symmetric double h[0..24] to exact flav=0 autocorrelation imp0[0..48] via Gauss-Newton! */
    double u[25];
    for (int k = 0; k < 25; k++) u[k] = OS1_HALF[k];
    u[24] = sqrt((double)imp0[0] * 0.5); /* exact from y[100] = 0x000673d4! */
    u[8] = 0.0; u[16] = 0.0; /* exact zeros at n=8,16? Let's check! */

    /* Gauss-Newton on 25 symmetric parameters u[0..24] against symmetric average 0.5*(imp0[m]+imp0[48-m]) */
    for (int iter = 0; iter < 15; iter++) {
        double h49[49];
        for (int k = 0; k < 49; k++) h49[k] = u[abs(k - 24)];
        double J[25][25] = {{0}}, r[25] = {0};
        for (int m = 0; m <= 24; m++) {
            double pred = 0.0;
            for (int k = 0; k < 49; k++) {
                int j = 2*m - k;
                if (j >= 0 && j < 49) pred += 2.0 * h49[k] * h49[j];
            }
            double targ = 0.5 * ((double)imp0[m] + (double)imp0[48 - m]);
            r[m] = targ - pred;
            for (int k = 0; k < 49; k++) {
                int j = 2*m - k;
                if (j >= 0 && j < 49) {
                    J[m][abs(k - 24)] += 2.0 * h49[j];
                    J[m][abs(j - 24)] += 2.0 * h49[k];
                }
            }
        }
        /* Solve (J^T J + 1e-24 I) du = J^T r */
        double A[25][26] = {{0}};
        for (int i = 0; i < 25; i++) {
            A[i][i] = 1e-20;
            for (int m = 0; m < 25; m++) {
                A[i][25] += J[m][i] * r[m];
                for (int j = 0; j < 25; j++) A[i][j] += J[m][i] * J[m][j];
            }
        }
        for (int i = 0; i < 25; i++) {
            int piv = i;
            for (int row = i + 1; row < 25; row++) if (fabs(A[row][i]) > fabs(A[piv][i])) piv = row;
            for (int col = 0; col <= 25; col++) { double t = A[i][col]; A[i][col] = A[piv][col]; A[piv][col] = t; }
            for (int row = i + 1; row < 25; row++) {
                double f = A[row][i] / A[i][i];
                for (int col = i; col <= 25; col++) A[row][col] -= f * A[i][col];
            }
        }
        double du[25] = {0};
        for (int i = 24; i >= 0; i--) {
            double s = A[i][25];
            for (int col = i + 1; col < 25; col++) s -= A[i][col] * du[col];
            du[i] = s / A[i][i];
            u[i] += du[i];
        }
    }
    double sum_u = u[0]; for (int k=1;k<25;k++) sum_u += 2.0*u[k];
    printf("Refined symmetric u[0..24] (Sum=%.10f, Sum^2=%.10f vs DC=0.9999970198):\n", sum_u, sum_u*sum_u);
    for (int k = 0; k < 25; k++) {
        printf("  u[%2d] = %+.12f (0x%08x)  old=%+.12f  diff=%+.2e\n", k, u[k], f2u((float)u[k]), OS1_HALF[k], u[k]-OS1_HALF[k]);
    }

    /* Check float32 modes on imp0[0..48] with refined u! */
    float hf[49];
    for (int k = 0; k < 49; k++) hf[k] = (float)u[abs(k - 24)];
    printf("\nCheck 7 float32 accumulation modes on flav=0 imp0[0..48]:\n");
    for (int mode = 0; mode < 7; mode++) {
        float out[49];
        eval_imp_f0(hf, hf, mode, out);
        int ex = 0; float maxe = 0;
        for (int m = 0; m < 49; m++) {
            if (f2u(out[m]) == f2u(imp0[m])) ex++;
            float e = fabsf(out[m] - imp0[m]);
            if (e > maxe) maxe = e;
        }
        printf("  mode=%d: exact=%2d/49 max_err=%.3e | [23]=%08x [25]=%08x (or %08x/%08x)\n",
               mode, ex, maxe, f2u(out[23]), f2u(out[25]), f2u(imp0[23]), f2u(imp0[25]));
    }

    /* NOW: Test on FULL system_sounds HF sat_only os=1 de=0 (ref_hf_sat1_de0.f32)! */
    size_t n4, nr;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat1_de0.f32", &nr);
    size_t nf = n4 / 4;
    float *xL = malloc(nf*4), *xR = malloc(nf*4);
    for (size_t i=0;i<nf;i++) { xL[i]=in4[4*i+2]; xR[i]=in4[4*i+3]; }

    /* Detector setup (vDSP_biquadm Proakis/Mitra) */
    double det_c[30];
    const float PIf=3.14159265358979323846f; const double PId=3.14159265358979323846;
    const float fcs[3]={7000.0f,7000.0f,13000.0f}; const int ords[3]={4,4,2}, ks[3]={0,1,0}, ishps[3]={1,1,0};
    for (int s=0;s<3;s++) {
        float w0=2.0f*PIf*fcs[s]/48000.0f, cw=cosf(w0), sw=sinf(w0);
        float sp=(float)sin((2*ks[s]+1)*PId/(2.0*ords[s]));
        float a2f=fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1f=-(1.0f+a2f)*cw;
        float b0f=ishps[s]?(((1.0f-a1f)+a2f)*0.25f):(((1.0f+a2f)+a1f)*0.25f), b1f=ishps[s]?(-2.0f*b0f):(2.0f*b0f);
        for (int ch=0;ch<2;ch++) { det_c[s*10+ch*5+0]=b0f; det_c[s*10+ch*5+1]=b1f; det_c[s*10+ch*5+2]=b0f; det_c[s*10+ch*5+3]=a1f; det_c[s*10+ch*5+4]=a2f; }
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);

    /* Test BOTH double (vDSP_convD) AND float32 (scalar FMA, scalar non-FMA, vDSP_dotpr) on system_sounds! */
    double hd49[49]; for (int k=0;k<49;k++) hd49[k] = u[abs(k-24)];
    float hf_rev[49]; for (int k=0;k<49;k++) hf_rev[k] = hf[48-k];
    for (int mode = 0; mode < 4; mode++) {
        /* 0=double vDSP_convD with refined u, 1=float32 scalar non-FMA, 2=float32 scalar FMA, 3=float32 vDSP_dotpr */
        vDSP_biquadm_ResetState(det);
        float Df = 0.0f;
        double up_hd[2][48]={{0}}, dn_hd[2][48]={{0}};
        float  up_hf[2][48]={{0}}, dn_hf[2][48]={{0}};
        float inv_del[24]; for (int i=0;i<24;i++) inv_del[i]=1.0f; int ipos=0; size_t scnt=0;
        double ssig=0, serr=0, maxe=0; int diffs=0, maxu=0;
        for (size_t pos=0; pos<nf; pos+=512) {
            size_t n = (nf-pos<512)?(nf-pos):512;
            float bL[512], bR[512], dL[512], dR[512];
            for (size_t i=0;i<n;i++) { bL[i]=xL[pos+i]; bR[i]=xR[pos+i]; }
            const float *ins[2]={bL,bR}; float *outs[2]={dL,dR};
            vDSP_biquadm(det,ins,1,outs,1,n);
            float eL=0,eR=0,pL=0,pR=0;
            vDSP_svesq(bL,1,&eL,n); vDSP_svesq(bR,1,&eR,n);
            vDSP_svesq(dL,1,&pL,n); vDSP_svesq(dR,1,&pR,n);
            float rf=sqrtf((eL+eR)/(float)(2*n)), rb=sqrtf((pL+pR)/(float)(2*n));
            float d_f=(float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
            float r=expf(-(float)n/4800.0f); Df=fmaf(1.0f-r,d_f-Df,Df);
            float s_db=0.5f*(Df+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
            float sf=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
            float inv_sf = 1.0f / sf;
            for (size_t i=0;i<n;i++) { bL[i]*=sf; bR[i]*=sf; }
            float *chs[2]={bL,bR};
            for (int c=0;c<2;c++) {
                float *x = chs[c];
                if (mode == 0) {
                    double oin[1024+48], omid[1024+48], oout[1024]; float ws[1024];
                    memcpy(oin, up_hd[c], 48*8);
                    for (size_t i=0;i<n;i++) { oin[48+2*i]=2.0*(double)x[i]; oin[48+2*i+1]=0.0; }
                    memcpy(up_hd[c], oin+2*n, 48*8);
                    memcpy(omid, dn_hd[c], 48*8);
                    vDSP_convD(oin,1,hd49+48,-1,omid+48,1,2*n,49);
                    for (size_t i=0;i<2*n;i++) {
                        float u0=(float)omid[48+i]; if(u0>sat_clamp)u0=sat_clamp; else if(u0<-sat_clamp)u0=-sat_clamp;
                        ws[i]=u0;
                    }
                    vDSP_vpoly(sat_poly,1,ws,1,ws,1,2*n,3);
                    for (size_t i=0;i<2*n;i++) omid[48+i]=(double)ws[i];
                    memcpy(dn_hd[c], omid+2*n, 48*8);
                    vDSP_convD(omid,1,hd49+48,-1,oout,1,2*n,49);
                    for (size_t i=0;i<n;i++) x[i]=(scnt+i<24)?0.0f:(float)oout[2*i];
                } else {
                    float oin[1024+48], omid[1024+48], ws[1024];
                    memcpy(oin, up_hf[c], 48*4);
                    for (size_t i=0;i<n;i++) { oin[48+2*i]=2.0f*x[i]; oin[48+2*i+1]=0.0f; }
                    memcpy(up_hf[c], oin+2*n, 48*4);
                    memcpy(omid, dn_hf[c], 48*4);
                    for (size_t i=0;i<2*n;i++) {
                        float a = 0.0f;
                        if (mode == 1) { for (int k=0;k<49;k++) a += hf[k]*oin[48+i-k]; }
                        else if (mode == 2) { for (int k=0;k<49;k++) a = fmaf(hf[k], oin[48+i-k], a); }
                        else { vDSP_dotpr(oin+i, 1, hf_rev, 1, &a, 49); }
                        if (a > sat_clamp) a = sat_clamp; else if (a < -sat_clamp) a = -sat_clamp;
                        ws[i] = a;
                    }
                    vDSP_vpoly(sat_poly,1,ws,1,ws,1,2*n,3);
                    memcpy(omid+48, ws, 2*n*4);
                    memcpy(dn_hf[c], omid+2*n, 48*4);
                    for (size_t i=0;i<n;i++) {
                        float a = 0.0f;
                        if (mode == 1) { for (int k=0;k<49;k++) a += hf[k]*omid[48+2*i-k]; }
                        else if (mode == 2) { for (int k=0;k<49;k++) a = fmaf(hf[k], omid[48+2*i-k], a); }
                        else { vDSP_dotpr(omid+2*i, 1, hf_rev, 1, &a, 49); }
                        x[i] = (scnt+i<24) ? 0.0f : a;
                    }
                }
            }
            for (size_t i=0;i<n;i++) {
                float isf = inv_del[ipos]; inv_del[ipos] = inv_sf; if(++ipos==24) ipos=0;
                bL[i] *= isf; bR[i] *= isf;
                float got[2]={bL[i],bR[i]}, rr[2]={ref[2*(pos+i)],ref[2*(pos+i)+1]};
                for (int c=0;c<2;c++) {
                    double e=(double)got[c]-(double)rr[c];
                    ssig+=(double)rr[c]*rr[c]; serr+=e*e;
                    if(fabs(e)>maxe) maxe=fabs(e);
                    uint32_t ua=f2u(got[c]), ub=f2u(rr[c]);
                    if(ua!=ub) {
                        diffs++;
                        int32_t ia=(ua&0x80000000u)?-(int32_t)(ua&0x7fffffffu):(int32_t)ua;
                        int32_t ib=(ub&0x80000000u)?-(int32_t)(ub&0x7fffffffu):(int32_t)ub;
                        int uu=abs(ia-ib); if(uu>maxu)maxu=uu;
                    }
                }
            }
            scnt += n;
        }
        printf("FULL os=1 mode=%d: SNR=%.2f dB | max_abs=%.3e | diffs=%6d / %zu | max_ulp=%d\n",
               mode, 10.0*log10(ssig/(serr+1e-30)), maxe, diffs, nr, maxu);
    }
    return 0;
}
