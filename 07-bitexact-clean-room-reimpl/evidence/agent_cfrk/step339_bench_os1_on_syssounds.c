#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static const double OS1_OLD[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387,  1.7212848e-20
};

static void eval_os1(const float *in2, const float *ref, size_t N, const double h49[49], int mode, const char *label) {
    // mode 0: double vDSP_convD (current stage09); mode 1: float up=conv(25,25R) dn=dotpr(49); mode 2: float up=conv(25,25R) dn=dotpr(25+24)
    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
    double det_c[30];
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        if (s == 1) b0 = u2f(f2u(b0) - 1);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
            det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
        }
    }
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    float max_sat_lin = (float)pow(10.0, 40.0 / 20.0); // ref_hf_sat1_de0 has max_sat=40!

    float hf[50]={0}, he2[25]={0}, ho2[25]={0}, he[25]={0}, ho[25]={0};
    for (int k = 0; k < 49; k++) hf[k] = (float)h49[k];
    for (int j = 0; j < 25; j++) { he[j]=hf[2*j]; he2[j]=2*hf[2*j]; ho[j]=hf[2*j+1]; ho2[j]=2*hf[2*j+1]; }

    double up_hd[2][48] = {{0}}, dn_hd[2][48] = {{0}};
    float xh[2][24] = {{0}}, z2h[2][48] = {{0}}, zeh[2][24] = {{0}}, zoh[2][24] = {{0}};
    float inv_s_ring[24]; for (int i = 0; i < 24; i++) inv_s_ring[i] = 1.0f;
    int inv_s_pos = 0;
    size_t scnt = 0;

    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    double os_in[1072], os_up[1072], os_dn[1024];
    float os_up_f[1024];
    float D = 0.0f;
    int diffs = 0; double sse = 0.0, sig = 0.0, max_e = 0.0;

    for (size_t pos = 0; pos < N; pos += 512) {
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        float blk_pk = 0.0f;
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1];
            if (fabsf(bufL[i]) > blk_pk) blk_pk = fabsf(bufL[i]);
            if (fabsf(bufR[i]) > blk_pk) blk_pk = fabsf(bufR[i]);
        }
        const float *ins[2] = { bufL, bufR }; float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(ms, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        float rf = sqrtf((eL + eR) / (float)(2*n));
        float rb = sqrtf((bL + bR) / (float)(2*n));
        float d = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f);
        float r = expf(-(float)n / 4800.0f);
        D = fmaf(1.0f - r, d - D, D);
        float s_db = 0.5f * (D + 30.0f);
        if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
        float blk_scale = (blk_pk > max_sat_lin) ? (max_sat_lin / blk_pk) : 1.0f;
        float blk_db = 20.0f * log10f(blk_scale + 1e-6f);
        float sf = expf((s_db + blk_db) * (float)(M_LN10 / 20.0));
        float inv_sf = 1.0f / sf;

        for (size_t i = 0; i < n; i++) { bufL[i] *= sf; bufR[i] *= sf; }
        float *chs[2] = { bufL, bufR };
        for (int c = 0; c < 2; c++) {
            float *x = chs[c];
            if (mode == 0) {
                memcpy(os_in, up_hd[c], 48 * sizeof(double));
                for (size_t i = 0; i < n; i++) { os_in[48+2*i] = 2.0*(double)x[i]; os_in[48+2*i+1] = 0.0; }
                memcpy(up_hd[c], os_in + 2*n, 48 * sizeof(double));
                vDSP_convD(os_in, 1, h49 + 48, -1, os_up + 48, 1, 2*n, 49);
                for (size_t i = 0; i < 2*n; i++) {
                    float u = (float)os_up[48+i]; if(u>clip)u=clip; else if(u<-clip)u=-clip; os_up_f[i]=u;
                }
                vDSP_vpoly(poly, 1, os_up_f, 1, os_up_f, 1, 2*n, 3);
                memcpy(os_up, dn_hd[c], 48 * sizeof(double));
                for (size_t i = 0; i < 2*n; i++) os_up[48+i] = (double)os_up_f[i];
                memcpy(dn_hd[c], os_up + 2*n, 48 * sizeof(double));
                vDSP_convD(os_up, 1, h49 + 48, -1, os_dn, 1, 2*n, 49);
                for (size_t i = 0; i < n; i++) x[i] = (float)os_dn[2*i];
            } else {
                float px[560]={0}, ze[512], zo[512];
                memcpy(px, xh[c], 24*4); memcpy(px+24, x, n*4); memcpy(xh[c], px+n, 24*4);
                vDSP_conv(px, 1, he2+24, -1, ze, 1, n, 25);
                vDSP_conv(px, 1, ho2+24, -1, zo, 1, n, 25);
                for (size_t i = 0; i < n; i++) {
                    float ue = ze[i]; if(ue>clip)ue=clip; else if(ue<-clip)ue=-clip; ze[i]=ue;
                    float uo = zo[i]; if(uo>clip)uo=clip; else if(uo<-clip)uo=-clip; zo[i]=uo;
                }
                vDSP_vpoly(poly, 1, ze, 1, ze, 1, n, 3);
                vDSP_vpoly(poly, 1, zo, 1, zo, 1, n, 3);
                if (mode == 1) {
                    float pz[1100]={0};
                    memcpy(pz, z2h[c], 48*4);
                    for (size_t i = 0; i < n; i++) { pz[48+2*i]=ze[i]; pz[48+2*i+1]=zo[i]; }
                    memcpy(z2h[c], pz+2*n, 48*4);
                    for (size_t i = 0; i < n; i++) vDSP_dotpr(pz+2*i, 1, hf, 1, x+i, 49);
                } else {
                    float pe[560]={0}, po[560]={0};
                    memcpy(pe, zeh[c], 24*4); memcpy(pe+24, ze, n*4); memcpy(zeh[c], pe+n, 24*4);
                    memcpy(po, zoh[c], 24*4); memcpy(po+24, zo, n*4); memcpy(zoh[c], po+n, 24*4);
                    for (size_t i = 0; i < n; i++) {
                        float ye, yo;
                        vDSP_dotpr(pe+i, 1, he, 1, &ye, 25);
                        vDSP_dotpr(po+i, 1, ho, 1, &yo, 24);
                        x[i] = ye + yo;
                    }
                }
            }
        }
        int p = inv_s_pos;
        for (size_t i = 0; i < n; i++) {
            float isf = (scnt + i < 24) ? 0.0f : inv_s_ring[p];
            inv_s_ring[p] = inv_sf;
            if (++p == 24) p = 0;
            bufL[i] *= isf; bufR[i] *= isf;
            float rL = ref[(pos+i)*2], rR = ref[(pos+i)*2+1];
            if (f2u(bufL[i]) != f2u(rL)) diffs++;
            if (f2u(bufR[i]) != f2u(rR)) diffs++;
            double e1 = bufL[i]-rL, e2 = bufR[i]-rR;
            if (fabs(e1) > max_e) max_e = fabs(e1);
            if (fabs(e2) > max_e) max_e = fabs(e2);
            sse += e1*e1 + e2*e2; sig += (double)rL*rL + (double)rR*rR;
        }
        inv_s_pos = p; scnt += n;
    }
    vDSP_biquadm_DestroySetup(ms);
    printf("%-36s | diffs=%7d | max_e=%.3e | SNR=%.2f dB\n", label, diffs, max_e, 10*log10(sig/sse));
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char p[512];
    const size_t N = 613134;
    float *in2 = malloc(N*8), *ref = malloc(N*8);
    double hdn[49], hold[49];
    snprintf(p, sizeof(p), "%s/hf_in_syssounds.f32", dir); FILE *f=fopen(p,"rb"); fread(in2,4,N*2,f); fclose(f);
    snprintf(p, sizeof(p), "%s/ref_hf_sat1_de0.f32", dir); f=fopen(p,"rb"); fread(ref,4,N*2,f); fclose(f);
    snprintf(p, sizeof(p), "%s/os1_hdn_49.f64", dir); f=fopen(p,"rb"); fread(hdn,8,49,f); fclose(f);
    for (int k = 0; k < 49; k++) hold[k] = OS1_OLD[abs(k - 24)];
    double hsym[49];
    for (int k = 0; k < 49; k++) hsym[k] = 0.5 * (hdn[k] + hdn[48-k]);
    hsym[8] = 0; hsym[16] = 0; hsym[32] = 0; hsym[40] = 0;

    eval_os1(in2, ref, N, hold, 0, "OLD taps + convD (double)");
    eval_os1(in2, ref, N, hold, 1, "OLD taps + conv(25,25R)+dotpr(49)");
    eval_os1(in2, ref, N, hold, 2, "OLD taps + conv(25,25R)+dotpr(25+24)");
    eval_os1(in2, ref, N, hsym, 0, "step289 sym taps + convD");
    eval_os1(in2, ref, N, hsym, 1, "step289 sym taps + conv(25,25R)+dp49");
    return 0;
}
