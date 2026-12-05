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

static vDSP_biquadm_Setup make_det_setup(int coef_mode) {
    double det_c[30];
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float fcs[3] = {7000.0f, 7000.0f, 13000.0f};
    const int ords[3] = {4, 4, 2};
    const int ks[3] = {0, 1, 0};
    const int ishps[3] = {1, 1, 0};
    for (int s = 0; s < 3; s++) {
        double b0, b1, b2, a1, a2;
        if (coef_mode == 0) {
            float w0 = 2.0f * PIf * fcs[s] / 48000.0f;
            float cw = cosf(w0), sw = sinf(w0);
            float sp = (float)sin((2 * ks[s] + 1) * PId / (2.0 * ords[s]));
            float a2f = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
            float a1f = -(1.0f + a2f) * cw;
            float b0f = ishps[s] ? (((1.0f - a1f) + a2f) * 0.25f) : (((1.0f + a2f) + a1f) * 0.25f);
            float b1f = ishps[s] ? (-2.0f * b0f) : (2.0f * b0f);
            b0 = b0f; b1 = b1f; b2 = b0f; a1 = a1f; a2 = a2f;
        } else {
            double K = tan(PId * fcs[s] / 48000.0);
            double K2 = K * K;
            double c = 2.0 * sin(PId * (2 * ks[s] + 1) / (2.0 * ords[s]));
            double norm = 1.0 / (1.0 + c * K + K2);
            b0 = (ishps[s] ? 1.0 : K2) * norm;
            b1 = (ishps[s] ? -2.0 : 2.0) * b0;
            b2 = b0;
            a1 = 2.0 * (K2 - 1.0) * norm;
            a2 = (1.0 - c * K + K2) * norm;
        }
        for (int c = 0; c < 2; c++) {
            det_c[s*10 + c*5 + 0] = b0; det_c[s*10 + c*5 + 1] = b1; det_c[s*10 + c*5 + 2] = b2;
            det_c[s*10 + c*5 + 3] = a1; det_c[s*10 + c*5 + 4] = a2;
        }
    }
    return vDSP_biquadm_CreateSetup(det_c, 3, 2);
}

int main(void) {
    size_t n4 = 0, nr = 0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nr);
    size_t nf = n4 / 4;
    int nblk = (int)((nf + 511) / 512);
    float *xL = malloc(nf*4), *xR = malloc(nf*4);
    for (size_t i = 0; i < nf; i++) { xL[i] = in4[4*i+2]; xR[i] = in4[4*i+3]; }

    /* Step 1: extract EXACT oracle sf_or[b] for every active block! */
    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);
    vDSP_biquadm_Setup det1 = make_det_setup(1);
    float *bpL1 = malloc(nf*4), *bpR1 = malloc(nf*4);
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t n = (nf - pos < 512) ? (nf - pos) : 512;
        const float *ins[2] = {xL+pos, xR+pos}; float *outs[2] = {bpL1+pos, bpR1+pos};
        vDSP_biquadm(det1, ins, 1, outs, 1, n);
    }
    uint32_t *sf_or_u = calloc((size_t)nblk, 4);
    uint8_t  *is_act  = calloc((size_t)nblk, 1);
    {
        float Df = 0.0f;
        for (int b = 0; b < nblk; b++) {
            size_t pos = (size_t)b * 512;
            size_t n = (nf - pos < 512) ? (nf - pos) : 512;
            float eL=0, eR=0, b1=0, b2=0;
            vDSP_svesq(xL+pos,1,&eL,n); vDSP_svesq(xR+pos,1,&eR,n);
            vDSP_svesq(bpL1+pos,1,&b1,n); vDSP_svesq(bpR1+pos,1,&b2,n);
            float rf = sqrtf((eL+eR)/(float)(2*n)), rb = sqrtf((b1+b2)/(float)(2*n));
            float rat = rb / (rf + 1e-6f) + 1e-6f, one = 1.0f, d_f = 0;
            vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1);
            float r = expf(-(float)n / 4800.0f);
            Df = fmaf(1.0f - r, d_f - Df, Df);
            float s_db = 0.5f * (Df + 30.0f);
            if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
            float sf0 = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
            for (int du = -12; du <= 12; du++) {
                float sf = u2f(f2u(sf0) + (uint32_t)du);
                float inv_sf = 1.0f / sf;
                float wL[512], wR[512];
                for (size_t i=0;i<n;i++) {
                    float uL=xL[pos+i]*sf; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                    float uR=xR[pos+i]*sf; if(uR>sat_clamp)uR=sat_clamp; else if(uR<-sat_clamp)uR=-sat_clamp;
                    wL[i]=uL; wR[i]=uR;
                }
                vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
                int bd = 0;
                for (size_t i=0;i<n;i++) {
                    if (f2u(wL[i]*inv_sf) != f2u(ref[(pos+i)*2])) { bd = 1; break; }
                    if (f2u(wR[i]*inv_sf) != f2u(ref[(pos+i)*2+1])) { bd = 1; break; }
                }
                if (!bd) {
                    sf_or_u[b] = f2u(sf);
                    /* Check if uniquely determined (sf+1 or sf-1 differs) */
                    float sf_p = u2f(f2u(sf) + 1), inv_p = 1.0f / sf_p;
                    for (size_t i=0;i<n;i++) {
                        float uL=xL[pos+i]*sf_p; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                        wL[i]=uL;
                    }
                    vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3);
                    int uniq = 0;
                    for (size_t i=0;i<n;i++) if (f2u(wL[i]*inv_p) != f2u(ref[(pos+i)*2])) { uniq = 1; break; }
                    is_act[b] = (uint8_t)uniq;
                    break;
                }
            }
        }
    }
    int total_act = 0;
    for (int b = 0; b < nblk; b++) if (is_act[b]) total_act++;
    printf("Extracted EXACT unique sf_or for %d blocks!\n", total_act);

    /* Step 2: precompute biquad outputs for BOTH vDSP_biquadm (cm=0,1), vDSP_biquadD, and vDSP_biquad! */
    float *bpL[4], *bpR[4];
    vDSP_biquadm_Setup det0 = make_det_setup(0);
    bpL[0] = malloc(nf*4); bpR[0] = malloc(nf*4);
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t n = (nf - pos < 512) ? (nf - pos) : 512;
        const float *ins[2] = {xL+pos, xR+pos}; float *outs[2] = {bpL[0]+pos, bpR[0]+pos};
        vDSP_biquadm(det0, ins, 1, outs, 1, n);
    }
    bpL[1] = bpL1; bpR[1] = bpR1;

    /* cm=2: vDSP_biquadD (double!) */
    double det15[15];
    {
        const double fcs[3] = {7000.0, 7000.0, 13000.0};
        const int ords[3] = {4, 4, 2}, ks[3] = {0, 1, 0}, ishps[3] = {1, 1, 0};
        for (int s = 0; s < 3; s++) {
            double K = tan(M_PI * fcs[s] / 48000.0), K2 = K*K;
            double c = 2.0 * sin(M_PI * (2*ks[s]+1) / (2.0*ords[s]));
            double norm = 1.0 / (1.0 + c*K + K2);
            det15[s*5+0] = (ishps[s] ? 1.0 : K2) * norm;
            det15[s*5+1] = (ishps[s] ? -2.0 : 2.0) * det15[s*5+0];
            det15[s*5+2] = det15[s*5+0];
            det15[s*5+3] = 2.0 * (K2 - 1.0) * norm;
            det15[s*5+4] = (1.0 - c*K + K2) * norm;
        }
    }
    vDSP_biquad_SetupD dqD = vDSP_biquad_CreateSetupD(det15, 3);
    vDSP_biquad_Setup  dqF = vDSP_biquad_CreateSetup(det15, 3);
    double delD[2][10] = {{0}}; float delF[2][10] = {{0}};
    bpL[2] = malloc(nf*4); bpR[2] = malloc(nf*4);
    bpL[3] = malloc(nf*4); bpR[3] = malloc(nf*4);
    double tmp_in[512], tmp_out[512];
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t n = (nf - pos < 512) ? (nf - pos) : 512;
        for (size_t i=0;i<n;i++) tmp_in[i] = xL[pos+i];
        vDSP_biquadD(dqD, delD[0], tmp_in, 1, tmp_out, 1, n);
        for (size_t i=0;i<n;i++) bpL[2][pos+i] = (float)tmp_out[i];
        for (size_t i=0;i<n;i++) tmp_in[i] = xR[pos+i];
        vDSP_biquadD(dqD, delD[1], tmp_in, 1, tmp_out, 1, n);
        for (size_t i=0;i<n;i++) bpR[2][pos+i] = (float)tmp_out[i];
        vDSP_biquad(dqF, delF[0], xL+pos, 1, bpL[3]+pos, 1, n);
        vDSP_biquad(dqF, delF[1], xR+pos, 1, bpR[3]+pos, 1, n);
    }

    /* Step 3: Lightning-fast sweep (NO waveshaper needed — just compare sf vs sf_or_u[b]!) */
    /* Precompute rms_f and rms_b per block for 4 biquads x 4 rms modes! */
    float *rf_arr[4], *rb_arr[4][4];
    for (int rm = 0; rm < 4; rm++) rf_arr[rm] = malloc((size_t)nblk * 4);
    for (int cm = 0; cm < 4; cm++) for (int rm = 0; rm < 4; rm++) rb_arr[cm][rm] = malloc((size_t)nblk * 4);
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (nf - pos < 512) ? (nf - pos) : 512;
        float eL=0, eR=0; vDSP_svesq(xL+pos,1,&eL,n); vDSP_svesq(xR+pos,1,&eR,n);
        rf_arr[0][b] = sqrtf((eL+eR)/(float)(2*n));
        float mL=0, mR=0; vDSP_measqv(xL+pos,1,&mL,n); vDSP_measqv(xR+pos,1,&mR,n);
        rf_arr[1][b] = sqrtf(0.5f*(mL+mR));
        float rL=0, rR=0; vDSP_rmsqv(xL+pos,1,&rL,n); vDSP_rmsqv(xR+pos,1,&rR,n);
        rf_arr[2][b] = 0.5f*(rL+rR);
        rf_arr[3][b] = sqrtf(0.5f*(rL*rL+rR*rR));
        for (int cm = 0; cm < 4; cm++) {
            float bL=0, bR=0; vDSP_svesq(bpL[cm]+pos,1,&bL,n); vDSP_svesq(bpR[cm]+pos,1,&bR,n);
            rb_arr[cm][0][b] = sqrtf((bL+bR)/(float)(2*n));
            vDSP_measqv(bpL[cm]+pos,1,&mL,n); vDSP_measqv(bpR[cm]+pos,1,&mR,n);
            rb_arr[cm][1][b] = sqrtf(0.5f*(mL+mR));
            vDSP_rmsqv(bpL[cm]+pos,1,&rL,n); vDSP_rmsqv(bpR[cm]+pos,1,&rR,n);
            rb_arr[cm][2][b] = 0.5f*(rL+rR);
            rb_arr[cm][3][b] = sqrtf(0.5f*(rL*rL+rR*rR));
        }
    }

    int best = 999999;
    for (int cm = 0; cm < 4; cm++)
    for (int rm = 0; rm < 4; rm++)
    for (int dbm = 0; dbm < 5; dbm++) /* 0=vdbcon(f), 1=20*log10f, 2=20*log10(d), 3=20*log10(d_exact), 4=10*log10(ms) */
    for (int smm = 0; smm < 6; smm++) /* 0=fmaf(omr,d-D,D) f32 r, 1=r*D+omr*d f32, 2=fmaf(r,D,omr*d) f32, 3=double D+exp(-n/4800), 4=double D+expf r, 5=double D + f32 d */
    for (int sfm = 0; sfm < 7; sfm++) { /* 0=(float)(pow(10,s/20)*(double)(1+1e-6f)), 1=(float)(pow(10,s/20)*(1+1e-6)), 2=powf*(1+1e-6f), 3=__exp10f*(1+1e-6f), 4=(float)pow(10,s_d/20)*(1+1e-6f), 5=(float)(pow(10,s_d/20)*(1+1e-6)), 6=(float)(pow(10,s_d/20)*(double)(1+1e-6f)) */
        float Df = 0.0f; double Dd = 0.0;
        int miss = 0, max_du = 0;
        for (int b = 0; b < nblk; b++) {
            size_t pos = (size_t)b * 512;
            size_t n = (nf - pos < 512) ? (nf - pos) : 512;
            float rf = rf_arr[rm][b], rb = rb_arr[cm][rm][b];
            float d_f = 0; double d_d = 0;
            if (dbm == 0) {
                float rat = rb / (rf + 1e-6f) + 1e-6f, one = 1.0f;
                vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1); d_d = d_f;
            } else if (dbm == 1) {
                d_f = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f); d_d = d_f;
            } else if (dbm == 2) {
                d_d = 20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6); d_f = (float)d_d;
            } else if (dbm == 3) {
                d_d = 20.0 * log10((double)rb / ((double)rf + (double)1e-6f) + (double)1e-6f); d_f = (float)d_d;
            } else {
                d_d = 20.0 * log10(((double)rb + 1e-12) / ((double)rf + 1e-6));
                if (d_d < -120.0) d_d = -120.0;
                d_f = (float)d_d;
            }
            float rf_c = expf(-(float)n / 4800.0f);
            double rd_c = exp(-(double)n / 4800.0);
            float s_db = 0; double s_dbd = 0;
            if (smm == 0) {
                Df = fmaf(1.0f - rf_c, d_f - Df, Df);
                s_db = 0.5f * (Df + 30.0f); if (s_db > 0) s_db = 0; else if (s_db < -5) s_db = -5;
                s_dbd = s_db;
            } else if (smm == 1) {
                Df = rf_c * Df + (1.0f - rf_c) * d_f;
                s_db = 0.5f * (Df + 30.0f); if (s_db > 0) s_db = 0; else if (s_db < -5) s_db = -5;
                s_dbd = s_db;
            } else if (smm == 2) {
                Df = fmaf(rf_c, Df, (1.0f - rf_c) * d_f);
                s_db = 0.5f * (Df + 30.0f); if (s_db > 0) s_db = 0; else if (s_db < -5) s_db = -5;
                s_dbd = s_db;
            } else if (smm == 3) {
                Dd = rd_c * Dd + (1.0 - rd_c) * d_d;
                s_dbd = 0.5 * (Dd + 30.0); if (s_dbd > 0) s_dbd = 0; else if (s_dbd < -5) s_dbd = -5;
                s_db = (float)s_dbd;
            } else if (smm == 4) {
                Dd = (double)rf_c * Dd + (1.0 - (double)rf_c) * d_d;
                s_dbd = 0.5 * (Dd + 30.0); if (s_dbd > 0) s_dbd = 0; else if (s_dbd < -5) s_dbd = -5;
                s_db = (float)s_dbd;
            } else {
                Dd = rd_c * Dd + (1.0 - rd_c) * (double)d_f;
                s_dbd = 0.5 * (Dd + 30.0); if (s_dbd > 0) s_dbd = 0; else if (s_dbd < -5) s_dbd = -5;
                s_db = (float)s_dbd;
            }
            float sf = 0;
            if (sfm == 0) sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
            else if (sfm == 1) sf = (float)(pow(10.0, (double)s_db / 20.0) * (1.0 + 1e-6));
            else if (sfm == 2) sf = powf(10.0f, s_db / 20.0f) * (1.0f + 1e-6f);
            else if (sfm == 3) sf = __exp10f(s_db / 20.0f) * (1.0f + 1e-6f);
            else if (sfm == 4) sf = (float)pow(10.0, s_dbd / 20.0) * (1.0f + 1e-6f);
            else if (sfm == 5) sf = (float)(pow(10.0, s_dbd / 20.0) * (1.0 + 1e-6));
            else sf = (float)(pow(10.0, s_dbd / 20.0) * (double)(1.0f + 1e-6f));

            if (is_act[b]) {
                int du = abs((int)f2u(sf) - (int)sf_or_u[b]);
                if (du) { miss++; if (du > max_du) max_du = du; }
            }
        }
        if (miss < best || miss <= 50) {
            if (miss < best) best = miss;
            printf("cm=%d rm=%d db=%d sm=%d sf=%d -> miss=%3d / %d (max_du=%d)\n",
                   cm, rm, dbm, smm, sfm, miss, total_act, max_du);
        }
    }
    return 0;
}
