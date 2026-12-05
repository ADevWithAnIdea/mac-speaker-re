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
            det_c[s*10 + c*5 + 0] = b0;
            det_c[s*10 + c*5 + 1] = b1;
            det_c[s*10 + c*5 + 2] = b2;
            det_c[s*10 + c*5 + 3] = a1;
            det_c[s*10 + c*5 + 4] = a2;
        }
    }
    return vDSP_biquadm_CreateSetup(det_c, 3, 2);
}

int main(void) {
    size_t n4 = 0, nr = 0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nr);
    size_t nf = n4 / 4;
    float *xL = malloc(nf*4), *xR = malloc(nf*4);
    for (size_t i = 0; i < nf; i++) { xL[i] = in4[4*i+2]; xR[i] = in4[4*i+3]; }

    vDSP_biquadm_Setup det[2] = {make_det_setup(0), make_det_setup(1)};
    float *bpL[2], *bpR[2];
    for (int cm = 0; cm < 2; cm++) {
        bpL[cm] = malloc(nf*4); bpR[cm] = malloc(nf*4);
        for (size_t pos = 0; pos < nf; pos += 512) {
            size_t n = (nf - pos < 512) ? (nf - pos) : 512;
            const float *ins[2] = {xL+pos, xR+pos}; float *outs[2] = {bpL[cm]+pos, bpR[cm]+pos};
            vDSP_biquadm(det[cm], ins, 1, outs, 1, n);
        }
    }

    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);

    /* Test top candidates on FULL system_sounds (1,226,268 samples)! */
    int best_nd = 999999999;
    for (int cm = 0; cm < 2; cm++)
    for (int rms_m = 0; rms_m < 4; rms_m++) /* 0=svesq, 1=measqv, 2=rmsqv_avg, 3=rmsqv_rms */
    for (int db_m = 0; db_m < 3; db_m++) /* 0=vdbcon(rat), 1=20*log10f(rat), 2=double log10 */
    for (int sm_m = 0; sm_m < 4; sm_m++) /* 0=fma(omr,d-D,D), 1=r*D+omr*d, 2=fma(r,D,omr*d)+fma(0.5,D,15), 3=double D */
    for (int sf_m = 0; sf_m < 4; sf_m++) { /* 0=double pow*(1+1e-6f), 1=powf*(1+1e-6f), 2=__exp10f*(1+1e-6f), 3=__exp10f(s*0.05f)*(1+1e-6f) */
        float Df = 0.0f; double Dd = 0.0;
        int nd = 0, n_dblk = 0;
        for (size_t pos = 0; pos < nf; pos += 512) {
            size_t n = (nf - pos < 512) ? (nf - pos) : 512;
            const float *inL = xL+pos, *inR = xR+pos, *pL = bpL[cm]+pos, *pR = bpR[cm]+pos;
            float rf = 0, rb = 0;
            if (rms_m == 0) {
                float eL=0, eR=0, b1=0, b2=0;
                vDSP_svesq(inL,1,&eL,n); vDSP_svesq(inR,1,&eR,n);
                vDSP_svesq(pL,1,&b1,n); vDSP_svesq(pR,1,&b2,n);
                rf = sqrtf((eL+eR)/(float)(2*n)); rb = sqrtf((b1+b2)/(float)(2*n));
            } else if (rms_m == 1) {
                float eL=0, eR=0, b1=0, b2=0;
                vDSP_measqv(inL,1,&eL,n); vDSP_measqv(inR,1,&eR,n);
                vDSP_measqv(pL,1,&b1,n); vDSP_measqv(pR,1,&b2,n);
                rf = sqrtf(0.5f*(eL+eR)); rb = sqrtf(0.5f*(b1+b2));
            } else if (rms_m == 2) {
                float rL=0, rR=0, b1=0, b2=0;
                vDSP_rmsqv(inL,1,&rL,n); vDSP_rmsqv(inR,1,&rR,n);
                vDSP_rmsqv(pL,1,&b1,n); vDSP_rmsqv(pR,1,&b2,n);
                rf = 0.5f*(rL+rR); rb = 0.5f*(b1+b2);
            } else {
                float rL=0, rR=0, b1=0, b2=0;
                vDSP_rmsqv(inL,1,&rL,n); vDSP_rmsqv(inR,1,&rR,n);
                vDSP_rmsqv(pL,1,&b1,n); vDSP_rmsqv(pR,1,&b2,n);
                rf = sqrtf(0.5f*(rL*rL+rR*rR)); rb = sqrtf(0.5f*(b1*b1+b2*b2));
            }
            float d_f = 0; double d_d = 0;
            if (db_m == 0) {
                float rat = rb / (rf + 1e-6f) + 1e-6f, one = 1.0f;
                vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1); d_d = d_f;
            } else if (db_m == 1) {
                float rat = rb / (rf + 1e-6f) + 1e-6f;
                d_f = 20.0f * log10f(rat); d_d = d_f;
            } else {
                d_d = 20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6);
                d_f = (float)d_d;
            }
            float r = expf(-(float)n / 4800.0f), omr = 1.0f - r;
            float s_db = 0; double s_dbd = 0;
            if (sm_m == 0) {
                Df = fmaf(omr, d_f - Df, Df);
                s_db = 0.5f * (Df + 30.0f);
                if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
                s_dbd = s_db;
            } else if (sm_m == 1) {
                Df = r * Df + omr * d_f;
                s_db = 0.5f * (Df + 30.0f);
                if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
                s_dbd = s_db;
            } else if (sm_m == 2) {
                Df = fmaf(r, Df, omr * d_f);
                s_db = fmaf(0.5f, Df, 15.0f);
                if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
                s_dbd = s_db;
            } else {
                double rd = exp(-(double)n / 4800.0);
                Dd = rd * Dd + (1.0 - rd) * d_d;
                s_dbd = 0.5 * (Dd + 30.0);
                if (s_dbd > 0.0) s_dbd = 0.0; else if (s_dbd < -5.0) s_dbd = -5.0;
                s_db = (float)s_dbd;
            }
            float sf = 0;
            if (sf_m == 0) sf = (float)pow(10.0, s_dbd / 20.0) * (1.0f + 1e-6f);
            else if (sf_m == 1) sf = powf(10.0f, s_db / 20.0f) * (1.0f + 1e-6f);
            else if (sf_m == 2) sf = __exp10f(s_db / 20.0f) * (1.0f + 1e-6f);
            else sf = __exp10f(s_db * 0.05f) * (1.0f + 1e-6f);
            float inv_sf = 1.0f / sf;
            float wL[512], wR[512];
            for (size_t i=0;i<n;i++) {
                float uL=inL[i]*sf; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                float uR=inR[i]*sf; if(uR>sat_clamp)uR=sat_clamp; else if(uR<-sat_clamp)uR=-sat_clamp;
                wL[i]=uL; wR[i]=uR;
            }
            vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3);
            vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
            int bd = 0;
            for (size_t i=0;i<n;i++) {
                if (f2u(wL[i]*inv_sf) != f2u(ref[(pos+i)*2])) bd++;
                if (f2u(wR[i]*inv_sf) != f2u(ref[(pos+i)*2+1])) bd++;
            }
            if (bd) { n_dblk++; nd += bd; }
        }
        if (nd < best_nd + 5000 || nd < 20000) {
            if (nd < best_nd) best_nd = nd;
            printf("FULL cm=%d rms=%d db=%d sm=%d sf=%d -> nd=%6d / 1226268 (%4d diff blks)\n",
                   cm, rms_m, db_m, sm_m, sf_m, nd, n_dblk);
        }
    }
    return 0;
}
