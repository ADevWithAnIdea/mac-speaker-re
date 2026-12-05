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
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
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
    const int ks[3] = {0, 1, 0}; /* high-Q first */
    const int ishps[3] = {1, 1, 0};
    for (int s = 0; s < 3; s++) {
        double b0, b1, b2, a1, a2;
        if (coef_mode == 0) {
            /* Proakis/Mitra FMA (stage08_tone3 exact!) */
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
    size_t ns = 0, nsr = 0;
    float *sym = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/hf_sym_193.f32", &ns);
    float *sref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_sym_193.f32", &nsr);
    size_t nsf = ns / 2;
    float *sL = (float *)malloc(nsf*4), *sR = (float *)malloc(nsf*4);
    for (size_t i = 0; i < nsf; i++) { sL[i] = sym[2*i]; sR[i] = sym[2*i+1]; }

    vDSP_biquadm_Setup det0 = make_det_setup(0);
    vDSP_biquadm_Setup det1 = make_det_setup(1);

    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);

    /* First pre-run det0 and det1 on sym */
    float *bpL[2], *bpR[2];
    for (int cm = 0; cm < 2; cm++) {
        bpL[cm] = malloc(nsf*4); bpR[cm] = malloc(nsf*4);
        vDSP_biquadm_Setup d = cm ? det1 : det0;
        for (size_t pos = 0; pos < nsf; pos += 512) {
            size_t n = (nsf - pos < 512) ? (nsf - pos) : 512;
            const float *ins[2] = {sL+pos, sR+pos}; float *outs[2] = {bpL[cm]+pos, bpR[cm]+pos};
            vDSP_biquadm(d, ins, 1, outs, 1, n);
        }
    }

    /* Sweep combinations on hf_sym_193 (193 blocks)! */
    for (int cm = 0; cm < 2; cm++)
    for (int rms_m = 0; rms_m < 6; rms_m++)
    for (int db_m = 0; db_m < 6; db_m++)
    for (int r_m = 0; r_m < 4; r_m++)
    for (int sm_m = 0; sm_m < 4; sm_m++)
    for (int sf_m = 0; sf_m < 6; sf_m++) {
        float Df = 0.0f;
        double Dd = 0.0;
        int bad_blks = 0, sdiffs = 0;
        for (size_t pos = 0; pos < nsf; pos += 512) {
            size_t n = (nsf - pos < 512) ? (nsf - pos) : 512;
            const float *xL = sL+pos, *xR = sR+pos, *pL = bpL[cm]+pos, *pR = bpR[cm]+pos;
            float rf = 0, rb = 0;
            if (rms_m == 0) {
                float eL=0, eR=0, b1=0, b2=0;
                vDSP_svesq(xL,1,&eL,n); vDSP_svesq(xR,1,&eR,n);
                vDSP_svesq(pL,1,&b1,n); vDSP_svesq(pR,1,&b2,n);
                rf = sqrtf((eL+eR)/(float)(2*n)); rb = sqrtf((b1+b2)/(float)(2*n));
            } else if (rms_m == 1) {
                float eL=0, eR=0, b1=0, b2=0;
                vDSP_measqv(xL,1,&eL,n); vDSP_measqv(xR,1,&eR,n);
                vDSP_measqv(pL,1,&b1,n); vDSP_measqv(pR,1,&b2,n);
                rf = sqrtf(0.5f*(eL+eR)); rb = sqrtf(0.5f*(b1+b2));
            } else if (rms_m == 2) {
                float rL=0, rR=0, b1=0, b2=0;
                vDSP_rmsqv(xL,1,&rL,n); vDSP_rmsqv(xR,1,&rR,n);
                vDSP_rmsqv(pL,1,&b1,n); vDSP_rmsqv(pR,1,&b2,n);
                rf = 0.5f*(rL+rR); rb = 0.5f*(b1+b2);
            } else if (rms_m == 3) {
                float rL=0, rR=0, b1=0, b2=0;
                vDSP_rmsqv(xL,1,&rL,n); vDSP_rmsqv(xR,1,&rR,n);
                vDSP_rmsqv(pL,1,&b1,n); vDSP_rmsqv(pR,1,&b2,n);
                rf = sqrtf(0.5f*(rL*rL+rR*rR)); rb = sqrtf(0.5f*(b1*b1+b2*b2));
            } else if (rms_m == 4) {
                /* max(rL, rR) or sum */
                float eL=0, eR=0, b1=0, b2=0;
                vDSP_svesq(xL,1,&eL,n); vDSP_svesq(xR,1,&eR,n);
                vDSP_svesq(pL,1,&b1,n); vDSP_svesq(pR,1,&b2,n);
                rf = (float)sqrt(((double)eL+(double)eR)/(double)(2*n));
                rb = (float)sqrt(((double)b1+(double)b2)/(double)(2*n));
            } else {
                /* vDSP_svesq -> sqrtf(eL + eR) (no /2n needed since ratio cancels! Wait: +1e-6f does NOT cancel!) */
                float eL=0, eR=0, b1=0, b2=0;
                vDSP_svesq(xL,1,&eL,n); vDSP_svesq(xR,1,&eR,n);
                vDSP_svesq(pL,1,&b1,n); vDSP_svesq(pR,1,&b2,n);
                rf = sqrtf((eL+eR) * (1.0f / (float)(2*n)));
                rb = sqrtf((b1+b2) * (1.0f / (float)(2*n)));
            }
            float d_f = 0; double d_d = 0;
            if (db_m == 0) {
                float rat = rb / (rf + 1e-6f) + 1e-6f;
                float one = 1.0f;
                vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1);
                d_d = d_f;
            } else if (db_m == 1) {
                float rat = rb / (rf + 1e-6f) + 1e-6f;
                d_f = 20.0f * log10f(rat);
                d_d = d_f;
            } else if (db_m == 2) {
                d_d = 20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6);
                d_f = (float)d_d;
            } else if (db_m == 3) {
                /* 20*log10f(rb + 1e-6f*rf + ...) or (rb + 1e-6f) / (rf + 1e-6f) */
                float rat = (rb + 1e-12f) / (rf + 1e-6f);
                if (rat < 1e-6f) rat = 1e-6f;
                float one = 1.0f;
                vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1);
                d_d = d_f;
            } else if (db_m == 4) {
                /* 10*log10f(ms_bp / (ms_f + 1e-12f) + 1e-12f) */
                float rat = (rb*rb) / (rf*rf + 1e-12f) + 1e-12f;
                float one = 1.0f;
                vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 0);
                d_d = d_f;
            } else {
                /* vDSP_vdbcon(&num, &den) */
                float den = rf + 1e-6f;
                float num = rb + 1e-6f * den;
                vDSP_vdbcon(&num, 1, &den, &d_f, 1, 1, 1);
                d_d = d_f;
            }
            float rf_c = 0; double rd_c = 0;
            if (r_m == 0) { rf_c = expf(-(float)n / 4800.0f); rd_c = rf_c; }
            else if (r_m == 1) { rd_c = exp(-(double)n / 4800.0); rf_c = (float)rd_c; }
            else if (r_m == 2) { rf_c = exp2f(-(float)n / 4800.0f * 1.4426950408889634f); rd_c = rf_c; }
            else { rf_c = powf(expf(-1.0f / 4800.0f), (float)n); rd_c = rf_c; }

            float s_db = 0; double s_dbd = 0;
            if (sm_m == 0) {
                Df = fmaf(1.0f - rf_c, d_f - Df, Df);
                s_db = 0.5f * (Df + 30.0f);
                if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
                s_dbd = s_db;
            } else if (sm_m == 1) {
                Df = rf_c * Df + (1.0f - rf_c) * d_f;
                s_db = 0.5f * (Df + 30.0f);
                if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
                s_dbd = s_db;
            } else if (sm_m == 2) {
                Df = fmaf(rf_c, Df, (1.0f - rf_c) * d_f);
                s_db = fmaf(0.5f, Df, 15.0f);
                if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
                s_dbd = s_db;
            } else {
                Dd = rd_c * Dd + (1.0 - rd_c) * d_d;
                s_dbd = 0.5 * (Dd + 30.0);
                if (s_dbd > 0.0) s_dbd = 0.0; else if (s_dbd < -5.0) s_dbd = -5.0;
                s_db = (float)s_dbd;
            }

            float sf = 0;
            if (sf_m == 0) sf = (float)pow(10.0, s_dbd / 20.0) * (1.0f + 1e-6f);
            else if (sf_m == 1) sf = powf(10.0f, s_db / 20.0f) * (1.0f + 1e-6f);
            else if (sf_m == 2) sf = __exp10f(s_db / 20.0f) * (1.0f + 1e-6f);
            else if (sf_m == 3) sf = __exp10f(s_db * 0.05f) * (1.0f + 1e-6f);
            else if (sf_m == 4) sf = (float)(pow(10.0, s_dbd / 20.0) * (double)(1.0f + 1e-6f));
            else sf = expf(s_db * 0.11512925464970229f) * (1.0f + 1e-6f);

            float inv_sf = 1.0f / sf;
            float wL[512];
            for (size_t i=0;i<n;i++) {
                float uL=xL[i]*sf; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                wL[i]=uL;
            }
            vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3);
            int bd = 0;
            for (size_t i=0;i<n;i++) if (f2u(wL[i]*inv_sf) != f2u(sref[(pos+i)*2])) bd++;
            if (bd) { bad_blks++; sdiffs += bd; }
        }
        if (bad_blks <= 1) {
            printf("HIT! cm=%d rms=%d db=%d r=%d sm=%d sf=%d -> bad_blks=%d sdiffs=%d\n",
                   cm, rms_m, db_m, r_m, sm_m, sf_m, bad_blks, sdiffs);
        }
    }
    return 0;
}
