#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void design_3pt_d(double freq, double dB, double Q, double sr, double pre[5], double post[5]) {
    double w0 = 2.0 * M_PI * freq / sr;
    double G  = pow(10.0, dB / 20.0);
    double sig = w0 / (2.0 * Q);
    double a1 = -2.0 * exp(-sig) * cos(sqrt(w0*w0 - sig*sig));
    double a2 = exp(-2.0 * sig);
    double s32 = sqrt(3.0) * 0.5;
    double r1 = 1.0 + 0.5*a1 - 0.5*a2, i1 = s32*(a1 + a2);
    double r2 = 1.0 - 0.5*a1 - 0.5*a2, i2 = s32*(a1 - a2);
    double A1 = r1*r1 + i1*i1, A2 = r2*r2 + i2*i2;
    double w1 = M_PI/3.0, w2 = 2.0*M_PI/3.0;
    double d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
    double n1 = w0*w1*G/Q, k1 = w0*w1/Q;
    double n2 = w0*w2*G/Q, k2 = w0*w2/Q;
    double h1_sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1);
    double h2_sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2);
    double s0 = 1.0 + a1 + a2;
    double M0 = s0*s0, M1 = A1*h1_sq, M2 = A2*h2_sq;
    double B1 = M0 - 2.0*M1 + 2.0*M2;
    double B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
    double sB1 = sqrt(B1);
    double W = 0.5*(s0 + sB1), b1 = 0.5*(s0 - sB1);
    double b0 = 0.5*(W + sqrt(W*W + B2)), b2 = W - b0;
    post[0]=b0; post[1]=b1; post[2]=b2; post[3]=a1; post[4]=a2;
    pre[0]=1.0/b0; pre[1]=a1/b0; pre[2]=a2/b0; pre[3]=b1/b0; pre[4]=b2/b0;
}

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
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de12.f32", &nr);
    size_t nf = n4 / 4;
    float *xL = (float *)malloc(nf*4), *xR = (float *)malloc(nf*4);
    for (size_t i = 0; i < nf; i++) { xL[i] = in4[4*i+2]; xR[i] = in4[4*i+3]; }

    /* Detector vDSP_biquadm (3 sections, 2 ch, high-Q first!) */
    double det_c[30];
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float fcs[3] = {7000.0f, 7000.0f, 13000.0f};
    const int ords[3] = {4, 4, 2};
    const int ks[3] = {0, 1, 0}; /* high-Q first: k=0 -> sin(pi/8), k=1 -> sin(3*pi/8) */
    const int ishps[3] = {1, 1, 0};
    for (int s = 0; s < 3; s++) {
        float w0 = 2.0f * PIf * fcs[s] / 48000.0f;
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin((2 * ks[s] + 1) * PId / (2.0 * ords[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int c = 0; c < 2; c++) {
            det_c[s*10 + c*5 + 0] = b0;
            det_c[s*10 + c*5 + 1] = b1;
            det_c[s*10 + c*5 + 2] = b0;
            det_c[s*10 + c*5 + 3] = a1;
            det_c[s*10 + c*5 + 4] = a2;
        }
    }
    vDSP_biquadm_Setup det_setup = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    /* DeEsser vDSP_biquadm */
    double pre[5], post[5], pre2[10], post2[10];
    design_3pt_d(10000.0, 12.0, 1.0, 48000.0, pre, post);
    memcpy(pre2, pre, 40); memcpy(pre2+5, pre, 40);
    memcpy(post2, post, 40); memcpy(post2+5, post, 40);
    vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
    vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);

    /* Test BOTH orders:
     * ord=0: pre -> scale S -> vDSP_vpoly -> inv_S -> post
     * ord=1: scale S -> pre -> vDSP_vpoly -> post -> inv_S
     * Wait: on ord=0 vs ord=1, when S changes between blocks, does DeEsser filter x (unscaled) or S*x?!
     * HUGE QUESTION!! CHECK BOTH! */
    float poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float clamp = u2f(0x403dc28fu), neg_clamp = -clamp;
    float max_sat_lin = (float)pow(10.0, 12.0 / 20.0);

    for (int mode = 0; mode < 2; mode++) {
        vDSP_biquadm_ResetState(det_setup);
        vDSP_biquadm_ResetState(sp);
        vDSP_biquadm_ResetState(sb);
        float det_D = 0.0f;
        double sum_sig = 0.0, sum_err = 0.0;
        double max_abs = 0.0;
        int diffs = 0, max_ulp = 0;
        int first_bad_blk = -1;
        for (size_t pos = 0; pos < nf; pos += 512) {
            int n = (int)((nf - pos < 512) ? (nf - pos) : 512);
            float bL[512], bR[512], wL[512], wR[512], oL[512], oR[512];
            const float *din[2] = {xL+pos, xR+pos}; float *dout[2] = {bL, bR};
            vDSP_biquadm(det_setup, din, 1, dout, 1, (vDSP_Length)n);
            float ssL=0, ssR=0, sbfL=0, sbfR=0;
            vDSP_svesq(xL+pos, 1, &ssL, (vDSP_Length)n);
            vDSP_svesq(xR+pos, 1, &ssR, (vDSP_Length)n);
            vDSP_svesq(bL, 1, &sbfL, (vDSP_Length)n);
            vDSP_svesq(bR, 1, &sbfR, (vDSP_Length)n);
            float rf = sqrtf((ssL + ssR) / (float)(2 * n));
            float rb = sqrtf((sbfL + sbfR) / (float)(2 * n));
            float ratio = (rb + 1e-12f) / (rf + 1e-6f);
            float d_blk = 20.0f * log10f(ratio);
            if (d_blk < -120.0f) d_blk = -120.0f;
            float r_blk = expf(-(float)n / (0.1f * 48000.0f));
            det_D = r_blk * det_D + (1.0f - r_blk) * d_blk;
            float s_db = 0.5f * (det_D + 30.0f);
            if (s_db > 0.0f) s_db = 0.0f;
            if (s_db < -5.0f) s_db = -5.0f;
            float S = powf(10.0f, s_db / 20.0f);
            float pkL=0, pkR=0;
            vDSP_maxmgv(xL+pos, 1, &pkL, (vDSP_Length)n);
            vDSP_maxmgv(xR+pos, 1, &pkR, (vDSP_Length)n);
            float pk = pkL > pkR ? pkL : pkR;
            if (pk > max_sat_lin) S *= max_sat_lin / pk;
            float invS = 1.0f / S;

            if (mode == 0) {
                /* pre -> S -> poly -> invS -> post */
                const float *pi[2] = {xL+pos, xR+pos}; float *po[2] = {wL, wR};
                vDSP_biquadm(sp, pi, 1, po, 1, (vDSP_Length)n);
                vDSP_vsmul(wL, 1, &S, wL, 1, (vDSP_Length)n);
                vDSP_vsmul(wR, 1, &S, wR, 1, (vDSP_Length)n);
                vDSP_vclip(wL, 1, &neg_clamp, &clamp, wL, 1, (vDSP_Length)n);
                vDSP_vclip(wR, 1, &neg_clamp, &clamp, wR, 1, (vDSP_Length)n);
                vDSP_vpoly(poly, 1, wL, 1, wL, 1, (vDSP_Length)n, 3);
                vDSP_vpoly(poly, 1, wR, 1, wR, 1, (vDSP_Length)n, 3);
                vDSP_vsmul(wL, 1, &invS, wL, 1, (vDSP_Length)n);
                vDSP_vsmul(wR, 1, &invS, wR, 1, (vDSP_Length)n);
                const float *bi[2] = {wL, wR}; float *bo[2] = {oL, oR};
                vDSP_biquadm(sb, bi, 1, bo, 1, (vDSP_Length)n);
            } else {
                /* S -> pre -> poly -> post -> invS */
                vDSP_vsmul(xL+pos, 1, &S, wL, 1, (vDSP_Length)n);
                vDSP_vsmul(xR+pos, 1, &S, wR, 1, (vDSP_Length)n);
                const float *pi[2] = {wL, wR}; float *po[2] = {oL, oR};
                vDSP_biquadm(sp, pi, 1, po, 1, (vDSP_Length)n);
                vDSP_vclip(oL, 1, &neg_clamp, &clamp, oL, 1, (vDSP_Length)n);
                vDSP_vclip(oR, 1, &neg_clamp, &clamp, oR, 1, (vDSP_Length)n);
                vDSP_vpoly(poly, 1, oL, 1, oL, 1, (vDSP_Length)n, 3);
                vDSP_vpoly(poly, 1, oR, 1, oR, 1, (vDSP_Length)n, 3);
                const float *bi[2] = {oL, oR}; float *bo[2] = {wL, wR};
                vDSP_biquadm(sb, bi, 1, bo, 1, (vDSP_Length)n);
                vDSP_vsmul(wL, 1, &invS, oL, 1, (vDSP_Length)n);
                vDSP_vsmul(wR, 1, &invS, oR, 1, (vDSP_Length)n);
            }
            for (int i = 0; i < n; i++) {
                float rL = ref[2*(pos+i)], rR = ref[2*(pos+i)+1];
                float got[2] = {oL[i], oR[i]}, rr[2] = {rL, rR};
                for (int c = 0; c < 2; c++) {
                    double e = (double)got[c] - (double)rr[c];
                    sum_sig += (double)rr[c] * (double)rr[c];
                    sum_err += e * e;
                    if (fabs(e) > max_abs) max_abs = fabs(e);
                    uint32_t ua = f2u(got[c]), ub = f2u(rr[c]);
                    if (ua != ub) {
                        diffs++;
                        if (first_bad_blk < 0 && fabs(e) > 1e-6) first_bad_blk = (int)(pos / 512);
                        int32_t ia = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
                        int32_t ib = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
                        int u = abs(ia - ib);
                        if (u > max_ulp) max_ulp = u;
                    }
                }
            }
        }
        double snr = 10.0 * log10(sum_sig / (sum_err + 1e-30));
        printf("mode=%d (%s): SNR=%.2f dB | max_abs=%.3e | diffs=%d / %zu | max_ulp=%d | first_blk>1e-6=%d\n",
               mode, mode==0 ? "pre->S->poly->invS->post" : "S->pre->poly->post->invS",
               snr, max_abs, diffs, nr, max_ulp, first_bad_blk);
    }
    return 0;
}
