#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void butter_sec_d(double fc, double sr, double q, int hp, double out[5]) {
    double K = tan(M_PI * fc / sr);
    double norm = 1.0 / (1.0 + K / q + K * K);
    if (hp) { out[0] = norm; out[1] = -2.0 * norm; out[2] = norm; }
    else    { out[0] = K * K * norm; out[1] = 2.0 * out[0]; out[2] = out[0]; }
    out[3] = 2.0 * (K * K - 1.0) * norm;
    out[4] = (1.0 - K / q + K * K) * norm;
}

static void read_f32(const char *path, float **out, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    *out = malloc((size_t)sz); fread(*out, 1, (size_t)sz, f); fclose(f);
    *n_out = (size_t)sz / 4;
}

int main(void) {
    float *tone3, *ref_hf;
    size_t nt, nr;
    read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &tone3, &nt);
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &ref_hf, &nr);
    size_t n_frames = nt / 4;
    float *inL = malloc(n_frames * 4), *inR = malloc(n_frames * 4);
    for (size_t i = 0; i < n_frames; i++) { inL[i] = tone3[4*i+2]; inR[i] = tone3[4*i+3]; }

    /* Precompute filtered bpL, bpR ONCE using vDSP_biquadm(ord=1, 3sec, 2ch)! */
    double secs[3][5];
    butter_sec_d(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 3.0 / 8.0)), 1, secs[0]);
    butter_sec_d(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 1.0 / 8.0)), 1, secs[1]);
    butter_sec_d(13000.0, 48000.0, 1.0 / sqrt(2.0), 0, secs[2]);
    double c30[30];
    for (int s = 0; s < 3; s++) {
        memcpy(c30 + (s * 2 + 0) * 5, secs[s], 40);
        memcpy(c30 + (s * 2 + 1) * 5, secs[s], 40);
    }
    vDSP_biquadm_Setup sm3 = vDSP_biquadm_CreateSetup(c30, 3, 2);
    float *bpL = malloc(n_frames * 4), *bpR = malloc(n_frames * 4);
    for (size_t pos = 0; pos < n_frames; pos += 512) {
        size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
        const float *ins[2] = {inL + pos, inR + pos};
        float *outs[2] = {bpL + pos, bpR + pos};
        vDSP_biquadm(sm3, ins, 1, outs, 1, n);
    }

    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);

    /* Sweep EVERY possible RMS / dB / smoother / pow / sf formula on prefiltered bpL, bpR!
     * rms_m: 0=svesq+sqrtf((eL+eR)/(2n)), 1=rmsqv+sqrtf(0.5*(rL^2+rR^2)), 2=svesq_d+sqrt, 3=scalar f32 sum+sqrtf, 4=svesq+sqrtf(eL/n+eR/n)*sqrt(0.5)
     * log_m: 0=f64 20*log10(rb/(rf+1e-6)+1e-6), 1=f32 20*log10f(rb/(rf+1e-6f)+1e-6f), 2=f64 10*log10(e_bp/(e_full+1e-12)+1e-12), 3=f32 10*log10f(...)
     * sm_m:  0=f32 fmaf(1-r, d-D, D) r=expf, 1=f32 r*D+(1-r)*d r=expf, 2=f64 D r=exp, 3=f32 fmaf r=(float)exp
     * pow_m: 0=f64 pow(10,s/20), 1=f32 powf(10,s/20), 2=f32 __exp10f(s/20), 3=f32 expf(s*ln10/20), 4=f32 powf(10,s*0.05f)
     * mul_m: 0=(float)(S_det_d * (double)(1.0f+1e-6f)), 1=S_det_f * (1.0f+1e-6f), 2=(float)(S_det_d * (1.0 + 1e-6))
     */
    size_t best_nd = 99999999;
    float bL[512], bR[512], wL[512], wR[512];
    for (int rms_m = 0; rms_m < 4; rms_m++)
    for (int log_m = 0; log_m < 4; log_m++)
    for (int sm_m  = 0; sm_m  < 4; sm_m++)
    for (int pow_m = 0; pow_m < 5; pow_m++)
    for (int mul_m = 0; mul_m < 3; mul_m++) {
        float Df = 0.0f; double Dd = 0.0;
        size_t nd = 0;
        for (size_t pos = 0; pos < n_frames; pos += 512) {
            size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
            const float *xL = inL + pos, *xR = inR + pos, *pL = bpL + pos, *pR = bpR + pos;
            double rf_d = 0, rb_d = 0, ef_d = 0, eb_d = 0;
            float rf_f = 0, rb_f = 0, ef_f = 0, eb_f = 0;
            if (rms_m == 0) {
                float eL=0, eR=0, bLs=0, bRs=0;
                vDSP_svesq(xL,1,&eL,n); vDSP_svesq(xR,1,&eR,n);
                vDSP_svesq(pL,1,&bLs,n); vDSP_svesq(pR,1,&bRs,n);
                ef_f = (eL + eR) / (float)(2 * n); eb_f = (bLs + bRs) / (float)(2 * n);
                rf_f = sqrtf(ef_f); rb_f = sqrtf(eb_f);
                rf_d = rf_f; rb_d = rb_f; ef_d = ef_f; eb_d = eb_f;
            } else if (rms_m == 1) {
                float rL=0, rR=0, b1=0, b2=0;
                vDSP_rmsqv(xL,1,&rL,n); vDSP_rmsqv(xR,1,&rR,n);
                vDSP_rmsqv(pL,1,&b1,n); vDSP_rmsqv(pR,1,&b2,n);
                ef_f = 0.5f * (rL*rL + rR*rR); eb_f = 0.5f * (b1*b1 + b2*b2);
                rf_f = sqrtf(ef_f); rb_f = sqrtf(eb_f);
                rf_d = rf_f; rb_d = rb_f; ef_d = ef_f; eb_d = eb_f;
            } else if (rms_m == 2) {
                double e=0, b=0;
                for (size_t i=0;i<n;i++) { e += (double)xL[i]*xL[i] + (double)xR[i]*xR[i]; b += (double)pL[i]*pL[i] + (double)pR[i]*pR[i]; }
                ef_d = e / (2.0 * n); eb_d = b / (2.0 * n);
                rf_d = sqrt(ef_d); rb_d = sqrt(eb_d);
                rf_f = (float)rf_d; rb_f = (float)rb_d; ef_f = (float)ef_d; eb_f = (float)eb_d;
            } else {
                float e=0, b=0;
                for (size_t i=0;i<n;i++) { e += xL[i]*xL[i] + xR[i]*xR[i]; b += pL[i]*pL[i] + pR[i]*pR[i]; }
                ef_f = e / (float)(2 * n); eb_f = b / (float)(2 * n);
                rf_f = sqrtf(ef_f); rb_f = sqrtf(eb_f);
                rf_d = rf_f; rb_d = rb_f; ef_d = ef_f; eb_d = eb_f;
            }

            double d_d; float d_f;
            if (log_m == 0)      { d_d = 20.0 * log10(rb_d / (rf_d + 1e-6) + 1e-6); d_f = (float)d_d; }
            else if (log_m == 1) { d_f = 20.0f * log10f(rb_f / (rf_f + 1e-6f) + 1e-6f); d_d = d_f; }
            else if (log_m == 2) { d_d = 10.0 * log10(eb_d / (ef_d + 1e-12) + 1e-12); d_f = (float)d_d; }
            else                 { d_f = 10.0f * log10f(eb_f / (ef_f + 1e-12f) + 1e-12f); d_d = d_f; }

            double sd; float sf_db;
            if (sm_m == 0) {
                float r = expf(-(float)n / 4800.0f);
                Df = fmaf(1.0f - r, d_f - Df, Df);
                sf_db = 0.5f * (Df + 30.0f); if (sf_db > 0) sf_db = 0; if (sf_db < -5) sf_db = -5; sd = sf_db;
            } else if (sm_m == 1) {
                float r = expf(-(float)n / 4800.0f);
                Df = r * Df + (1.0f - r) * d_f;
                sf_db = 0.5f * (Df + 30.0f); if (sf_db > 0) sf_db = 0; if (sf_db < -5) sf_db = -5; sd = sf_db;
            } else if (sm_m == 2) {
                double r = exp(-(double)n / 4800.0);
                Dd = r * Dd + (1.0 - r) * d_d;
                sd = 0.5 * (Dd + 30.0); if (sd > 0) sd = 0; if (sd < -5) sd = -5; sf_db = (float)sd;
            } else {
                float r = (float)exp(-(double)n / 4800.0);
                Df = fmaf(1.0f - r, d_f - Df, Df);
                sf_db = 0.5f * (Df + 30.0f); if (sf_db > 0) sf_db = 0; if (sf_db < -5) sf_db = -5; sd = sf_db;
            }

            double Sd; float Sf;
            if (pow_m == 0)      { Sd = pow(10.0, sd / 20.0); Sf = (float)Sd; }
            else if (pow_m == 1) { Sf = powf(10.0f, sf_db / 20.0f); Sd = Sf; }
            else if (pow_m == 2) { Sf = __exp10f(sf_db / 20.0f); Sd = Sf; }
            else if (pow_m == 3) { Sf = expf(sf_db * 0.11512925464970229f); Sd = Sf; }
            else                 { Sf = powf(10.0f, sf_db * 0.05f); Sd = Sf; }

            float sf = (mul_m == 0) ? (float)(Sd * (double)(1.0f + 1e-6f))
                     : (mul_m == 1) ? (Sf * (1.0f + 1e-6f))
                     : (float)(Sd * (1.0 + 1e-6));
            float inv_sf = 1.0f / sf;
            for (size_t i = 0; i < n; i++) {
                float uL = xL[i] * sf; if (uL > sat_clamp) uL = sat_clamp; else if (uL < -sat_clamp) uL = -sat_clamp;
                float uR = xR[i] * sf; if (uR > sat_clamp) uR = sat_clamp; else if (uR < -sat_clamp) uR = -sat_clamp;
                bL[i] = uL; bR[i] = uR;
            }
            vDSP_vpoly(sat_poly, 1, bL, 1, wL, 1, n, 3);
            vDSP_vpoly(sat_poly, 1, bR, 1, wR, 1, n, 3);
            for (size_t i = 0; i < n; i++) {
                if (f2u(wL[i] * inv_sf) != f2u(ref_hf[(pos+i)*2])) nd++;
                if (f2u(wR[i] * inv_sf) != f2u(ref_hf[(pos+i)*2+1])) nd++;
            }
            if (nd > best_nd + 5000 && nd > 30000) break;
        }
        if (nd < 30000) {
            if (nd < best_nd) best_nd = nd;
            printf("rms=%d log=%d sm=%d pow=%d mul=%d -> nd=%zu / 1226268\n",
                   rms_m, log_m, sm_m, pow_m, mul_m, nd);
        }
    }
    printf("Done. best_nd=%zu\n", best_nd);
    return 0;
}
