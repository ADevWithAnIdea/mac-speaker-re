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

    /* Precompute bpL, bpR with vDSP_biquadm(ord=1, 3sec, 2ch) */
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
        const float *ins[2] = {inL+pos, inR+pos}; float *outs[2] = {bpL+pos, bpR+pos};
        vDSP_biquadm(sm3, ins, 1, outs, 1, n);
    }

    /* Precompute per-block energies ONCE so sweep takes <0.5s! */
    size_t n_blk = (n_frames + 511) / 512;
    float *eL_sv = malloc(n_blk*4), *eR_sv = malloc(n_blk*4), *bL_sv = malloc(n_blk*4), *bR_sv = malloc(n_blk*4);
    float *eL_ms = malloc(n_blk*4), *eR_ms = malloc(n_blk*4), *bL_ms = malloc(n_blk*4), *bR_ms = malloc(n_blk*4);
    size_t *ns = malloc(n_blk*sizeof(size_t));
    for (size_t b = 0; b < n_blk; b++) {
        size_t pos = b * 512;
        size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
        ns[b] = n;
        vDSP_svesq(inL+pos, 1, &eL_sv[b], n); vDSP_svesq(inR+pos, 1, &eR_sv[b], n);
        vDSP_svesq(bpL+pos, 1, &bL_sv[b], n); vDSP_svesq(bpR+pos, 1, &bR_sv[b], n);
        vDSP_measqv(inL+pos, 1, &eL_ms[b], n); vDSP_measqv(inR+pos, 1, &eR_ms[b], n);
        vDSP_measqv(bpL+pos, 1, &bL_ms[b], n); vDSP_measqv(bpR+pos, 1, &bR_ms[b], n);
    }

    /* Extract exact oracle sf for a few key blocks (187, 188, 201, 202, 203, 204, 205, 243, 302, 305)
     * Already known from step162! */
    const size_t key_blks[10] = {187, 188, 201, 202, 203, 204, 205, 243, 302, 305};
    const uint32_t key_tgts[10] = {
        0x3f173d43, 0x3f1f9ace, 0x3f3d1dcf, 0x3f3a5c4a, 0x3f365b7b,
        0x3f30d61b, 0x3f29f4cf, 0x3f12050e, 0x3f147a6f, 0x3f23d960
    };

    /* Sweep combinations of:
     * e_m: 0=svesq/(2n), 1=0.5*(measqvL+measqvR), 2=svesq_d/(2n)
     * r_m: 0=expf(-n/4800.f), 1=(float)exp(-n/4800.0), 2=powf(expf(-1.f/4800.f),n), 3=expf(-1.f/(0.1f*48000.f/(float)n))
     * sm_m: 0=fmaf(1-r, d-D, D), 1=D+(1-r)*(d-D), 2=r*D+(1-r)*d, 3=fmaf(r, D, (1-r)*d), 4=fmaf(1-r, d, r*D), 5=double D
     * d_m: 0=f64 20*log10(rb/(rf+1e-6)+1e-6), 1=f32 20*log10f(rb/(rf+1e-6f)+1e-6f), 2=f64 20*log10((double)rb/((double)rf+1e-6f)+1e-6f),
     *      3=f32 vDSP_vdbcon (20*log10f), 4=f64 20*log10(sqrt(eb)/(sqrt(ef)+1e-6)+1e-6)
     * p_m: 0=(float)(pow(10,s/20)*(double)(1+1e-6f)), 1=(float)pow(10,s/20)*(1+1e-6f), 2=powf(10,s/20)*(1+1e-6f), 3=__exp10f(s/20)*(1+1e-6f)
     */
    int best_score = 999999;
    for (int e_m = 0; e_m < 3; e_m++)
    for (int r_m = 0; r_m < 4; r_m++)
    for (int sm_m = 0; sm_m < 6; sm_m++)
    for (int d_m = 0; d_m < 4; d_m++)
    for (int p_m = 0; p_m < 4; p_m++) {
        float Df = 0.0f; double Dd = 0.0;
        int sum_abs_du = 0, n_exact = 0;
        int ki = 0;
        for (size_t b = 0; b <= 305; b++) {
            size_t n = ns[b];
            double rf_d, rb_d; float rf_f, rb_f;
            if (e_m == 0) {
                rf_f = sqrtf((eL_sv[b] + eR_sv[b]) / (float)(2 * n));
                rb_f = sqrtf((bL_sv[b] + bR_sv[b]) / (float)(2 * n));
                rf_d = rf_f; rb_d = rb_f;
            } else if (e_m == 1) {
                rf_f = sqrtf(0.5f * (eL_ms[b] + eR_ms[b]));
                rb_f = sqrtf(0.5f * (bL_ms[b] + bR_ms[b]));
                rf_d = rf_f; rb_d = rb_f;
            } else {
                rf_d = sqrt(((double)eL_sv[b] + (double)eR_sv[b]) / (double)(2 * n));
                rb_d = sqrt(((double)bL_sv[b] + (double)bR_sv[b]) / (double)(2 * n));
                rf_f = (float)rf_d; rb_f = (float)rb_d;
            }
            double d_d; float d_f;
            if (d_m == 0) { d_d = 20.0 * log10(rb_d / (rf_d + 1e-6) + 1e-6); d_f = (float)d_d; }
            else if (d_m == 1) { d_f = 20.0f * log10f(rb_f / (rf_f + 1e-6f) + 1e-6f); d_d = d_f; }
            else if (d_m == 2) { d_d = 20.0 * log10(rb_d / (rf_d + (double)1e-6f) + (double)1e-6f); d_f = (float)d_d; }
            else { float rat = rb_f / (rf_f + 1e-6f) + 1e-6f; float one = 1.0f; vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1); d_d = d_f; }

            float rf_r = 0.0f; double rd_r = exp(-(double)n / 4800.0);
            if (r_m == 0) rf_r = expf(-(float)n / 4800.0f);
            else if (r_m == 1) rf_r = (float)rd_r;
            else if (r_m == 2) rf_r = powf(expf(-1.0f / 4800.0f), (float)n);
            else rf_r = expf(-1.0f / (0.1f * 48000.0f / (float)n));

            float omr = 1.0f - rf_r;
            double s_d; float s_f;
            if (sm_m == 0)      { Df = fmaf(omr, d_f - Df, Df); s_f = 0.5f*(Df+30.0f); if(s_f>0)s_f=0; if(s_f<-5)s_f=-5; s_d=s_f; }
            else if (sm_m == 1) { Df = Df + omr * (d_f - Df);   s_f = 0.5f*(Df+30.0f); if(s_f>0)s_f=0; if(s_f<-5)s_f=-5; s_d=s_f; }
            else if (sm_m == 2) { Df = rf_r * Df + omr * d_f;   s_f = 0.5f*(Df+30.0f); if(s_f>0)s_f=0; if(s_f<-5)s_f=-5; s_d=s_f; }
            else if (sm_m == 3) { Df = fmaf(rf_r, Df, omr*d_f); s_f = 0.5f*(Df+30.0f); if(s_f>0)s_f=0; if(s_f<-5)s_f=-5; s_d=s_f; }
            else if (sm_m == 4) { Df = fmaf(omr, d_f, rf_r*Df); s_f = 0.5f*(Df+30.0f); if(s_f>0)s_f=0; if(s_f<-5)s_f=-5; s_d=s_f; }
            else                { Dd = rd_r * Dd + (1.0 - rd_r) * d_d; s_d = 0.5*(Dd+30.0); if(s_d>0)s_d=0; if(s_d<-5)s_d=-5; s_f=(float)s_d; }

            float sf;
            if (p_m == 0) sf = (float)(pow(10.0, s_d / 20.0) * (double)(1.0f + 1e-6f));
            else if (p_m == 1) sf = (float)pow(10.0, s_d / 20.0) * (1.0f + 1e-6f);
            else if (p_m == 2) sf = powf(10.0f, s_f / 20.0f) * (1.0f + 1e-6f);
            else sf = __exp10f(s_f / 20.0f) * (1.0f + 1e-6f);

            if (ki < 10 && b == key_blks[ki]) {
                int du = (int)f2u(sf) - (int)key_tgts[ki];
                sum_abs_du += abs(du);
                if (du == 0) n_exact++;
                ki++;
            }
        }
        if (sum_abs_du <= 5) {
            if (sum_abs_du < best_score) best_score = sum_abs_du;
            printf("e=%d r=%d sm=%d d=%d p=%d -> sum_abs_du=%2d (exact=%d/10)\n",
                   e_m, r_m, sm_m, d_m, p_m, sum_abs_du, n_exact);
        }
    }
    printf("Done. best_score=%d\n", best_score);
    return 0;
}
