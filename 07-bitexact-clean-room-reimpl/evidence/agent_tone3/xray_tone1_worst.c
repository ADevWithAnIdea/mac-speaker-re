/* X-ray worst blocks of 03_Tone1 (62.37 dB) & Tone2 Slot 3 (70.14 dB) with exact 44-knot BSP3 LUT!
 * Prints chronological block-by-block comparison: rms, env_our, G_our, G_ora (exact least-squares fit),
 * fit_res (proving BP_L/R exactness), and dG = G_our - G_ora!
 */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double PId = 3.14159265358979323846;

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static inline double bq_step(Bq *f, double x) {
    double y = f->b0 * x + f->z1;
    f->z1 = f->b1 * x - f->a1 * y + f->z2;
    f->z2 = f->b2 * x - f->a2 * y;
    return y;
}
static void bq_bp(Bq *f, double f0, double Q, double fs) {
    double K = tan(PId * f0 / fs), d = 1.0 + K/Q + K*K;
    f->b0 = (K/Q)/d; f->b1 = 0; f->b2 = -f->b0;
    f->a1 = 2*(K*K - 1)/d; f->a2 = (1 - K/Q + K*K)/d;
    f->z1 = f->z2 = 0;
}

static inline double gain_db_bsp3(double lvl_db, double T, double slope, double g_max_abs) {
    const double STEP = 100.0 / 43.0;
    double pos = (lvl_db + 100.0) / STEP;
    if (pos < 0.0) pos = 0.0; if (pos > 43.0) pos = 43.0;
    int k = (int)floor(pos); double t = pos - k, om = 1.0 - t;
    double ws[4] = { om*om*om/6.0, (3*t*t*t-6*t*t+4)/6.0, (-3*t*t*t+3*t*t+3*t+1)/6.0, t*t*t/6.0 };
    double acc = 0.0;
    for (int j = 0; j < 4; j++) {
        int idx = k + j - 1; if (idx < 0) idx = 0; if (idx > 43) idx = 43;
        double L = -100.0 + idx * STEP;
        double raw = slope * (L - T);
        if (raw < 0.0) raw = 0.0; if (raw > g_max_abs) raw = g_max_abs;
        acc += ws[j] * raw;
    }
    return -acc;
}

static void load_f32_stereo(const char *path, float *L, float *R, size_t n) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float *buf = malloc(2*n*4); fread(buf, 4, 2*n, f); fclose(f);
    for (size_t i = 0; i < n; i++) { L[i] = buf[2*i]; R[i] = buf[2*i+1]; }
    free(buf);
}

static void run_hp3_90(const float *inL, const float *inR, float *outL, float *outR, size_t N) {
    float PIf = 3.14159265358979323846f, w0 = 2.0f*PIf*90.0f/48000.0f, cw = cosf(w0), sw = sinf(w0);
    float sp = (float)sin(PId/6.0), a2 = fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1 = -(1.0f+a2)*cw;
    float b0 = ((1.0f-a1)+a2)*0.25f, cot_w = (float)(1.0/tan((double)PIf*90.0/48000.0));
    float a1_1 = (1.0f-cot_w)/(1.0f+cot_w), b0_1 = (1.0f-a1_1)*0.5f;
    double c[20] = {b0,-2*b0,b0,a1,a2, b0,-2*b0,b0,a1,a2, b0_1,-b0_1,0,a1_1,0, b0_1,-b0_1,0,a1_1,0};
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c, 2, 2);
    for (size_t pos = 0; pos < N; pos += 512) {
        size_t m = (pos+512<=N)?512:(N-pos);
        const float *in[2]={inL+pos,inR+pos}; float *out[2]={outL+pos,outR+pos};
        vDSP_biquadm(s, in, 1, out, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(s);
}

static void xray(const char *name, const float *inL, const float *inR, const float *refL, const float *refR,
                 size_t N, double f0, double Q, double g_max, double ratio, double thresh,
                 double att_ms, double rel_ms) {
    const double fs = 48000.0; const size_t bs = 512;
    Bq bp_sc, bp_L, bp_R;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    double Kl = tan(PId*20.0/fs), Ql = 0.642, dl = 1.0 + Kl/Ql + Kl*Kl;
    double cl[5] = { (float)(Kl*Kl/dl), 2*(float)(Kl*Kl/dl), (float)(Kl*Kl/dl),
                     (float)(2*(Kl*Kl-1)/dl), (float)((1-Kl/Ql+Kl*Kl)/dl) };
    vDSP_biquadm_Setup lpg = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float wi[512], wo[512]; for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(lpg,in,1,out,1,512);}

    int nblk = (int)(N / 512);
    double *berr = calloc(nblk, sizeof(double));
    double *bfit = calloc(nblk, sizeof(double));
    double *b_rms = calloc(nblk, sizeof(double));
    double *b_env = calloc(nblk, sizeof(double));
    double *b_gt  = calloc(nblk, sizeof(double));
    double *b_gour= calloc(nblk, sizeof(double));
    double *b_gora= calloc(nblk, sizeof(double));

    double slope = 1.0 - 1.0/ratio, max_cut = fabs(g_max);
    double dt = 512.0 / fs;
    double a_att = exp(-dt / (att_ms * 1e-3)), a_rel = exp(-dt / (rel_ms * 1e-3));
    double env = 0.0;
    float gin[512], gout[512];
    double se = 0, se_fit = 0, sr = 0;

    for (int bi = 0; bi < nblk; bi++) {
        size_t pos = (size_t)bi * 512;
        double acc = 0;
        for (size_t k = 0; k < 512; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
        double rms = sqrt(acc / 512.0);
        env = (rms > env) ? (a_att*env + (1-a_att)*rms) : (a_rel*env + (1-a_rel)*rms);
        double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
        float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut)/20.0);
        for (size_t k = 0; k < 512; k++) gin[k] = gt;
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, 512);

        double bpLb[512], bpRb[512], num=0, den=0, gmean=0;
        for (size_t k = 0; k < 512; k++) {
            size_t i = pos + k;
            double bL = bq_step(&bp_L, inL[i]), bR = bq_step(&bp_R, inR[i]);
            bpLb[k] = bL; bpRb[k] = bR;
            double gl = gout[k]; gmean += gl;
            double yL = inL[i] + (gl-1)*bL, yR = inR[i] + (gl-1)*bR;
            double eL = yL - refL[i], eR = yR - refR[i];
            berr[bi] += eL*eL + eR*eR;
            if (bi >= 8) { se += eL*eL + eR*eR; sr += (double)refL[i]*refL[i] + (double)refR[i]*refR[i]; }
            num += (refL[i] - inL[i])*bL + (refR[i] - inR[i])*bR;
            den += bL*bL + bR*bR;
        }
        double gfit = (den > 1e-12) ? (1.0 + num/den) : (gmean/512.0);
        for (size_t k = 0; k < 512; k++) {
            size_t i = pos + k;
            double eL = (inL[i] + (gfit-1)*bpLb[k]) - refL[i];
            double eR = (inR[i] + (gfit-1)*bpRb[k]) - refR[i];
            bfit[bi] += eL*eL + eR*eR;
            if (bi >= 8) se_fit += eL*eL + eR*eR;
        }
        b_rms[bi] = 20*log10(rms + 1e-30) - 3.0103;
        b_env[bi] = lvl;
        b_gt[bi]  = gt;
        b_gour[bi]= gmean / 512.0;
        b_gora[bi]= gfit;
    }
    vDSP_biquadm_DestroySetup(lpg);
    printf("\n=== %s ===\n", name);
    printf("  Our SNR = %.2f dB | 512-blk constant-G BP ceiling = %.2f dB\n", 10*log10(sr/se), 10*log10(sr/se_fit));
    int worst = 8;
    for (int bi = 8; bi < nblk; bi++) if (berr[bi] > berr[worst]) worst = bi;
    printf("  Worst block = %d (err=%.3e). Chronological window [%d..%d]:\n", worst, sqrt(berr[worst]/1024), worst-5, worst+12);
    printf("  blk  |  rms_dB   env_dB |  gt_in   g_our   g_ora |    dG    | err_rms  fit_rms\n");
    for (int bi = worst - 5; bi <= worst + 12 && bi < nblk; bi++) {
        if (bi < 0) continue;
        printf("  %4d | %+7.2f  %+7.2f | %.5f %.5f %.5f | %+.5f | %.2e %.2e\n",
               bi, b_rms[bi], b_env[bi], b_gt[bi], b_gour[bi], b_gora[bi],
               b_gour[bi] - b_gora[bi], sqrt(berr[bi]/1024), sqrt(bfit[bi]/1024));
    }
    /* Also print top 6 distinct worst blocks */
    printf("  Top 6 worst blocks overall:\n");
    double *tmp = malloc(nblk * sizeof(double)); memcpy(tmp, berr, nblk * sizeof(double));
    for (int t = 0; t < 6; t++) {
        int w = 8;
        for (int bi = 8; bi < nblk; bi++) if (tmp[bi] > tmp[w]) w = bi;
        printf("    blk %4d: rms=%+6.2f env=%+6.2f | gt=%.5f our=%.5f ora=%.5f (dG=%+.5f) | err=%.2e fit=%.2e\n",
               w, b_rms[w], b_env[w], b_gt[w], b_gour[w], b_gora[w], b_gour[w]-b_gora[w], sqrt(berr[w]/1024), sqrt(bfit[w]/1024));
        for (int j = w - 3; j <= w + 3; j++) if (j >= 0 && j < nblk) tmp[j] = -1;
    }
    free(tmp); free(berr); free(bfit); free(b_rms); free(b_env); free(b_gt); free(b_gour); free(b_gora);
}

int main(void) {
    const size_t N = 613134;
    const char *cap = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *inL=malloc(N*4), *inR=malloc(N*4), *hpL=malloc(N*4), *hpR=malloc(N*4), *refL=malloc(N*4), *refR=malloc(N*4);
    char p[512];
    snprintf(p, sizeof(p), "%s/02_VirtBass.f32", cap); load_f32_stereo(p, inL, inR, N);
    snprintf(p, sizeof(p), "%s/03_Tone1.f32",    cap); load_f32_stereo(p, refL, refR, N);
    run_hp3_90(inL, inR, hpL, hpR, N);
    xray("03_Tone1 (574.765 Hz, att=100, rel=200)", hpL, hpR, refL, refR, N, 574.765076, 1.6, -6.0, 2.0, -25.748337, 100.0, 200.0);

    snprintf(p, sizeof(p), "%s/04_XTC.f32", cap); load_f32_stereo(p, inL, inR, N);
    snprintf(p, sizeof(p), "%s/tone2_s3_v100_ref.f32", dir); load_f32_stereo(p, refL, refR, N);
    xray("Tone2 Slot 3 (120.133 Hz, att=20, rel=100)", inL, inR, refL, refR, N, 120.133049, 2.0, -6.0, 3.0, -22.979313, 20.0, 100.0);
    return 0;
}
