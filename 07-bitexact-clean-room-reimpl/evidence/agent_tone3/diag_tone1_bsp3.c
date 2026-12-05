/* X-ray residual of 03_Tone1 (62.37 dB) & Tone2 Slot 3 (65.32 dB) with exact 44-knot BSP3 LUT!
 * Prints exact G_ora(blk) vs G_our(blk) on the worst 15 blocks AND tests:
 *  - exact env(blk) formula (block RMS vs 16-sample hop AR vs sample-rate AR vs vDSP_rmsqv vs power AR)
 *  - 1-block delay / update order (update env before vs after? AR on G_db vs env?)
 *  - exact BP_sc float32 vs float64!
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
    if (pos < 0.0) pos = 0.0;
    if (pos > 43.0) pos = 43.0;
    int k = (int)floor(pos);
    double t = pos - (double)k, om = 1.0 - t;
    double ws[4] = { om*om*om/6.0, (3*t*t*t-6*t*t+4)/6.0, (-3*t*t*t+3*t*t+3*t+1)/6.0, t*t*t/6.0 };
    double acc = 0.0;
    for (int j = 0; j < 4; j++) {
        int idx = k + j - 1;
        if (idx < 0) idx = 0; if (idx > 43) idx = 43;
        double L = -100.0 + (double)idx * STEP;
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

static double test_ar_variant(const float *inL, const float *inR, const float *refL, const float *refR, size_t N,
                              double f0, double Q, double g_max, double ratio, double thresh,
                              double att_ms, double rel_ms, int variant, size_t start_eval, double *mx_out) {
    const double fs = 48000.0;
    const size_t bs = 512;
    Bq bp_sc, bp_L, bp_R;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    /* Use Q=0.642 lpg (closest to 1.00401 / 1.01366) */
    double Kl = tan(PId*20.0/fs), Ql = 0.642, dl = 1.0 + Kl/Ql + Kl*Kl;
    double cl[5] = { (float)(Kl*Kl/dl), 2*(float)(Kl*Kl/dl), (float)(Kl*Kl/dl),
                     (float)(2*(Kl*Kl-1)/dl), (float)((1-Kl/Ql+Kl*Kl)/dl) };
    vDSP_biquadm_Setup lpg = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float wi[512], wo[512]; for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(lpg,in,1,out,1,512);}

    double slope = 1.0 - 1.0/ratio, max_cut = fabs(g_max);
    double env = 0.0, env_prev = 0.0;
    float gin[512], gout[512];
    double se = 0, sr = 0, mx = 0;

    for (size_t pos = 0; pos < N; pos += bs) {
        size_t m = (pos + bs <= N) ? bs : (N - pos);
        double dt = (double)m / fs;
        double a_att = exp(-dt / (att_ms * 1e-3));
        double a_rel = exp(-dt / (rel_ms * 1e-3));
        if (variant == 0) {
            /* Standard block-RMS + exp(-dt/tau) */
            double acc = 0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            env = (rms > env) ? (a_att*env + (1-a_att)*rms) : (a_rel*env + (1-a_rel)*rms);
            double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
            float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut) / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else if (variant == 1) {
            /* Exact Hilbert + 16-sample hop AR (att_ms, rel_ms on hop=16!) */
            double a16 = exp(-(16.0/fs) / (att_ms*1e-3));
            double r16 = exp(-(16.0/fs) / (rel_ms*1e-3));
            float cur_gt = 1.0f;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]);
                /* accumulate 16-sample RMS */
                static double acc16 = 0;
                if (pos == 0 && k == 0) acc16 = 0;
                acc16 += sc * sc;
                if ((k & 15) == 15) {
                    double rms = sqrt(acc16 / 16.0); acc16 = 0;
                    env = (rms > env) ? (a16*env + (1-a16)*rms) : (r16*env + (1-r16)*rms);
                    double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
                    cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut) / 20.0);
                }
                gin[k] = cur_gt;
            }
        } else if (variant == 2) {
            /* Block-RMS, AR in dB domain! */
            double acc = 0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            double rdb = 20.0*log10(rms + 1e-10) - 3.010299956639812;
            if (pos == 0) env = -100.0;
            env = (rdb > env) ? (a_att*env + (1-a_att)*rdb) : (a_rel*env + (1-a_rel)*rdb);
            float gt = (float)pow(10.0, gain_db_bsp3(env, thresh, slope, max_cut) / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else if (variant == 3) {
            /* Block-RMS, AR on env_prev -> linear ramp of gin across block from prev_gt to cur_gt! */
            double acc = 0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            double prev_e = env;
            env = (rms > env) ? (a_att*env + (1-a_att)*rms) : (a_rel*env + (1-a_rel)*rms);
            double gt0 = pow(10.0, gain_db_bsp3(20*log10(prev_e+1e-30)-3.010299956639812, thresh, slope, max_cut)/20.0);
            double gt1 = pow(10.0, gain_db_bsp3(20*log10(env+1e-30)-3.010299956639812, thresh, slope, max_cut)/20.0);
            for (size_t k = 0; k < m; k++) gin[k] = (float)(gt0 + (gt1 - gt0) * (double)k / (double)m);
        } else if (variant == 4) {
            /* Block-RMS with 1-block delay (use env_prev!) */
            double acc = 0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            env_prev = env;
            env = (rms > env) ? (a_att*env + (1-a_att)*rms) : (a_rel*env + (1-a_rel)*rms);
            double lvl = 20.0*log10(env_prev + 1e-30) - 3.010299956639812;
            float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut) / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else if (variant == 5) {
            /* Block-RMS with Bilinear / Trapezoidal AR: a = (2*tau - dt)/(2*tau + dt) */
            double acc = 0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            double ta = att_ms*1e-3, tr = rel_ms*1e-3;
            double aa = (2*ta - dt)/(2*ta + dt), ar = (2*tr - dt)/(2*tr + dt);
            env = (rms > env) ? (aa*env + (1-aa)*rms) : (ar*env + (1-ar)*rms);
            double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
            float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut) / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else if (variant == 6) {
            /* Block-RMS with Backward Euler AR: a = tau / (tau + dt) = 1 / (1 + dt/tau) */
            double acc = 0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            double aa = (att_ms*1e-3)/(att_ms*1e-3 + dt), ar = (rel_ms*1e-3)/(rel_ms*1e-3 + dt);
            env = (rms > env) ? (aa*env + (1-aa)*rms) : (ar*env + (1-ar)*rms);
            double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
            float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut) / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else if (variant == 7) {
            /* Block-RMS with AR on LINEAR GAIN G_target (or G_db) instead of env! */
            double acc = 0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            double lvl = 20.0*log10(rms + 1e-30) - 3.010299956639812;
            double gt_raw = pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut) / 20.0);
            if (pos == 0) env = 1.0;
            env = (gt_raw < env) ? (a_att*env + (1-a_att)*gt_raw) : (a_rel*env + (1-a_rel)*gt_raw);
            for (size_t k = 0; k < m; k++) gin[k] = (float)env;
        } else if (variant == 8) {
            /* Block-RMS with AR on G_db! */
            double acc = 0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            double lvl = 20.0*log10(rms + 1e-30) - 3.010299956639812;
            double gdb_raw = gain_db_bsp3(lvl, thresh, slope, max_cut);
            env = (gdb_raw < env) ? (a_att*env + (1-a_att)*gdb_raw) : (a_rel*env + (1-a_rel)*gdb_raw);
            float gt = (float)pow(10.0, env / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else {
            /* Variant 9: Sample-rate (full 48kHz) Hilbert + sample-rate AR? No, try 2*exp(-dt/tau) vs exp(-dt/tau) with tau_90% = tau/2.3026?
             * Actually test: Block-RMS with Forward-Euler a = 1 - dt/tau! */
            double acc = 0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            double aa = 1.0 - dt/(att_ms*1e-3); if (aa < 0) aa = 0;
            double ar = 1.0 - dt/(rel_ms*1e-3); if (ar < 0) ar = 0;
            env = (rms > env) ? (aa*env + (1-aa)*rms) : (ar*env + (1-ar)*rms);
            double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
            float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut) / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        }
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, (vDSP_Length)m);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k; double gl = gout[k];
            float yL = (float)(inL[i] + (gl - 1.0)*bq_step(&bp_L, inL[i]));
            float yR = (float)(inR[i] + (gl - 1.0)*bq_step(&bp_R, inR[i]));
            if (i >= start_eval) {
                double eL = yL - refL[i], eR = yR - refR[i];
                se += eL*eL + eR*eR; sr += (double)refL[i]*refL[i] + (double)refR[i]*refR[i];
                if (fabs(eL)>mx) mx=fabs(eL); if (fabs(eR)>mx) mx=fabs(eR);
            }
        }
    }
    vDSP_biquadm_DestroySetup(lpg);
    if (mx_out) *mx_out = mx;
    return 10.0 * log10((sr+1e-30)/(se+1e-30));
}

int main(void) {
    const size_t N = 613134;
    const char *cap = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *in1L=malloc(N*4), *in1R=malloc(N*4), *hpL=malloc(N*4), *hpR=malloc(N*4), *ref1L=malloc(N*4), *ref1R=malloc(N*4);
    float *in2L=malloc(N*4), *in2R=malloc(N*4), *ref3L=malloc(N*4), *ref3R=malloc(N*4);
    char p[512];
    snprintf(p, sizeof(p), "%s/02_VirtBass.f32", cap); load_f32_stereo(p, in1L, in1R, N);
    snprintf(p, sizeof(p), "%s/03_Tone1.f32",    cap); load_f32_stereo(p, ref1L, ref1R, N);
    run_hp3_90(in1L, in1R, hpL, hpR, N);
    snprintf(p, sizeof(p), "%s/04_XTC.f32",     cap); load_f32_stereo(p, in2L, in2R, N);
    snprintf(p, sizeof(p), "%s/tone2_s3_v100_ref.f32", dir); load_f32_stereo(p, ref3L, ref3R, N);

    const char *vnames[10] = {
        "0: Block-RMS + exp(-dt/tau)",
        "1: 16-samp hop RMS + exp(-16/fs/tau)",
        "2: Block-RMS + dB-domain AR",
        "3: Block-RMS + linear ramp gin",
        "4: Block-RMS + 1-block delay",
        "5: Block-RMS + bilinear AR (2t-dt)/(2t+dt)",
        "6: Block-RMS + backward Euler t/(t+dt)",
        "7: Block-RMS + linear-G AR",
        "8: Block-RMS + G_db AR",
        "9: Block-RMS + forward Euler (1-dt/t)"
    };
    printf("%-44s | %-18s | %-18s\n", "AR Variant (with exact 44-knot BSP3)", "03_Tone1 (full)", "T2 Slot 3 (AR=1)");
    for (int v = 0; v < 10; v++) {
        double m1, m3;
        double s1 = test_ar_variant(hpL, hpR, ref1L, ref1R, N, 574.765076, 1.6, -6.0, 2.0, -25.748337, 100.0, 200.0, v, 0, &m1);
        double s3 = test_ar_variant(in2L, in2R, ref3L, ref3R, N, 120.133049, 2.0, -6.0, 3.0, -22.979313,  20.0, 100.0, v, 4096, &m3);
        printf("%-44s | %6.2f dB (%.5f) | %6.2f dB (%.5f)\n", vnames[v], s1, m1, s3, m3);
    }
    return 0;
}
