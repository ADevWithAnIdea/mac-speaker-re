/* Test exact 44-knot [-100, 0] dB (step = 100/43 dB) Cubic B-Spline LUT + lp_g candidates
 * across 03_Tone1 (Slot 1 + full) AND ALL 6 05_Tone2 dynamic slots (0, 2, 3, 8_v025, 8_v100, 10, 13)!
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
static void bq_lp2(Bq *f, double fc, double Q, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K/Q + K*K;
    f->b0 = K*K/d; f->b1 = 2*f->b0; f->b2 = f->b0;
    f->a1 = 2*(K*K - 1)/d; f->a2 = (1 - K/Q + K*K)/d;
    f->z1 = f->z2 = 0;
}

typedef struct { double a[2], b[2], xa1[2], ya1[2], xb1[2], yb1[2]; } Hilb;
static void hilb_init(Hilb *h, double f_hilb, double fs) {
    memset(h, 0, sizeof(*h));
    double K = tan(PId * f_hilb / fs);
    const double r[4] = {0.1514, 0.5970, 1.6750, 6.6053};
    for (int i = 0; i < 2; i++) {
        double ta = r[2*i] * K, tb = r[2*i+1] * K;
        h->a[i] = (1.0 - ta) / (1.0 + ta);
        h->b[i] = (1.0 - tb) / (1.0 + tb);
    }
}
static inline double hilb_env2(Hilb *h, double x) {
    double va = x, vb = x;
    for (int i = 0; i < 2; i++) {
        double ca = h->a[i], ya = h->xa1[i] + ca * (h->ya1[i] - va);
        h->xa1[i] = va; h->ya1[i] = ya; va = ya;
        double cb = h->b[i], yb = h->xb1[i] + cb * (h->yb1[i] - vb);
        h->xb1[i] = vb; h->yb1[i] = yb; vb = yb;
    }
    return 0.5 * (va * va + vb * vb);
}

/* Exact 44-knot [-100, 0] dB (step = 100/43) Uniform Cubic B-Spline LUT! */
static inline double gain_db_bsp3(double lvl_db, double T, double slope, double g_max_abs, int is_up) {
    const double STEP = 100.0 / 43.0;
    double pos = (lvl_db + 100.0) / STEP;
    if (pos < 0.0) pos = 0.0;
    if (pos > 43.0) pos = 43.0;
    int k = (int)floor(pos);
    double t = pos - (double)k;
    double om = 1.0 - t;
    double ws[4] = {
        om * om * om / 6.0,
        (3.0*t*t*t - 6.0*t*t + 4.0) / 6.0,
        (-3.0*t*t*t + 3.0*t*t + 3.0*t + 1.0) / 6.0,
        t * t * t / 6.0
    };
    double acc = 0.0;
    for (int j = 0; j < 4; j++) {
        int idx = k + j - 1;
        if (idx < 0) idx = 0;
        if (idx > 43) idx = 43;
        double L = -100.0 + (double)idx * STEP;
        double raw = is_up ? (slope * (T - L)) : (slope * (L - T));
        if (raw < 0.0) raw = 0.0;
        if (raw > g_max_abs) raw = g_max_abs;
        acc += ws[j] * raw;
    }
    return is_up ? acc : -acc;
}

static inline double gain_db_c2(double lvl_db, double T, double slope, double g_max_abs, int is_up) {
    double W = 6.0;
    double u1 = is_up ? (T - lvl_db) : (lvl_db - T);
    double u2 = u1 - g_max_abs / slope;
    double f1 = (u1 <= -0.5*W) ? 0.0 : (u1 >= 0.5*W ? u1 : W*(pow((u1+0.5*W)/W,3) - 0.5*pow((u1+0.5*W)/W,4)));
    double f2 = (u2 <= -0.5*W) ? 0.0 : (u2 >= 0.5*W ? u2 : W*(pow((u2+0.5*W)/W,3) - 0.5*pow((u2+0.5*W)/W,4)));
    double val = slope * (f1 - f2);
    return is_up ? val : -val;
}

static vDSP_biquadm_Setup make_lpg(int mode) {
    double cl[5];
    if (mode == 0) {
        cl[0] = 1.709999992e-6; cl[1] = 2.0*cl[0]; cl[2] = cl[0];
        cl[3] = -1.995981812;   cl[4] = 0.995988607;
    } else if (mode == 1) {
        double K = tan(PId * 20.0 / 48000.0), Q = 0.651, d = 1.0 + K/Q + K*K;
        cl[0] = (float)(K*K/d); cl[1] = 2.0f*(float)cl[0]; cl[2] = cl[0];
        cl[3] = (float)(2*(K*K-1)/d); cl[4] = (float)((1 - K/Q + K*K)/d);
    } else {
        double K = tan(PId * 20.0 / 48000.0), Q = 0.642, d = 1.0 + K/Q + K*K;
        cl[0] = (float)(K*K/d); cl[1] = 2.0f*(float)cl[0]; cl[2] = cl[0];
        cl[3] = (float)(2*(K*K-1)/d); cl[4] = (float)((1 - K/Q + K*K)/d);
    }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float wi[512], wo[512];
    for (int i = 0; i < 512; i++) wi[i] = 1.0f;
    for (int b = 0; b < 48; b++) { const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(s,in,1,out,1,512); }
    return s;
}

static void load_f32_stereo(const char *path, float *L, float *R, size_t n) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float *buf = malloc(2*n*4); fread(buf, 4, 2*n, f); fclose(f);
    for (size_t i = 0; i < n; i++) { L[i] = buf[2*i]; R[i] = buf[2*i+1]; }
    free(buf);
}

static double snr_db(const float *yL, const float *yR, const float *rL, const float *rR, size_t st, size_t en, double *mx) {
    double se=0, sr=0, m=0;
    for (size_t i = st; i < en; i++) {
        double eL = (double)yL[i]-rL[i], eR = (double)yR[i]-rR[i];
        se += eL*eL + eR*eR; sr += (double)rL[i]*rL[i] + (double)rR[i]*rR[i];
        if (fabs(eL)>m) m=fabs(eL); if (fabs(eR)>m) m=fabs(eR);
    }
    if (mx) *mx = m;
    return 10.0 * log10((sr+1e-30)/(se+1e-30));
}

static void run_15(const float *inL, const float *inR, float *outL, float *outR, size_t N,
                   double f0, double Q, double g_max, double ratio, double thresh,
                   double att_ms, double rel_ms, int ar_en, int lpg_m, int use_bsp3, double c_ar) {
    const double fs = 48000.0;
    const size_t bs = 512;
    Bq bp_sc, bp_L, bp_R;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    Hilb hb; hilb_init(&hb, f0, fs);
    vDSP_biquadm_Setup lpg = make_lpg(lpg_m);
    double slope = 1.0 - 1.0 / ratio, max_cut = fabs(g_max);
    double dt = (double)bs / fs;
    double a_att = (att_ms > 0) ? exp(-dt / (c_ar * att_ms * 1e-3)) : 0.0;
    double a_rel = (rel_ms > 0) ? exp(-dt / (c_ar * rel_ms * 1e-3)) : 0.0;
    double env = 0.0; float cur_gt = 1.0f, gin[512], gout[512];
    for (size_t pos = 0; pos < N; pos += bs) {
        size_t m = (pos + bs <= N) ? bs : (N - pos);
        if (ar_en) {
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc / (double)m);
            env = (rms > env) ? (a_att*env + (1-a_att)*rms) : (a_rel*env + (1-a_rel)*rms);
            double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
            double gdb = use_bsp3 ? gain_db_bsp3(lvl, thresh, slope, max_cut, 0)
                                  : gain_db_c2(lvl, thresh, slope, max_cut, 0);
            float gt = (float)pow(10.0, gdb / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else {
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double sc = bq_step(&bp_sc, (double)inL[i]+inR[i]);
                double env2 = hilb_env2(&hb, sc);
                if ((i & 15) == 0) {
                    double lvl = 10.0*log10(env2 + 1e-30) - 3.010299956639812;
                    double gdb = use_bsp3 ? gain_db_bsp3(lvl, thresh, slope, max_cut, 0)
                                          : gain_db_c2(lvl, thresh, slope, max_cut, 0);
                    cur_gt = (float)pow(10.0, gdb / 20.0);
                }
                gin[k] = cur_gt;
            }
        }
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, (vDSP_Length)m);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k; double gl = gout[k];
            outL[i] = (float)(inL[i] + (gl - 1.0)*bq_step(&bp_L, inL[i]));
            outR[i] = (float)(inR[i] + (gl - 1.0)*bq_step(&bp_R, inR[i]));
        }
    }
    vDSP_biquadm_DestroySetup(lpg);
}

/* HP3 @ 90 Hz (exact 0-ULP Tone1 Slot 0) */
static void run_hp3_90(const float *inL, const float *inR, float *outL, float *outR, size_t N) {
    float PIf = 3.14159265358979323846f;
    float w0 = 2.0f * PIf * 90.0f / 48000.0f;
    float cw = cosf(w0), sw = sinf(w0);
    float sp = (float)sin(PId / 6.0);
    float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
    float a1 = -(1.0f + a2) * cw;
    float b0 = ((1.0f - a1) + a2) * 0.25f;
    float cot_w = (float)(1.0 / tan((double)PIf * 90.0 / 48000.0));
    float a1_1 = (1.0f - cot_w) / (1.0f + cot_w);
    float b0_1 = (1.0f - a1_1) * 0.5f;
    double coeffs[20] = {
        b0, -2*b0, b0, a1, a2,    b0, -2*b0, b0, a1, a2,
        b0_1, -b0_1, 0, a1_1, 0,  b0_1, -b0_1, 0, a1_1, 0
    };
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(coeffs, 2, 2);
    for (size_t pos = 0; pos < N; pos += 512) {
        size_t m = (pos + 512 <= N) ? 512 : (N - pos);
        const float *in[2] = {inL + pos, inR + pos};
        float *out[2] = {outL + pos, outR + pos};
        vDSP_biquadm(s, in, 1, out, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(s);
}

int main(void) {
    const size_t N = 613134;
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *inL=malloc(N*4), *inR=malloc(N*4), *hpL=malloc(N*4), *hpR=malloc(N*4);
    float *refL=malloc(N*4), *refR=malloc(N*4), *oL=malloc(N*4), *oR=malloc(N*4);

    /* 1. Tone2 solo slots 0, 2, 3, 10, 13 */
    char p[512];
    snprintf(p, sizeof(p), "%s/04_XTC.f32", cap100); load_f32_stereo(p, inL, inR, N);
    struct { const char *name; const char *ref; double f0, Q, g, R, T, att, rel; int ar; } slots[] = {
        {"T2 Slot 0 (1910,noAR)", "tone2_s0_v100_ref.f32",  1910.005615, 1.6, -2.0,      2.0, -23.678249,   0,   0, 0},
        {"T2 Slot 2 ( 948,noAR)", "tone2_s2_v100_ref.f32",   948.349976, 2.0, -2.588620, 2.0, -17.072243,   0,   0, 0},
        {"T2 Slot 3 ( 120,AR=1)", "tone2_s3_v100_ref.f32",   120.133049, 2.0, -6.0,      3.0, -22.979313,  20, 100, 1},
        {"T2 Slot10 ( 207,noAR)", "tone2_s10_ref.f32",       206.547302, 3.0, -2.558960, 2.5, -27.771044,   0,   0, 0},
        {"T2 Slot13 ( 611,noAR)", "tone2_s13_v100_ref.f32",  610.572144, 2.0, -2.0,      2.0, -20.000000,   0,   0, 0},
    };
    printf("%-23s | %-16s | %-16s | %-16s | %-16s\n", "Slot", "Q651+C2(old)", "Q651+BSP3", "WIDE+C2", "WIDE+BSP3");
    for (int si = 0; si < 5; si++) {
        snprintf(p, sizeof(p), "%s/%s", dir, slots[si].ref);
        load_f32_stereo(p, refL, refR, N);
        double sn[4], mx[4];
        for (int c = 0; c < 4; c++) {
            run_15(inL, inR, oL, oR, N, slots[si].f0, slots[si].Q, slots[si].g, slots[si].R, slots[si].T,
                   slots[si].att, slots[si].rel, slots[si].ar, (c<2)?1:0, c&1, 1.0);
            sn[c] = snr_db(oL, oR, refL, refR, 4096, N, &mx[c]);
        }
        printf("%-23s | %6.2fdB(%.4f) | %6.2fdB(%.4f) | %6.2fdB(%.4f) | %6.2fdB(%.4f)\n",
               slots[si].name, sn[0], mx[0], sn[1], mx[1], sn[2], mx[2], sn[3], mx[3]);
    }

    /* 2. Full 03_Tone1 (system_sounds_v100_Poff)! */
    snprintf(p, sizeof(p), "%s/02_VirtBass.f32", cap100); load_f32_stereo(p, inL, inR, N);
    snprintf(p, sizeof(p), "%s/03_Tone1.f32",    cap100); load_f32_stereo(p, refL, refR, N);
    run_hp3_90(inL, inR, hpL, hpR, N);
    double sn[4], mx[4];
    for (int c = 0; c < 4; c++) {
        run_15(hpL, hpR, oL, oR, N, 574.765076, 1.6, -6.0, 2.0, -25.748337, 100.0, 200.0, 1, (c<2)?2:0, c&1, 1.0);
        sn[c] = snr_db(oL, oR, refL, refR, 0, N, &mx[c]);
    }
    printf("%-23s | %6.2fdB(%.4f) | %6.2fdB(%.4f) | %6.2fdB(%.4f) | %6.2fdB(%.4f)\n",
           "03_Tone1 (full, Q642/W)", sn[0], mx[0], sn[1], mx[1], sn[2], mx[2], sn[3], mx[3]);

    /* Also test c_ar = 0.96, 0.98, 1.00, 1.02 on 03_Tone1 + Tone2 Slot 3 with WIDE+BSP3! */
    printf("\n=== 03_Tone1 & Tone2 Slot 3 c_ar sweep with WIDE+BSP3 ===\n");
    double cars[] = {0.94, 0.96, 0.98, 1.00, 1.02};
    for (int ci = 0; ci < 5; ci++) {
        double m1, m3;
        run_15(hpL, hpR, oL, oR, N, 574.765076, 1.6, -6.0, 2.0, -25.748337, 100.0, 200.0, 1, 0, 1, cars[ci]);
        double s1 = snr_db(oL, oR, refL, refR, 0, N, &m1);
        snprintf(p, sizeof(p), "%s/04_XTC.f32", cap100); load_f32_stereo(p, inL, inR, N);
        snprintf(p, sizeof(p), "%s/tone2_s3_v100_ref.f32", dir); load_f32_stereo(p, refL, refR, N);
        run_15(inL, inR, oL, oR, N, 120.133049, 2.0, -6.0, 3.0, -22.979313, 20.0, 100.0, 1, 0, 1, cars[ci]);
        double s3 = snr_db(oL, oR, refL, refR, 4096, N, &m3);
        snprintf(p, sizeof(p), "%s/03_Tone1.f32", cap100); load_f32_stereo(p, refL, refR, N);
        printf("  c_ar=%.2f | 03_Tone1: %6.2f dB (%.5f) | T2 Slot 3: %6.2f dB (%.5f)\n", cars[ci], s1, m1, s3, m3);
    }
    return 0;
}
