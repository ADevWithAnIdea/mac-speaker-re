/* X-ray noAR Tone2 slots (0, 2, 10, 13) + Slot 8 (v025 & v100) with exact 44-knot BSP3 LUT!
 * Tests:
 *  - hop phase (i & 15) == phase for phase = 0..15!
 *  - Hilbert pole discretization (bilinear K vs matched-Z vs clamp0 vs f_hilb scale)!
 *  - lvl_db offset (-0.05..+0.05 dB)!
 *  - sc_lp order/Q for Slot 8 (LP1 vs LP2 Butterworth vs LP2 Q=0.5 vs LP2 Q=0.65)!
 *  - exact BP_L/R 64-sample fitted-G ceiling on Slots 0, 2, 10, 13!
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
static void hilb_init(Hilb *h, double f_hilb, double fs, int hmode) {
    memset(h, 0, sizeof(*h));
    const double r[4] = {0.1514, 0.5970, 1.6750, 6.6053};
    double K = tan(PId * f_hilb / fs);
    for (int i = 0; i < 2; i++) {
        if (hmode == 0) {
            double ta = r[2*i]*K, tb = r[2*i+1]*K;
            h->a[i] = (1-ta)/(1+ta); h->b[i] = (1-tb)/(1+tb);
        } else if (hmode == 1) { /* matched-Z exp(-2*pi*r*f/fs) */
            h->a[i] = exp(-2*PId*r[2*i]*f_hilb/fs);
            h->b[i] = exp(-2*PId*r[2*i+1]*f_hilb/fs);
        } else { /* max(0, (1-r*K)/(1+r*K)) */
            double ta = r[2*i]*K, tb = r[2*i+1]*K;
            h->a[i] = fmax(0.0, (1-ta)/(1+ta));
            h->b[i] = fmax(0.0, (1-tb)/(1+tb));
        }
    }
}
static inline double hilb_env2(Hilb *h, double x) {
    double va = x, vb = x;
    for (int i = 0; i < 2; i++) {
        double ca = h->a[i], ya = h->xa1[i] + ca*(h->ya1[i] - va);
        h->xa1[i] = va; h->ya1[i] = ya; va = ya;
        double cb = h->b[i], yb = h->xb1[i] + cb*(h->yb1[i] - vb);
        h->xb1[i] = vb; h->yb1[i] = yb; vb = yb;
    }
    return 0.5*(va*va + vb*vb);
}

static inline double gain_db_bsp3(double lvl_db, double T, double slope, double g_max_abs, int is_up) {
    const double STEP = 100.0 / 43.0;
    double pos = (lvl_db + 100.0) / STEP;
    if (pos < 0.0) pos = 0.0; if (pos > 43.0) pos = 43.0;
    int k = (int)floor(pos); double t = pos - k, om = 1.0 - t;
    double ws[4] = { om*om*om/6.0, (3*t*t*t-6*t*t+4)/6.0, (-3*t*t*t+3*t*t+3*t+1)/6.0, t*t*t/6.0 };
    double acc = 0.0;
    for (int j = 0; j < 4; j++) {
        int idx = k + j - 1; if (idx < 0) idx = 0; if (idx > 43) idx = 43;
        double L = -100.0 + idx * STEP;
        double raw = is_up ? (slope*(T - L)) : (slope*(L - T));
        if (raw < 0.0) raw = 0.0; if (raw > g_max_abs) raw = g_max_abs;
        acc += ws[j] * raw;
    }
    return is_up ? acc : -acc;
}

static void load_f32_stereo(const char *path, float *L, float *R, size_t n) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float *buf = malloc(2*n*4); fread(buf, 4, 2*n, f); fclose(f);
    for (size_t i = 0; i < n; i++) { L[i] = buf[2*i]; R[i] = buf[2*i+1]; }
    free(buf);
}

static double run_noar_15(const float *inL, const float *inR, const float *refL, const float *refR, size_t N,
                          double f0, double Q, double g_max, double ratio, double thresh,
                          int hop_phase, int hmode, double fmul, double lvl_off, int lpg_m) {
    const double fs = 48000.0;
    Bq bp_sc, bp_L, bp_R;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    Hilb hb; hilb_init(&hb, f0 * fmul, fs, hmode);
    double cl[5];
    if (lpg_m == 0) {
        double Kl = tan(PId*20.0/fs), Ql = 0.651, dl = 1.0 + Kl/Ql + Kl*Kl;
        cl[0]=(float)(Kl*Kl/dl); cl[1]=2*(float)cl[0]; cl[2]=cl[0];
        cl[3]=(float)(2*(Kl*Kl-1)/dl); cl[4]=(float)((1-Kl/Ql+Kl*Kl)/dl);
    } else if (lpg_m == 1) {
        double Kl = tan(PId*20.0/fs), Ql = 0.642, dl = 1.0 + Kl/Ql + Kl*Kl;
        cl[0]=(float)(Kl*Kl/dl); cl[1]=2*(float)cl[0]; cl[2]=cl[0];
        cl[3]=(float)(2*(Kl*Kl-1)/dl); cl[4]=(float)((1-Kl/Ql+Kl*Kl)/dl);
    } else {
        cl[0]=1.709999992e-6; cl[1]=2*cl[0]; cl[2]=cl[0]; cl[3]=-1.995981812; cl[4]=0.995988607;
    }
    vDSP_biquadm_Setup lpg = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float wi[512], wo[512]; for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(lpg,in,1,out,1,512);}

    double slope = 1.0 - 1.0/ratio, max_cut = fabs(g_max);
    float cur_gt = 1.0f, gin[512], gout[512];
    double se=0, sr=0;
    for (size_t pos = 0; pos < N; pos += 512) {
        size_t m = (pos+512<=N)?512:(N-pos);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double sc = bq_step(&bp_sc, (double)inL[i]+inR[i]);
            double env2 = hilb_env2(&hb, sc);
            if ((int)(i & 15) == hop_phase) {
                double lvl = 10.0*log10(env2 + 1e-30) - 3.010299956639812 + lvl_off;
                cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut, 0)/20.0);
            }
            gin[k] = cur_gt;
        }
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, (vDSP_Length)m);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k; double gl = gout[k];
            double yL = inL[i] + (gl-1)*bq_step(&bp_L, inL[i]);
            double yR = inR[i] + (gl-1)*bq_step(&bp_R, inR[i]);
            if (i >= 4096) {
                double eL = yL - refL[i], eR = yR - refR[i];
                se += eL*eL + eR*eR; sr += (double)refL[i]*refL[i] + (double)refR[i]*refR[i];
            }
        }
    }
    vDSP_biquadm_DestroySetup(lpg);
    return 10.0 * log10((sr+1e-30)/(se+1e-30));
}

int main(void) {
    const size_t N = 613134;
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *inL=malloc(N*4), *inR=malloc(N*4), *refL=malloc(N*4), *refR=malloc(N*4);
    load_f32_stereo(cap100, inL, inR, N);

    struct { const char *n; const char *ref; double f0, Q, g, R, T; } sl[4] = {
        {"S0 (1910)", "tone2_s0_v100_ref.f32", 1910.005615, 1.6, -2.0,      2.0, -23.678249},
        {"S2 ( 948)", "tone2_s2_v100_ref.f32",  948.349976, 2.0, -2.588620, 2.0, -17.072243},
        {"S10( 207)", "tone2_s10_ref.f32",      206.547302, 3.0, -2.558960, 2.5, -27.771044},
        {"S13( 611)", "tone2_s13_v100_ref.f32", 610.572144, 2.0, -2.0,      2.0, -20.000000},
    };
    float *rL[4], *rR[4];
    for (int i=0;i<4;i++) {
        rL[i]=malloc(N*4); rR[i]=malloc(N*4);
        char p[512]; snprintf(p,sizeof(p),"%s/%s",dir,sl[i].ref);
        load_f32_stereo(p, rL[i], rR[i], N);
    }

    printf("%-28s |   S0    |   S2    |   S10   |   S13   |  AVG\n", "Variant");
    struct { const char *name; int ph; int hm; double fm; double off; int lpg; } cfgs[] = {
        {"base (Q651, ph=0, bil)",    0, 0, 1.0,  0.00, 0},
        {"Q642, ph=0, bil",           0, 0, 1.0,  0.00, 1},
        {"WIDE, ph=0, bil",           0, 0, 1.0,  0.00, 2},
        {"Q642, ph=8",                8, 0, 1.0,  0.00, 1},
        {"Q642, ph=15",              15, 0, 1.0,  0.00, 1},
        {"Q642, matched-Z hilb",      0, 1, 1.0,  0.00, 1},
        {"Q642, clamp0 hilb",         0, 2, 1.0,  0.00, 1},
        {"Q642, fmul=0.8",            0, 0, 0.8,  0.00, 1},
        {"Q642, fmul=1.2",            0, 0, 1.2,  0.00, 1},
        {"Q642, lvl_off=-0.05 dB",    0, 0, 1.0, -0.05, 1},
        {"Q642, lvl_off=+0.05 dB",    0, 0, 1.0, +0.05, 1},
        {"Q651, lvl_off=-0.05 dB",    0, 0, 1.0, -0.05, 0},
        {"Q651, ph=15",              15, 0, 1.0,  0.00, 0},
    };
    for (int ci = 0; ci < (int)(sizeof(cfgs)/sizeof(cfgs[0])); ci++) {
        double s[4], avg = 0;
        for (int i = 0; i < 4; i++) {
            s[i] = run_noar_15(inL, inR, rL[i], rR[i], N, sl[i].f0, sl[i].Q, sl[i].g, sl[i].R, sl[i].T,
                               cfgs[ci].ph, cfgs[ci].hm, cfgs[ci].fm, cfgs[ci].off, cfgs[ci].lpg);
            avg += s[i];
        }
        printf("%-28s | %6.2f  | %6.2f  | %6.2f  | %6.2f  | %6.2f\n",
               cfgs[ci].name, s[0], s[1], s[2], s[3], avg/4.0);
    }
    return 0;
}
