/* Quick Slot 8 (v025 & v100) sweep with EXACT 44-knot BSP3 LUT:
 * tests sc_lp (LP1, LP2 Q=0.5/0.65/0.7071/1.0, LP3, LP4), f_hilb (40..160 Hz, sqrt(20*f0)*m),
 * hop_phase (0..15), and boxcar/crossfade alignment!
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
static void bq_lp2(Bq *f, double fc, double Q, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K/Q + K*K;
    f->b0 = K*K/d; f->b1 = 2*f->b0; f->b2 = f->b0;
    f->a1 = 2*(K*K - 1)/d; f->a2 = (1 - K/Q + K*K)/d;
    f->z1 = f->z2 = 0;
}
static void bq_lp1(Bq *f, double fc, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K;
    f->b0 = K/d; f->b1 = K/d; f->b2 = 0;
    f->a1 = (K - 1)/d; f->a2 = 0;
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

static inline double gain_db_bsp3_up(double lvl_db, double T, double slope, double g_max_abs) {
    const double STEP = 100.0 / 43.0;
    double pos = (lvl_db + 100.0) / STEP;
    if (pos < 0.0) pos = 0.0; if (pos > 43.0) pos = 43.0;
    int k = (int)floor(pos); double t = pos - k, om = 1.0 - t;
    double ws[4] = { om*om*om/6.0, (3*t*t*t-6*t*t+4)/6.0, (-3*t*t*t+3*t*t+3*t+1)/6.0, t*t*t/6.0 };
    double acc = 0.0;
    for (int j = 0; j < 4; j++) {
        int idx = k + j - 1; if (idx < 0) idx = 0; if (idx > 43) idx = 43;
        double L = -100.0 + idx * STEP;
        double raw = slope * (T - L);
        if (raw < 0.0) raw = 0.0; if (raw > g_max_abs) raw = g_max_abs;
        acc += ws[j] * raw;
    }
    return acc;
}

static void load_f32_stereo(const char *path, float *L, float *R, size_t n) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float *buf = malloc(2*n*4); fread(buf, 4, 2*n, f); fclose(f);
    for (size_t i = 0; i < n; i++) { L[i] = buf[2*i]; R[i] = buf[2*i+1]; }
    free(buf);
}

static double run_s8(const float *inL, const float *inR, const float *refL, const float *refR, size_t N,
                     double f0, double g_max, double ratio, double thresh,
                     int sc_mode, double f_hilb, int hop_ph, int lpg_m, double *mx_out) {
    const double fs = 48000.0; const size_t bs = 512;
    Bq sc1, sc2;
    if      (sc_mode == 0) { bq_lp2(&sc1, f0, 0.7071067811865476, fs); }
    else if (sc_mode == 1) { bq_lp1(&sc1, f0, fs); }
    else if (sc_mode == 2) { bq_lp2(&sc1, f0, 0.5, fs); }
    else if (sc_mode == 3) { bq_lp2(&sc1, f0, 0.7071067811865476, fs); bq_lp1(&sc2, f0, fs); }
    else if (sc_mode == 4) { bq_lp2(&sc1, f0, 0.5411961, fs); bq_lp2(&sc2, f0, 1.3065630, fs); }
    else                   { bq_lp2(&sc1, f0, 0.7071067811865476, fs); bq_lp2(&sc2, f0, 0.7071067811865476, fs); }
    Hilb hb; hilb_init(&hb, f_hilb, fs);

    double cl[5];
    if (lpg_m == 0) {
        double Kl = tan(PId*20.0/fs), Ql = 0.651, dl = 1.0 + Kl/Ql + Kl*Kl;
        cl[0]=(float)(Kl*Kl/dl); cl[1]=2*(float)cl[0]; cl[2]=cl[0];
        cl[3]=(float)(2*(Kl*Kl-1)/dl); cl[4]=(float)((1-Kl/Ql+Kl*Kl)/dl);
    } else {
        cl[0]=1.709999992e-6; cl[1]=2*cl[0]; cl[2]=cl[0]; cl[3]=-1.995981812; cl[4]=0.995988607;
    }
    vDSP_biquadm_Setup lpg = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float wi[512], wo[512]; for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(lpg,in,1,out,1,512);}

    double G_max_lin = pow(10.0, g_max/20.0), K = 2.0*PId*f0/fs;
    double kp_old = K/G_max_lin, kp_new = kp_old, zLo=0, zRo=0, zLn=0, zRn=0;
    int xf_len = 961, xf_pos = xf_len; double inv_xf = 1.0/960.0;
    double g_ring[1024], g_sum = 0; int g_idx = 0, g_cnt = 0;
    double slope = 1.0 - 1.0/ratio;
    float cur_gt = (float)G_max_lin, gin[512], gout[512];
    double se=0, sr=0, mx=0;

    for (size_t pos = 0; pos < N; pos += bs) {
        size_t m = (pos+bs<=N)?bs:(N-pos);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double sc = bq_step(&sc1, (double)inL[i]+inR[i]);
            if (sc_mode >= 3) sc = bq_step(&sc2, sc);
            double env2 = hilb_env2(&hb, sc);
            if ((int)(i & 15) == hop_ph) {
                double lvl = 10.0*log10(env2 + 1e-30) - 3.010299956639812;
                cur_gt = (float)pow(10.0, gain_db_bsp3_up(lvl, thresh, slope, g_max)/20.0);
            }
            gin[k] = cur_gt;
        }
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, (vDSP_Length)m);
        for (size_t k = 0; k < m; k++) {
            double gv = gout[k]; if (gv < 0.2) gv = 0.2;
            if (g_cnt < 1024) { g_ring[g_idx]=gv; g_sum+=gv; g_cnt++; }
            else { g_sum += gv - g_ring[g_idx]; g_ring[g_idx]=gv; }
            g_idx = (g_idx+1)&1023;
        }
        if (xf_pos >= xf_len) {
            double g_box = g_sum/(double)g_cnt; if (g_box < 0.2) g_box = 0.2;
            kp_new = K/g_box; if (pos == 0) kp_old = kp_new;
            zLn = zLo; zRn = zRo; xf_pos = 0;
        }
        double pb0o=kp_old/(1+kp_old), pa1o=(kp_old-1)/(1+kp_old);
        double pb0n=kp_new/(1+kp_new), pa1n=(kp_new-1)/(1+kp_new);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k; double G = gout[k]; if (G < 0.2) G = 0.2;
            double xL=inL[i], xR=inR[i];
            double lpLo=pb0o*xL+zLo; zLo=pb0o*xL-pa1o*lpLo;
            double lpRo=pb0o*xR+zRo; zRo=pb0o*xR-pa1o*lpRo;
            double lpL=lpLo, lpR=lpRo;
            if (xf_pos < xf_len) {
                double lpLn=pb0n*xL+zLn; zLn=pb0n*xL-pa1n*lpLn;
                double lpRn=pb0n*xR+zRn; zRn=pb0n*xR-pa1n*lpRn;
                double u = (xf_pos < 960) ? (xf_pos * inv_xf) : 1.0;
                double w = u * u;
                lpL = (1-w)*lpLo + w*lpLn; lpR = (1-w)*lpRo + w*lpRn;
                if (++xf_pos >= xf_len) { kp_old=kp_new; zLo=zLn; zRo=zRn; pb0o=pb0n; pa1o=pa1n; }
            }
            if (i >= 4096) {
                double eL = (xL+(G-1)*lpL) - refL[i], eR = (xR+(G-1)*lpR) - refR[i];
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
    const char *cap025 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *in25L=malloc(N*4), *in25R=malloc(N*4), *in100L=malloc(N*4), *in100R=malloc(N*4);
    float *r25L=malloc(N*4), *r25R=malloc(N*4), *r100L=malloc(N*4), *r100R=malloc(N*4);
    load_f32_stereo(cap025, in25L, in25R, N); load_f32_stereo(cap100, in100L, in100R, N);
    char p[512];
    snprintf(p,sizeof(p),"%s/tone2_s8_v025_ref.f32",dir); load_f32_stereo(p, r25L, r25R, N);
    snprintf(p,sizeof(p),"%s/tone2_s8_v100_ref.f32",dir); load_f32_stereo(p, r100L, r100R, N);

    double t25 = 0.25 / 0.44221925735473633;
    double f25 = 400.0 * pow(374.1657409667969/400.0, t25), g25 = 18.0 + t25*(8.0-18.0);
    double f100 = 360.0, g100 = 3.5, R = 2.5, T = -14.695173263549805;

    printf("=== 1. Slot 8 sc_lp mode (with Q651 + BSP3, f_hilb=sqrt(20*f0)) ===\n");
    const char *scnames[] = {"LP2 Butt (Q=0.7071)", "LP1", "LP2 Q=0.5", "LP3 Butt", "LP4 Butt", "LP2+LP2 (LR4)"};
    for (int sm = 0; sm < 6; sm++) {
        double m0, m1;
        double s0 = run_s8(in25L, in25R, r25L, r25R, N, f25, g25, R, T, sm, sqrt(20*f25), 0, 0, &m0);
        double s1 = run_s8(in100L, in100R, r100L, r100R, N, f100, g100, R, T, sm, sqrt(20*f100), 0, 0, &m1);
        printf("  %-22s | v025=%6.2f dB (%.5f) | v100=%6.2f dB (%.5f)\n", scnames[sm], s0, m0, s1, m1);
    }

    printf("\n=== 2. Slot 8 f_hilb sweep (with LP2 Butt, Q651+BSP3 & WIDE+BSP3) ===\n");
    double fhs[] = {60, 70, 75, 80, 85, 88, 92, 100, 110, 120};
    for (int fi = 0; fi < 10; fi++) {
        double m0, m1, m2, m3;
        double s0 = run_s8(in25L, in25R, r25L, r25R, N, f25, g25, R, T, 0, fhs[fi], 0, 0, &m0);
        double s1 = run_s8(in100L, in100R, r100L, r100R, N, f100, g100, R, T, 0, fhs[fi], 0, 0, &m1);
        double s2 = run_s8(in25L, in25R, r25L, r25R, N, f25, g25, R, T, 0, fhs[fi], 0, 1, &m2);
        double s3 = run_s8(in100L, in100R, r100L, r100R, N, f100, g100, R, T, 0, fhs[fi], 0, 1, &m3);
        printf("  f_hilb=%5.1f Hz | Q651: v025=%6.2f v100=%6.2f | WIDE: v025=%6.2f v100=%6.2f\n", fhs[fi], s0, s1, s2, s3);
    }

    printf("\n=== 3. Slot 8 hop_phase sweep (0, 1, 4, 8, 12, 15) ===\n");
    int phs[] = {0, 1, 4, 8, 12, 15};
    for (int pi = 0; pi < 6; pi++) {
        double m0, m1;
        double s0 = run_s8(in25L, in25R, r25L, r25R, N, f25, g25, R, T, 0, sqrt(20*f25), phs[pi], 0, &m0);
        double s1 = run_s8(in100L, in100R, r100L, r100R, N, f100, g100, R, T, 0, sqrt(20*f100), phs[pi], 0, &m1);
        printf("  hop_ph=%2d | v025=%6.2f dB (%.5f) | v100=%6.2f dB (%.5f)\n", phs[pi], s0, m0, s1, m1);
    }
    return 0;
}
