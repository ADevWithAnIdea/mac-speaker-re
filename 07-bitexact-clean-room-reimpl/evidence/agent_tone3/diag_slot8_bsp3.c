/* Slot 8 error decomposition with exact 44-knot BSP3:
 * 1) Print top 10 worst blocks of Slot 8 (v025 & v100) showing x_rms, G_ora vs G_our, and LP1 fit residual!
 * 2) Compute the TRUE Oracle-G ceiling using our 1024-boxcar + 961-sample u^2 crossfade!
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

static void analyze_s8(const char *tag, const float *inL, const float *inR, const float *refL, const float *refR,
                       size_t N, double f0, double g_max, double ratio, double thresh) {
    const double fs = 48000.0; const size_t bs = 512;
    Bq sc_lp; bq_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    Hilb hb; hilb_init(&hb, sqrt(20.0 * f0), fs);
    double Kl = tan(PId*20.0/fs), Ql = 0.651, dl = 1.0 + Kl/Ql + Kl*Kl;
    double cl[5] = { (float)(Kl*Kl/dl), 2*(float)(Kl*Kl/dl), (float)(Kl*Kl/dl),
                     (float)(2*(Kl*Kl-1)/dl), (float)((1-Kl/Ql+Kl*Kl)/dl) };
    vDSP_biquadm_Setup lpg = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float wi[512], wo[512]; for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(lpg,in,1,out,1,512);}

    double G_max_lin = pow(10.0, g_max/20.0), K = 2.0*PId*f0/fs;
    double kp_old = K/G_max_lin, kp_new = kp_old, zLo=0, zRo=0, zLn=0, zRn=0;
    int xf_len = 961, xf_pos = xf_len; double inv_xf = 1.0/960.0;
    double g_ring[1024], g_sum = 0; int g_idx = 0, g_cnt = 0;
    double slope = 1.0 - 1.0/ratio;
    float cur_gt = (float)G_max_lin, gin[512], gout[512];

    double se_our = 0, se_fitG = 0, sr = 0;
    double mx_our = 0, mx_fitG = 0;
    /* Also record per-block error to inspect worst blocks! */
    int nblk = (int)(N / 512);
    double *berr = calloc(nblk, sizeof(double));
    double *bfit = calloc(nblk, sizeof(double));
    double *g_our_blk = calloc(nblk, sizeof(double));
    double *g_ora_blk = calloc(nblk, sizeof(double));

    for (int bi = 0; bi < nblk; bi++) {
        size_t pos = (size_t)bi * 512;
        size_t m = 512;
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double sc = bq_step(&sc_lp, (double)inL[i]+inR[i]);
            double env2 = hilb_env2(&hb, sc);
            if ((i & 15) == 0) {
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
        double lpLb[512], lpRb[512], gmean = 0;
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k; double G = gout[k]; if (G < 0.2) G = 0.2;
            gmean += G;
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
            lpLb[k] = lpL; lpRb[k] = lpR;
            double yL = xL + (G-1)*lpL, yR = xR + (G-1)*lpR;
            if (bi >= 8) {
                double eL = yL - refL[i], eR = yR - refR[i];
                se_our += eL*eL + eR*eR;
                berr[bi] += eL*eL + eR*eR;
                sr += (double)refL[i]*refL[i] + (double)refR[i]*refR[i];
                if (fabs(eL)>mx_our) mx_our=fabs(eL); if (fabs(eR)>mx_our) mx_our=fabs(eR);
            }
        }
        /* Fit best 64-sample-chunk G_ora on top of our LP1 stream! */
        double g_ora_sum = 0;
        for (size_t c0 = 0; c0 < 512; c0 += 64) {
            double num = 0, den = 0;
            for (size_t k = c0; k < c0 + 64; k++) {
                size_t i = pos + k;
                num += (refL[i] - inL[i])*lpLb[k] + (refR[i] - inR[i])*lpRb[k];
                den += lpLb[k]*lpLb[k] + lpRb[k]*lpRb[k];
            }
            double gfit = (den > 1e-12) ? (1.0 + num/den) : (gmean/512.0);
            g_ora_sum += gfit;
            for (size_t k = c0; k < c0 + 64; k++) {
                size_t i = pos + k;
                double eL = (inL[i] + (gfit-1)*lpLb[k]) - refL[i];
                double eR = (inR[i] + (gfit-1)*lpRb[k]) - refR[i];
                if (bi >= 8) {
                    se_fitG += eL*eL + eR*eR;
                    bfit[bi] += eL*eL + eR*eR;
                    if (fabs(eL)>mx_fitG) mx_fitG=fabs(eL); if (fabs(eR)>mx_fitG) mx_fitG=fabs(eR);
                }
            }
        }
        g_our_blk[bi] = gmean / 512.0;
        g_ora_blk[bi] = g_ora_sum / 8.0;
    }
    vDSP_biquadm_DestroySetup(lpg);
    printf("=== %s Decomposition [4096:] ===\n", tag);
    printf("  Our full model          : SNR = %6.2f dB | max = %.5f\n", 10*log10(sr/se_our), mx_our);
    printf("  With 64-samp fitted G   : SNR = %6.2f dB | max = %.5f  <-- (LP1/Kp/xfade ceiling!)\n", 10*log10(sr/se_fitG), mx_fitG);
    /* Print top 8 worst blocks! */
    printf("  Top 8 worst blocks:\n");
    for (int top = 0; top < 8; top++) {
        int best_b = -1; double bv = -1;
        for (int bi = 8; bi < nblk; bi++) if (berr[bi] > bv) { bv = berr[bi]; best_b = bi; }
        if (best_b < 0) break;
        printf("    blk %4d: err_our=%.3e | err_fitG=%.3e (%.1f%% is LP1/Kp) | G_our=%.4f G_ora=%.4f (dG=%+.4f)\n",
               best_b, sqrt(berr[best_b]/1024), sqrt(bfit[best_b]/1024), 100.0*bfit[best_b]/(berr[best_b]+1e-30),
               g_our_blk[best_b], g_ora_blk[best_b], g_our_blk[best_b]-g_ora_blk[best_b]);
        berr[best_b] = -1;
    }
    free(berr); free(bfit); free(g_our_blk); free(g_ora_blk);
}

int main(void) {
    const size_t N = 613134;
    const char *cap025 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *inL=malloc(N*4), *inR=malloc(N*4), *refL=malloc(N*4), *refR=malloc(N*4);
    char p[512];
    double t25 = 0.25 / 0.44221925735473633;
    double f_025 = 400.0 * pow(374.1657409667969/400.0, t25), g_025 = 18.0 + t25*(8.0-18.0);
    load_f32_stereo(cap025, inL, inR, N);
    snprintf(p, sizeof(p), "%s/tone2_s8_v025_ref.f32", dir); load_f32_stereo(p, refL, refR, N);
    analyze_s8("Slot 8 (v025)", inL, inR, refL, refR, N, f_025, g_025, 2.5, -14.695173263549805);

    load_f32_stereo(cap100, inL, inR, N);
    snprintf(p, sizeof(p), "%s/tone2_s8_v100_ref.f32", dir); load_f32_stereo(p, refL, refR, N);
    analyze_s8("Slot 8 (v100)", inL, inR, refL, refR, N, 360.0, 3.5, 2.5, -14.695173263549805);
    return 0;
}
