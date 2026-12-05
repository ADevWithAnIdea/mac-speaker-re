/* Diagnostic decomposition of 05_Tone2 Slot 8 (type=17, v025 & v100) and Slots 0, 2, 10, 13:
 * 1) Split Slot 8 error into G(t) error vs LP1/Kp/boxcar/crossfade error!
 * 2) Sweep crossfade curve shapes, xf_len, lp_new init, boxcar window, Kp source, K formula, f_hilb!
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
static void hilb_init(Hilb *h, double f_hilb, double fs, const double r[4]) {
    memset(h, 0, sizeof(*h));
    double K = tan(PId * f_hilb / fs);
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

static inline double soft_knee_c2(double u, double W) {
    if (W <= 0.0) return (u > 0.0) ? u : 0.0;
    if (u <= -0.5*W) return 0.0;
    if (u >=  0.5*W) return u;
    double t = (u + 0.5*W) / W;
    return W * (t*t*t - 0.5*t*t*t*t);
}

static void load_f32_stereo(const char *path, float *L, float *R, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float *buf = (float *)malloc(2 * n * sizeof(float));
    fread(buf, sizeof(float), 2 * n, f);
    fclose(f);
    for (size_t i = 0; i < n; i++) { L[i] = buf[2*i]; R[i] = buf[2*i+1]; }
    free(buf);
}

static double snr_db(const float *yL, const float *yR, const float *rL, const float *rR,
                     size_t start, size_t end, double *max_out) {
    double se = 0, sr = 0, mx = 0;
    for (size_t i = start; i < end; i++) {
        double eL = (double)yL[i] - rL[i], eR = (double)yR[i] - rR[i];
        se += eL*eL + eR*eR;
        sr += (double)rL[i]*rL[i] + (double)rR[i]*rR[i];
        if (fabs(eL) > mx) mx = fabs(eL);
        if (fabs(eR) > mx) mx = fabs(eR);
    }
    if (max_out) *max_out = mx;
    return 10.0 * log10((sr + 1e-30) / (se + 1e-30));
}

static void run_s8(const float *inL, const float *inR, float *outL, float *outR, size_t N,
                   double f0, double g_max, double ratio, double thresh,
                   double W_knee, double f_hilb_mul, int xf_shape, int xf_len,
                   int lp_init_mode, int box_len, int kp_src, int k_tan,
                   int kp_mode, double kp_fc, int use_vdsp_lpg, double lpg_Q) {
    const double fs = 48000.0;
    const size_t bs = 512;
    Bq sc_lp; bq_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    Hilb hb;
    const double r4[4] = {0.1514, 0.5970, 1.6750, 6.6053};
    hilb_init(&hb, sqrt(20.0 * f0) * f_hilb_mul, fs, r4);

    /* lp_g via native vDSP_biquadm */
    double Kl = tan(PId * 20.0 / fs), dl = 1.0 + Kl/lpg_Q + Kl*Kl;
    double b0l = Kl*Kl/dl;
    double cl[5] = { b0l, 2*b0l, b0l, 2*(Kl*Kl-1)/dl, (1 - Kl/lpg_Q + Kl*Kl)/dl };
    vDSP_biquadm_Setup lpg_s = vDSP_biquadm_CreateSetup(cl, 1, 1);
    /* Warm up to 1.0 */
    float w_in[512], w_out[512];
    for (int i = 0; i < 512; i++) w_in[i] = 1.0f;
    for (int b = 0; b < 48; b++) {
        const float *ins[1] = {w_in}; float *outs[1] = {w_out};
        vDSP_biquadm(lpg_s, ins, 1, outs, 1, 512);
    }
    (void)use_vdsp_lpg;

    double G_max_lin = pow(10.0, g_max / 20.0);
    double K = k_tan ? (2.0 * tan(PId * f0 / fs)) : (2.0 * PId * f0 / fs);
    double kp_old = K / G_max_lin, kp_new = kp_old;
    double zLo = 0, zRo = 0, zLn = 0, zRn = 0;
    int xf_pos = xf_len;
    double inv_xf = 1.0 / (double)(xf_len - 1);

    /* Boxcar ring */
    double g_ring[4096];
    double g_sum = 0;
    int g_idx = 0, g_cnt = 0;
    Bq kp_lp; bq_lp2(&kp_lp, kp_fc, 0.7071067811865476, fs);
    kp_lp.z1 = kp_old * (1.0 - kp_lp.b0);
    kp_lp.z2 = kp_old * (kp_lp.b2 - kp_lp.a2);

    double slope = 1.0 - 1.0 / ratio;
    double t_lo = thresh - g_max / slope;
    float cur_gt = (float)G_max_lin;
    float gin[512], gout[512];

    for (size_t pos = 0; pos < N; pos += bs) {
        size_t m = (pos + bs <= N) ? bs : (N - pos);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double sc = bq_step(&sc_lp, (double)inL[i] + (double)inR[i]);
            double env2 = hilb_env2(&hb, sc);
            if ((i & 15) == 0) {
                double lvl_db = 10.0 * log10(env2 + 1e-30) - 3.010299956639812;
                double clamped = slope * (soft_knee_c2(thresh - lvl_db, W_knee) -
                                          soft_knee_c2(t_lo - lvl_db, W_knee));
                cur_gt = (float)pow(10.0, clamped / 20.0);
            }
            gin[k] = cur_gt;
        }
        const float *ins[1] = {gin}; float *outs[1] = {gout};
        vDSP_biquadm(lpg_s, ins, 1, outs, 1, (vDSP_Length)m);

        /* Boxcar over gout (kp_src=0) or gin (kp_src=1) */
        for (size_t k = 0; k < m; k++) {
            double gv = (kp_src == 0) ? (double)gout[k] : (double)gin[k];
            if (gv < 0.2) gv = 0.2;
            if (g_cnt < box_len) { g_ring[g_idx] = gv; g_sum += gv; g_cnt++; }
            else { g_sum += gv - g_ring[g_idx]; g_ring[g_idx] = gv; }
            g_idx = (g_idx + 1) % box_len;
        }

        if (kp_mode == 0) {
            /* Crossfade mode */
            if (xf_pos >= xf_len) {
                double g_box = g_sum / (double)g_cnt;
                if (g_box < 0.2) g_box = 0.2;
                kp_new = K / g_box;
                if (pos == 0) kp_old = kp_new;
                if (lp_init_mode == 0) { zLn = zLo; zRn = zRo; }
                else                   { zLn = 0.0; zRn = 0.0; }
                xf_pos = 0;
            }
            double pb0o = kp_old/(1+kp_old), pa1o = (kp_old-1)/(1+kp_old);
            double pb0n = kp_new/(1+kp_new), pa1n = (kp_new-1)/(1+kp_new);
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double G = (double)gout[k]; if (G < 0.2) G = 0.2;
                double xL = inL[i], xR = inR[i];
                double lpLo = pb0o*xL + zLo; zLo = pb0o*xL - pa1o*lpLo;
                double lpRo = pb0o*xR + zRo; zRo = pb0o*xR - pa1o*lpRo;
                double lpL = lpLo, lpR = lpRo;
                if (xf_pos < xf_len) {
                    double lpLn = pb0n*xL + zLn; zLn = pb0n*xL - pa1n*lpLn;
                    double lpRn = pb0n*xR + zRn; zRn = pb0n*xR - pa1n*lpRn;
                    double u = (xf_pos < xf_len - 1) ? ((double)xf_pos * inv_xf) : 1.0;
                    double w;
                    if      (xf_shape == 0) w = u * u;
                    else if (xf_shape == 1) w = u;
                    else if (xf_shape == 2) w = 3*u*u - 2*u*u*u;
                    else if (xf_shape == 3) w = sin(0.5 * PId * u), w = w*w;
                    else                    w = 1.0 - (1.0 - u)*(1.0 - u);
                    lpL = (1.0 - w)*lpLo + w*lpLn;
                    lpR = (1.0 - w)*lpRo + w*lpRn;
                    xf_pos++;
                    if (xf_pos >= xf_len) {
                        kp_old = kp_new; zLo = zLn; zRo = zRn;
                        pb0o = pb0n; pa1o = pa1n;
                    }
                }
                outL[i] = (float)(xL + (G - 1.0)*lpL);
                outR[i] = (float)(xR + (G - 1.0)*lpR);
            }
        } else {
            /* Continuous per-sample Kp mode (kp_mode=1: K/gout, kp_mode=2: smoothed Kp via LP2) */
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double G = (double)gout[k]; if (G < 0.2) G = 0.2;
                double kp = (kp_mode == 1) ? (K / G) : bq_step(&kp_lp, K / G);
                double pb0 = kp / (1.0 + kp), pa1 = (kp - 1.0) / (1.0 + kp);
                double xL = inL[i], xR = inR[i];
                double lpL = pb0*xL + zLo; zLo = pb0*xL - pa1*lpL;
                double lpR = pb0*xR + zRo; zRo = pb0*xR - pa1*lpR;
                outL[i] = (float)(xL + (G - 1.0)*lpL);
                outR[i] = (float)(xR + (G - 1.0)*lpR);
            }
        }
    }
    vDSP_biquadm_DestroySetup(lpg_s);
}

/* Oracle-G upper bound check: solve optimal constant G_blk per 512-sample block on Slot 8! */
static void check_oracle_G_bound(const float *inL, const float *inR, const float *refL, const float *refR,
                                 size_t N, double f0, double g_max) {
    /* First compute our baseline LP1 stream, then solve optimal G per 64-sample chunk! */
    const double fs = 48000.0;
    double K = 2.0 * PId * f0 / fs;
    /* Iterative: start from G=1, compute LP(K/G), re-fit G per 64-sample chunk */
    double *G_est = (double *)malloc(N * sizeof(double));
    for (size_t i = 0; i < N; i++) G_est[i] = pow(10.0, 0.5*g_max/20.0);
    float *oL = (float *)malloc(N * sizeof(float));
    float *oR = (float *)malloc(N * sizeof(float));
    double *lpL = (double *)malloc(N * sizeof(double));
    double *lpR = (double *)malloc(N * sizeof(double));

    for (int it = 0; it < 4; it++) {
        double zL = 0, zR = 0;
        for (size_t i = 0; i < N; i++) {
            double kp = K / G_est[i];
            double pb0 = kp/(1+kp), pa1 = (kp-1)/(1+kp);
            double yL = pb0*inL[i] + zL; zL = pb0*inL[i] - pa1*yL;
            double yR = pb0*inR[i] + zR; zR = pb0*inR[i] - pa1*yR;
            lpL[i] = yL; lpR[i] = yR;
        }
        /* Fit G per 64-sample chunk */
        for (size_t pos = 0; pos < N; pos += 64) {
            size_t end = (pos + 64 <= N) ? (pos + 64) : N;
            double num = 0, den = 0;
            for (size_t i = pos; i < end; i++) {
                double dL = refL[i] - inL[i], dR = refR[i] - inR[i];
                num += dL * lpL[i] + dR * lpR[i];
                den += lpL[i]*lpL[i] + lpR[i]*lpR[i];
            }
            double g = (den > 1e-10) ? (1.0 + num / den) : 1.0;
            if (g < 1.0) g = 1.0;
            if (g > 3.5) g = 3.5;
            for (size_t i = pos; i < end; i++) {
                G_est[i] = g;
                oL[i] = (float)(inL[i] + (g - 1.0)*lpL[i]);
                oR[i] = (float)(inR[i] + (g - 1.0)*lpR[i]);
            }
        }
    }
    double mx = 0;
    double s = snr_db(oL, oR, refL, refR, 4096, N, &mx);
    printf("Oracle-64-chunk-G + continuous LP1(K/G) ceiling on Slot 8: SNR = %.2f dB | max = %.5f\n", s, mx);
    free(G_est); free(oL); free(oR); free(lpL); free(lpR);
}

int main(void) {
    const size_t N = 613134;
    const char *cap025 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char r025[512], r100[512];
    snprintf(r025, sizeof(r025), "%s/tone2_s8_v025_ref.f32", dir);
    snprintf(r100, sizeof(r100), "%s/tone2_s8_v100_ref.f32", dir);

    float *in025L = malloc(N*4), *in025R = malloc(N*4);
    float *in100L = malloc(N*4), *in100R = malloc(N*4);
    float *ref025L = malloc(N*4), *ref025R = malloc(N*4);
    float *ref100L = malloc(N*4), *ref100R = malloc(N*4);
    float *oL = malloc(N*4), *oR = malloc(N*4);
    load_f32_stereo(cap025, in025L, in025R, N);
    load_f32_stereo(cap100, in100L, in100R, N);
    load_f32_stereo(r025, ref025L, ref025R, N);
    load_f32_stereo(r100, ref100L, ref100R, N);

    /* Exact Slot 8 Aux-morphed params at mvsc=0.25 and mvsc=1.00:
     * A=(0, g=18, f=400), M=(0.45, g=8, f=374.1657), B=(1.0, g=3.5, f=360), R=2.5, T=-14.6952
     * Wait: compute exact t = 0.25 / 0.45 = 5/9 -> g = 18 + (5/9)*(8-18) = 12.444444, f = 400*(374.1657/400)^(5/9) = 385.405!
     * Let's verify exact params from Stage05Tone2!
     */
    double f_025 = 400.0 * pow(374.165738677 / 400.0, 0.25 / 0.45);
    double g_025 = 18.0 + (0.25 / 0.45) * (8.0 - 18.0);
    double f_100 = 360.0, g_100 = 3.5;
    double R = 2.5, T = -14.6952;

    printf("=== Slot 8 Ceiling Check (v025, g=%.4f f0=%.4f) ===\n", g_025, f_025);
    check_oracle_G_bound(in025L, in025R, ref025L, ref025R, N, f_025, g_025);
    printf("=== Slot 8 Ceiling Check (v100, g=%.4f f0=%.4f) ===\n", g_100, f_100);
    check_oracle_G_bound(in100L, in100R, ref100L, ref100R, N, f_100, g_100);

    printf("\n=== Slot 8 Ablation Sweep (steady [4096:]) ===\n");
    printf("%-38s | v025 SNR (max)       | v100 SNR (max)\n", "Config");
    struct { const char *name; double W; double fhm; int xfs; int xfl; int lpi; int box; int kps; int ktan; int kpm; double kpfc; } cfgs[] = {
        {"baseline (W=6.0, u^2, 961, zcopy, b1024)", 6.0, 1.0, 0, 961, 0, 1024, 0, 0, 0, 14.0},
        {"W=6.5",                                    6.5, 1.0, 0, 961, 0, 1024, 0, 0, 0, 14.0},
        {"W=6.67",                                   6.67,1.0, 0, 961, 0, 1024, 0, 0, 0, 14.0},
        {"xf_shape=linear (u)",                      6.0, 1.0, 1, 961, 0, 1024, 0, 0, 0, 14.0},
        {"xf_shape=smoothstep (3u^2-2u^3)",          6.0, 1.0, 2, 961, 0, 1024, 0, 0, 0, 14.0},
        {"xf_shape=sin^2",                           6.0, 1.0, 3, 961, 0, 1024, 0, 0, 0, 14.0},
        {"xf_shape=1-(1-u)^2",                       6.0, 1.0, 4, 961, 0, 1024, 0, 0, 0, 14.0},
        {"xf_len=960",                               6.0, 1.0, 0, 960, 0, 1024, 0, 0, 0, 14.0},
        {"xf_len=512",                               6.0, 1.0, 0, 512, 0, 1024, 0, 0, 0, 14.0},
        {"xf_len=1920",                              6.0, 1.0, 0, 1920,0, 1024, 0, 0, 0, 14.0},
        {"lp_init=ZERO (zLn=0)",                     6.0, 1.0, 0, 961, 1, 1024, 0, 0, 0, 14.0},
        {"box=512",                                  6.0, 1.0, 0, 961, 0,  512, 0, 0, 0, 14.0},
        {"box=2048",                                 6.0, 1.0, 0, 961, 0, 2048, 0, 0, 0, 14.0},
        {"box=1 (no boxcar, last gout)",             6.0, 1.0, 0, 961, 0,    1, 0, 0, 0, 14.0},
        {"kp_src=gin (pre-lpg)",                     6.0, 1.0, 0, 961, 0, 1024, 1, 0, 0, 14.0},
        {"K = 2*tan(pi*f0/fs)",                      6.0, 1.0, 0, 961, 0, 1024, 0, 1, 0, 14.0},
        {"kp_mode=1 (continuous K/G)",               6.0, 1.0, 0, 961, 0, 1024, 0, 0, 1, 14.0},
        {"kp_mode=2 (LP2 14Hz smoothed Kp)",         6.0, 1.0, 0, 961, 0, 1024, 0, 0, 2, 14.0},
        {"kp_mode=2 (LP2 20Hz smoothed Kp)",         6.0, 1.0, 0, 961, 0, 1024, 0, 0, 2, 20.0},
        {"f_hilb * 0.5",                             6.0, 0.5, 0, 961, 0, 1024, 0, 0, 0, 14.0},
        {"f_hilb * 0.75",                            6.0, 0.75,0, 961, 0, 1024, 0, 0, 0, 14.0},
        {"f_hilb * 1.25",                            6.0, 1.25,0, 961, 0, 1024, 0, 0, 0, 14.0},
        {"f_hilb * 1.5",                             6.0, 1.5, 0, 961, 0, 1024, 0, 0, 0, 14.0},
        {"f_hilb = f0 (mul=4.38)",                   6.0, 4.38,0, 961, 0, 1024, 0, 0, 0, 14.0},
    };
    int nc = (int)(sizeof(cfgs)/sizeof(cfgs[0]));
    for (int i = 0; i < nc; i++) {
        double m0, m1;
        run_s8(in025L, in025R, oL, oR, N, f_025, g_025, R, T, cfgs[i].W, cfgs[i].fhm, cfgs[i].xfs, cfgs[i].xfl,
               cfgs[i].lpi, cfgs[i].box, cfgs[i].kps, cfgs[i].ktan, cfgs[i].kpm, cfgs[i].kpfc, 1, 0.6513);
        double s0 = snr_db(oL, oR, ref025L, ref025R, 4096, N, &m0);
        run_s8(in100L, in100R, oL, oR, N, f_100, g_100, R, T, cfgs[i].W, cfgs[i].fhm, cfgs[i].xfs, cfgs[i].xfl,
               cfgs[i].lpi, cfgs[i].box, cfgs[i].kps, cfgs[i].ktan, cfgs[i].kpm, cfgs[i].kpfc, 1, 0.6513);
        double s1 = snr_db(oL, oR, ref100L, ref100R, 4096, N, &m1);
        printf("%-38s | %6.2f dB (%.5f) | %6.2f dB (%.5f)\n", cfgs[i].name, s0, m0, s1, m1);
    }
    return 0;
}
