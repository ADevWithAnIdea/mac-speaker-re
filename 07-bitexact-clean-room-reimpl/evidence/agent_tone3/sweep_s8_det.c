#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_lp2(Bq *q, double fc, double Q, double fs) {
    double K = tan(M_PI * fc / fs), d = 1.0 + K/Q + K*K;
    q->b0 = (K*K)/d; q->b1 = 2.0*q->b0; q->b2 = q->b0;
    q->a1 = 2.0*(K*K - 1.0)/d; q->a2 = (1.0 - K/Q + K*K)/d;
    q->z1 = q->z2 = 0.0;
}
static inline double step(Bq *q, double x) {
    double y = q->b0*x + q->z1;
    q->z1 = q->b1*x - q->a1*y + q->z2;
    q->z2 = q->b2*x - q->a2*y;
    return y;
}
static double soft_knee(double x, double W) {
    if (W <= 0.0) return x > 0.0 ? x : 0.0;
    double h = 0.5 * W;
    if (x <= -h) return 0.0;
    if (x >= h) return x;
    double t = x + h;
    return (t*t)/(2.0*W);
}

static void run_cfg(const float *x, const float *yref, size_t nf,
                    int det_mode, double det_p, double Wlo, double Whi,
                    double fc_g, double fc_p, int blk_p, double T_off, double sc_fc) {
    double fs = 48000.0, f0 = 385.184, gmax = 12.3467, R = 2.5, T = -14.69522 + T_off;
    Bq sc1, lp_g, lp_p;
    bq_lp2(&sc1, sc_fc, 0.7071067811865476, fs);
    bq_lp2(&lp_g, fc_g, 0.653, fs);
    bq_lp2(&lp_p, fc_p, 0.653, fs);
    double g_off = 0.1178, G_init = pow(10.0, (gmax + g_off)/20.0);
    lp_g.z1 = (1.0 - lp_g.b0)*G_init; lp_g.z2 = (lp_g.b2 - lp_g.a2)*G_init;
    double K = 2.0 * M_PI * f0 / fs; // test 2*pi*f0/fs vs 2*tan
    double Kp0 = K / G_init;
    lp_p.z1 = (1.0 - lp_p.b0)*Kp0; lp_p.z2 = (lp_p.b2 - lp_p.a2)*Kp0;

    double *sc_arr = malloc(nf*sizeof(double));
    for (size_t i = 0; i < nf; i++) sc_arr[i] = step(&sc1, (double)x[i*2] + (double)x[i*2+1]);

    double a_det = (det_p > 0) ? exp(-1.0/(fs*det_p)) : 0.0;
    size_t M = (det_mode == 1) ? (size_t)det_p : 1;
    double pwr = 0.0, cur_Kp = Kp0, xL1=0, xR1=0, yL1=0, yR1=0, slope = 1.0 - 1.0/R;
    double sig = 0.0, err = 0.0, mx = 0.0;

    // For det_mode == 2: sliding window RMS of length M
    double *ring = NULL; double rsum = 0.0; size_t ridx = 0;
    if (det_mode == 2) { M = (size_t)det_p; ring = calloc(M, sizeof(double)); }

    // For det_mode == 3: asymmetric peak/RMS (fast attack 0.5ms, slow release det_p)
    double a_att = exp(-1.0/(fs*0.0005)), a_rel = (det_p > 0) ? exp(-1.0/(fs*det_p)) : 0.0;

    for (size_t pos = 0; pos < nf; pos += (det_mode == 1 ? M : 1)) {
        size_t m = (det_mode == 1) ? ((pos + M <= nf) ? M : (nf - pos)) : 1;
        double blk_lvl = -300.0;
        if (det_mode == 1) {
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) acc += sc_arr[pos+k]*sc_arr[pos+k];
            blk_lvl = 10.0*log10(acc/(double)m + 1e-30) - 3.010299956639812;
        }
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double lvl;
            if (det_mode == 1) {
                lvl = blk_lvl;
            } else if (det_mode == 0) {
                double s2 = sc_arr[i]*sc_arr[i];
                pwr = a_det*pwr + (1.0 - a_det)*s2;
                lvl = 10.0*log10(pwr + 1e-30) - 3.010299956639812;
            } else if (det_mode == 2) {
                double s2 = sc_arr[i]*sc_arr[i];
                rsum += s2 - ring[ridx];
                ring[ridx] = s2;
                if (++ridx == M) ridx = 0;
                if (rsum < 0.0) rsum = 0.0;
                lvl = 10.0*log10(rsum/(double)M + 1e-30) - 3.010299956639812;
            } else {
                double s2 = sc_arr[i]*sc_arr[i];
                if (s2 > pwr) pwr = a_att*pwr + (1.0 - a_att)*s2;
                else          pwr = a_rel*pwr + (1.0 - a_rel)*s2;
                lvl = 10.0*log10(pwr + 1e-30) - 3.010299956639812;
            }
            double boost = slope * soft_knee(T - lvl, Wlo);
            double cl = gmax - soft_knee(gmax - boost, Whi);
            double Gt = pow(10.0, (cl + g_off)/20.0);
            double G = step(&lp_g, Gt);
            if (G < 0.2) G = 0.2;
            if (!blk_p || (i & 511) == 0) cur_Kp = K / G;
            double Kp = step(&lp_p, cur_Kp);
            if (Kp < 1e-5) Kp = 1e-5;
            double pb0 = Kp/(1+Kp), a1 = (Kp-1)/(1+Kp);
            double xL = x[i*2], xR = x[i*2+1];
            double lpL = pb0*(xL + xL1) - a1*yL1; xL1 = xL; yL1 = lpL;
            double lpR = pb0*(xR + xR1) - a1*yR1; xR1 = xR; yR1 = lpR;
            double oL = xL + (G - 1.0)*lpL, oR = xR + (G - 1.0)*lpR;
            if (i >= 4096) {
                double rL = yref[i*2], rR = yref[i*2+1];
                sig += rL*rL + rR*rR;
                double dL = oL - rL, dR = oR - rR;
                err += dL*dL + dR*dR;
                if (fabs(dL) > mx) mx = fabs(dL);
                if (fabs(dR) > mx) mx = fabs(dR);
            }
        }
    }
    free(sc_arr); if (ring) free(ring);
    printf("dm=%d p=%7.4f W=(%.1f,%.1f) fcg=%4.1f fcp=%4.1f bp=%d T+%.1f sc=%.0f -> SNR=%6.2f dB max=%.5f\n",
           det_mode, det_p, Wlo, Whi, fc_g, fc_p, blk_p, T_off, sc_fc, 10.0*log10(sig/err), mx);
}

int main(void) {
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *p_ref = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32";
    FILE *fi = fopen(p_in, "rb"), *fr = fopen(p_ref, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y, 1, bytes, fr);
    fclose(fi); fclose(fr);

    printf("=== 1. Detector mode & time constant (sc=385 Hz) ===\n");
    for (double td = 0.001; td <= 0.030; td *= 2.0) run_cfg(x,y,nf, 0, td, 4.0, 2.0, 20.0, 14.0, 1, 0.0, 385.184);
    for (int M = 64; M <= 512; M *= 2) run_cfg(x,y,nf, 1, (double)M, 4.0, 2.0, 20.0, 14.0, 1, 0.0, 385.184);
    for (int M = 64; M <= 512; M *= 2) run_cfg(x,y,nf, 2, (double)M, 4.0, 2.0, 20.0, 14.0, 1, 0.0, 385.184);
    for (double tr = 0.005; tr <= 0.040; tr *= 2.0) run_cfg(x,y,nf, 3, tr, 4.0, 2.0, 20.0, 14.0, 1, 0.0, 385.184);

    printf("=== 2. Knee width Wlo/Whi with best detector ===\n");
    run_cfg(x,y,nf, 1, 512, 0.0, 0.0, 20.0, 14.0, 1, 0.0, 385.184);
    run_cfg(x,y,nf, 1, 256, 0.0, 0.0, 20.0, 14.0, 1, 0.0, 385.184);
    run_cfg(x,y,nf, 0, 0.004, 0.0, 0.0, 20.0, 14.0, 1, 0.0, 385.184);
    run_cfg(x,y,nf, 0, 0.008, 0.0, 0.0, 20.0, 14.0, 1, 0.0, 385.184);
    run_cfg(x,y,nf, 0, 0.008, 2.0, 1.0, 20.0, 14.0, 1, 0.0, 385.184);
    return 0;
}
