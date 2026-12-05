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

static void eval_s8(const float *x, const float *yref, size_t nf,
                    double f0, double gmax, double R, double T,
                    int lin_sm, double fc_sm, double Q_sm,
                    int pole_mode, double tau_p, double tau_det, int det_M) {
    // pole_mode:
    //   0: cur_b0, cur_a1 smoothed with tau_p, tgt updated per block
    //   1: NO extra pole lag! Direct Kp = K / G every sample (parallel LP1)!
    //   2: Direct 1st-order shelf b0,b1,a1 from G every sample (TDF-II)!
    //   3: Direct 1st-order shelf b0,b1,a1 updated once per block + smoothed with tau_p!
    double fs = 48000.0;
    Bq sc_lp, lp_g;
    bq_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    bq_lp2(&lp_g, fc_sm, Q_sm, fs);
    double g_off = 0.1178;
    double G_init = pow(10.0, (gmax + g_off)/20.0);
    double init_v = lin_sm ? G_init : (gmax + g_off);
    lp_g.z1 = (1.0 - lp_g.b0)*init_v; lp_g.z2 = (lp_g.b2 - lp_g.a2)*init_v;

    double K = 2.0 * tan(M_PI * f0 / fs);
    double Kp0 = K / G_init;
    double cur_b0 = Kp0/(1+Kp0), cur_a1 = (Kp0-1)/(1+Kp0);
    double a_p = (tau_p > 0) ? exp(-1.0/(fs*tau_p)) : 0.0;
    double a_det = (tau_det > 0) ? exp(-1.0/(fs*tau_det)) : 0.0;
    double slope = 1.0 - 1.0/R;
    double pwr = 0.0, zL = 0.0, zR = 0.0;
    double sig = 0.0, err = 0.0, mx = 0.0;

    // Precompute sc_lp output
    double *sc_arr = malloc(nf*sizeof(double));
    for (size_t i = 0; i < nf; i++) sc_arr[i] = step(&sc_lp, (double)x[i*2] + (double)x[i*2+1]);

    double tgt_b0 = cur_b0, tgt_a1 = cur_a1;
    for (size_t pos = 0; pos < nf; pos += det_M) {
        size_t m = (pos + det_M <= nf) ? det_M : (nf - pos);
        double blk_lvl = -300.0;
        if (det_M > 1) {
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) acc += sc_arr[pos+k]*sc_arr[pos+k];
            blk_lvl = 10.0*log10(acc/(double)m + 1e-30) - 3.010299956639812;
        }
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double lvl;
            if (det_M > 1) {
                lvl = blk_lvl;
            } else {
                double sc = sc_arr[i];
                pwr = a_det*pwr + (1.0 - a_det)*(sc*sc);
                lvl = 10.0*log10(pwr + 1e-30) - 3.010299956639812;
            }
            double boost = slope * soft_knee(T - lvl, 4.0);
            double cl = gmax - soft_knee(gmax - boost, 2.0);
            double gt = lin_sm ? pow(10.0, (cl + g_off)/20.0) : (cl + g_off);
            double gs = step(&lp_g, gt);
            double G = lin_sm ? gs : pow(10.0, gs/20.0);
            if (G < 0.1) G = 0.1;

            double xL = x[i*2], xR = x[i*2+1];
            double oL, oR;
            if (pole_mode == 1) {
                double Kp = K / G;
                double b0 = Kp/(1+Kp), a1 = (Kp-1)/(1+Kp);
                double lpL = b0*xL + zL; zL = b0*xL - a1*lpL;
                double lpR = b0*xR + zR; zR = b0*xR - a1*lpR;
                oL = xL + (G - 1.0)*lpL; oR = xR + (G - 1.0)*lpR;
            } else if (pole_mode == 2) {
                // Direct 1st-order shelf: H(z) = ( (1+K) + (K-1)z^-1 ) / ( (1+K/G) + (K/G-1)z^-1 )
                double Kp = K / G, d = 1.0 + Kp;
                double b0 = (1.0 + K)/d, b1 = (K - 1.0)/d, a1 = (Kp - 1.0)/d;
                oL = b0*xL + zL; zL = b1*xL - a1*oL;
                oR = b0*xR + zR; zR = b1*xR - a1*oR;
            } else if (pole_mode == 0) {
                if ((i & 511) == 0) {
                    double Kp = K / G;
                    tgt_b0 = Kp/(1+Kp); tgt_a1 = (Kp-1)/(1+Kp);
                }
                cur_b0 = a_p*cur_b0 + (1-a_p)*tgt_b0;
                cur_a1 = a_p*cur_a1 + (1-a_p)*tgt_a1;
                double lpL = cur_b0*xL + zL; zL = cur_b0*xL - cur_a1*lpL;
                double lpR = cur_b0*xR + zR; zR = cur_b0*xR - cur_a1*lpR;
                oL = xL + (G - 1.0)*lpL; oR = xR + (G - 1.0)*lpR;
            } else {
                // pole_mode == 3: direct shelf with fixed K, smoothed G -> Kp = K / G, DF-I / SVF!
                // Wait: test parallel with fixed LP1(K / G_max)?? No, test Kp = K / G with b0, a1 smoothed every sample!
                double Kp = K / G;
                tgt_b0 = Kp/(1+Kp); tgt_a1 = (Kp-1)/(1+Kp);
                cur_b0 = a_p*cur_b0 + (1-a_p)*tgt_b0;
                cur_a1 = a_p*cur_a1 + (1-a_p)*tgt_a1;
                double lpL = cur_b0*xL + zL; zL = cur_b0*xL - cur_a1*lpL;
                double lpR = cur_b0*xR + zR; zR = cur_b0*xR - cur_a1*lpR;
                oL = xL + (G - 1.0)*lpL; oR = xR + (G - 1.0)*lpR;
            }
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
    free(sc_arr);
    printf("lin=%d fc=%4.1f Q=%5.3f pm=%d tp=%5.3f td=%6.4f M=%3d -> SNR=%6.2f dB  max=%.5f\n",
           lin_sm, fc_sm, Q_sm, pole_mode, tau_p, tau_det, det_M, 10.0*log10(sig/err), mx);
}

int main(int argc, char **argv) {
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *p_ref = argv[1];
    FILE *fi = fopen(p_in, "rb"), *fr = fopen(p_ref, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y, 1, bytes, fr);
    fclose(fi); fclose(fr);

    // Slot 8 at mvsc = 0.25: f0 = 385.23, gmax = 12.3467, R = 2.5, T = -14.6952
    double f0 = 385.2305, gmax = 12.3467, R = 2.5, T = -14.69522;
    printf("=== Baseline (dB smooth, pm=0) ===\n");
    eval_s8(x, y, nf, f0, gmax, R, T, 0, 18.5, 0.707, 0, 0.022, 0.0003, 1);
    printf("=== Linear G smooth (fc=20.0, Q=0.653) across pole_modes ===\n");
    eval_s8(x, y, nf, f0, gmax, R, T, 1, 20.0, 0.653, 0, 0.022, 0.0003, 1);
    eval_s8(x, y, nf, f0, gmax, R, T, 1, 20.0, 0.653, 1, 0.000, 0.0003, 1);
    eval_s8(x, y, nf, f0, gmax, R, T, 1, 20.0, 0.653, 2, 0.000, 0.0003, 1);
    eval_s8(x, y, nf, f0, gmax, R, T, 1, 20.0, 0.653, 3, 0.010, 0.0003, 1);
    eval_s8(x, y, nf, f0, gmax, R, T, 1, 20.0, 0.653, 3, 0.022, 0.0003, 1);
    printf("=== Linear G smooth + sub-block M=64, 128, 256, 512 ===\n");
    for (int M = 32; M <= 512; M *= 2)
        eval_s8(x, y, nf, f0, gmax, R, T, 1, 20.0, 0.653, 1, 0.0, 0.0, M);
    for (int M = 32; M <= 512; M *= 2)
        eval_s8(x, y, nf, f0, gmax, R, T, 1, 20.0, 0.653, 2, 0.0, 0.0, M);
    printf("=== Linear G smooth + tau_det sweep (pm=1 and pm=2) ===\n");
    double tds[] = {0.0003, 0.001, 0.002, 0.004, 0.008};
    for (int i=0;i<5;i++) {
        eval_s8(x, y, nf, f0, gmax, R, T, 1, 20.0, 0.653, 1, 0.0, tds[i], 1);
        eval_s8(x, y, nf, f0, gmax, R, T, 1, 20.0, 0.653, 2, 0.0, tds[i], 1);
    }
    return 0;
}
