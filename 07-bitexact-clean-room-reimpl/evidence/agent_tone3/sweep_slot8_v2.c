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

// Test architectures for Slot 8 (type=17):
// arch 0: linear G smoothed by lp2(20Hz), parallel LP1(cur_b0, cur_a1), cur updated per-block with 1-pole tau_p
// arch 1: linear G smoothed by lp2(20Hz), parallel LP1(cur_b0, cur_a1), cur updated per-sample with 1-pole tau_p
// arch 2: linear G smoothed by lp2(20Hz), parallel LP1(cur_b0, cur_a1), cur updated per-block with 2nd-order lp2(fc_p)!
// arch 3: DIRECT 1st-order shelf (b0,b1,a1) computed from G_target (unsmoothed!), then (b0,b1,a1) smoothed by lp2(20Hz)!!
// arch 4: DIRECT 1st-order shelf (b0,b1,a1) computed from G_smooth (20Hz), updated once per block (bs=512) with 1-pole tau_p!
// arch 5: linear G smoothed by lp2(20Hz), parallel LP1 with FIXED pole Kp = K / G_max?? (check!)
// arch 6: DIRECT 1st-order shelf with vDSP_biquadm-style LINEAR RAMP of (b0,b1,a1) over block (or interpRate)!
static void run_arch(const float *x, const float *yref, size_t nf, const double *sc_arr,
                     double f0, double gmax, double R, double T,
                     int arch, double tau_p, int det_M, double tau_det, int use_sc_lp1) {
    double fs = 48000.0;
    Bq lp_g, lp_b0, lp_b1, lp_a1;
    bq_lp2(&lp_g, 20.0, 0.653, fs);
    double g_off = 0.1178;
    double G_init = pow(10.0, (gmax + g_off)/20.0);
    lp_g.z1 = (1.0 - lp_g.b0)*G_init; lp_g.z2 = (lp_g.b2 - lp_g.a2)*G_init;

    double K = 2.0 * tan(M_PI * f0 / fs);
    double Kp0 = K / G_init;
    double b0_0 = (1+K)/(1+Kp0), b1_0 = (K-1)/(1+Kp0), a1_0 = (Kp0-1)/(1+Kp0);
    double pb0_0 = Kp0/(1+Kp0);

    bq_lp2(&lp_b0, tau_p, 0.653, fs); // when arch==2 or 3, tau_p is fc_p!
    bq_lp2(&lp_b1, tau_p, 0.653, fs);
    bq_lp2(&lp_a1, tau_p, 0.653, fs);
    if (arch == 3) {
        lp_b0.z1=(1-lp_b0.b0)*b0_0; lp_b0.z2=(lp_b0.b2-lp_b0.a2)*b0_0;
        lp_b1.z1=(1-lp_b1.b0)*b1_0; lp_b1.z2=(lp_b1.b2-lp_b1.a2)*b1_0;
        lp_a1.z1=(1-lp_a1.b0)*a1_0; lp_a1.z2=(lp_a1.b2-lp_a1.a2)*a1_0;
    } else if (arch == 2) {
        lp_b0.z1=(1-lp_b0.b0)*pb0_0; lp_b0.z2=(lp_b0.b2-lp_b0.a2)*pb0_0;
        lp_a1.z1=(1-lp_a1.b0)*a1_0;  lp_a1.z2=(lp_a1.b2-lp_a1.a2)*a1_0;
    }

    double a_p = (tau_p > 0) ? exp(-1.0/(fs*tau_p)) : 0.0;
    double a_det = (tau_det > 0) ? exp(-1.0/(fs*tau_det)) : 0.0;
    double slope = 1.0 - 1.0/R;
    double pwr = 0.0, zL = 0.0, zR = 0.0;
    double cur_pb0 = pb0_0, tgt_pb0 = pb0_0, cur_a1 = a1_0, tgt_a1 = a1_0;
    double cur_b0 = b0_0, cur_b1 = b1_0, tgt_b0 = b0_0, tgt_b1 = b1_0;
    double sig = 0.0, err = 0.0, mx = 0.0;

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
            if (det_M > 1) lvl = blk_lvl;
            else {
                double sc = sc_arr[i];
                pwr = a_det*pwr + (1.0 - a_det)*(sc*sc);
                lvl = 10.0*log10(pwr + 1e-30) - 3.010299956639812;
            }
            double boost = slope * soft_knee(T - lvl, 4.0);
            double cl = gmax - soft_knee(gmax - boost, 2.0);
            double Gt = pow(10.0, (cl + g_off)/20.0);
            double G = step(&lp_g, Gt);
            if (G < 0.2) G = 0.2;

            double xL = x[i*2], xR = x[i*2+1], oL = xL, oR = xR;
            if (arch == 0) {
                if ((i & 511) == 0) { double Kp=K/G; tgt_pb0=Kp/(1+Kp); tgt_a1=(Kp-1)/(1+Kp); }
                cur_pb0 = a_p*cur_pb0 + (1-a_p)*tgt_pb0;
                cur_a1  = a_p*cur_a1  + (1-a_p)*tgt_a1;
                double lpL = cur_pb0*xL + zL; zL = cur_pb0*xL - cur_a1*lpL;
                double lpR = cur_pb0*xR + zR; zR = cur_pb0*xR - cur_a1*lpR;
                oL = xL + (G - 1.0)*lpL; oR = xR + (G - 1.0)*lpR;
            } else if (arch == 1) {
                double Kp=K/G; tgt_pb0=Kp/(1+Kp); tgt_a1=(Kp-1)/(1+Kp);
                cur_pb0 = a_p*cur_pb0 + (1-a_p)*tgt_pb0;
                cur_a1  = a_p*cur_a1  + (1-a_p)*tgt_a1;
                double lpL = cur_pb0*xL + zL; zL = cur_pb0*xL - cur_a1*lpL;
                double lpR = cur_pb0*xR + zR; zR = cur_pb0*xR - cur_a1*lpR;
                oL = xL + (G - 1.0)*lpL; oR = xR + (G - 1.0)*lpR;
            } else if (arch == 2) {
                double Kp=K/G;
                double pb0 = step(&lp_b0, Kp/(1+Kp));
                double a1  = step(&lp_a1, (Kp-1)/(1+Kp));
                double lpL = pb0*xL + zL; zL = pb0*xL - a1*lpL;
                double lpR = pb0*xR + zR; zR = pb0*xR - a1*lpR;
                oL = xL + (G - 1.0)*lpL; oR = xR + (G - 1.0)*lpR;
            } else if (arch == 3) {
                double Kp = K / Gt, d = 1.0 + Kp;
                double b0 = step(&lp_b0, (1+K)/d);
                double b1 = step(&lp_b1, (K-1)/d);
                double a1 = step(&lp_a1, (Kp-1)/d);
                oL = b0*xL + zL; zL = b1*xL - a1*oL;
                oR = b0*xR + zR; zR = b1*xR - a1*oR;
            } else if (arch == 4) {
                if ((i & 511) == 0) { double Kp=K/G, d=1+Kp; tgt_b0=(1+K)/d; tgt_b1=(K-1)/d; tgt_a1=(Kp-1)/d; }
                cur_b0 = a_p*cur_b0 + (1-a_p)*tgt_b0;
                cur_b1 = a_p*cur_b1 + (1-a_p)*tgt_b1;
                cur_a1 = a_p*cur_a1 + (1-a_p)*tgt_a1;
                oL = cur_b0*xL + zL; zL = cur_b1*xL - cur_a1*oL;
                oR = cur_b0*xR + zR; zR = cur_b1*xR - cur_a1*oR;
            } else if (arch == 5) {
                // Parallel LP1 with FIXED pole Kp = K / G_max!
                double lpL = pb0_0*xL + zL; zL = pb0_0*xL - a1_0*lpL;
                double lpR = pb0_0*xR + zR; zR = pb0_0*xR - a1_0*lpR;
                oL = xL + (G - 1.0)*lpL; oR = xR + (G - 1.0)*lpR;
            } else if (arch == 6) {
                // Direct 1st-order shelf with G smoothed, updated per-block with linear ramp over 512 samples!
                if ((i & 511) == 0) {
                    cur_b0 = tgt_b0; cur_b1 = tgt_b1; cur_a1 = tgt_a1;
                    double Kp=K/G, d=1+Kp; tgt_b0=(1+K)/d; tgt_b1=(K-1)/d; tgt_a1=(Kp-1)/d;
                }
                double frac = (double)(i & 511) / 512.0;
                double b0 = cur_b0 + frac*(tgt_b0 - cur_b0);
                double b1 = cur_b1 + frac*(tgt_b1 - cur_b1);
                double a1 = cur_a1 + frac*(tgt_a1 - cur_a1);
                oL = b0*xL + zL; zL = b1*xL - a1*oL;
                oR = b0*xR + zR; zR = b1*xR - a1*oR;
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
    printf("arch=%d tp=%6.3f M=%3d td=%.4f -> SNR=%6.2f dB  max=%.5f\n", arch, tau_p, det_M, tau_det, 10.0*log10(sig/err), mx);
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

    double f0 = 385.2305, gmax = 12.3467, R = 2.5, T = -14.69522;
    Bq sc_lp; bq_lp2(&sc_lp, f0, 0.7071067811865476, 48000.0);
    double *sc_arr = malloc(nf*sizeof(double));
    for (size_t i = 0; i < nf; i++) sc_arr[i] = step(&sc_lp, (double)x[i*2] + (double)x[i*2+1]);

    printf("=== arch 0 (blk-update parallel LP1, sweep tau_p) ===\n");
    for (double tp = 0.01; tp <= 0.08; tp += 0.01) run_arch(x,y,nf,sc_arr, f0,gmax,R,T, 0, tp, 1, 0.0003, 0);
    printf("=== arch 0 with M=64 ===\n");
    for (double tp = 0.01; tp <= 0.05; tp += 0.01) run_arch(x,y,nf,sc_arr, f0,gmax,R,T, 0, tp, 64, 0.0, 0);
    printf("=== arch 1 (sample-update parallel LP1, sweep tau_p) ===\n");
    for (double tp = 0.01; tp <= 0.06; tp += 0.01) run_arch(x,y,nf,sc_arr, f0,gmax,R,T, 1, tp, 1, 0.0003, 0);
    printf("=== arch 2 (2nd-order smooth on pb0,a1) ===\n");
    for (double fc = 5.0; fc <= 25.0; fc += 5.0) run_arch(x,y,nf,sc_arr, f0,gmax,R,T, 2, fc, 1, 0.0003, 0);
    printf("=== arch 3 (direct shelf b0,b1,a1 smoothed at 20Hz!) ===\n");
    run_arch(x,y,nf,sc_arr, f0,gmax,R,T, 3, 20.0, 1, 0.0003, 0);
    run_arch(x,y,nf,sc_arr, f0,gmax,R,T, 3, 20.0, 64, 0.0, 0);
    printf("=== arch 4 (direct shelf blk-update + 1-pole tau_p) ===\n");
    for (double tp = 0.005; tp <= 0.04; tp += 0.005) run_arch(x,y,nf,sc_arr, f0,gmax,R,T, 4, tp, 1, 0.0003, 0);
    printf("=== arch 5 (fixed LP1 pole) & arch 6 (linear ramp) ===\n");
    run_arch(x,y,nf,sc_arr, f0,gmax,R,T, 5, 0.0, 1, 0.0003, 0);
    run_arch(x,y,nf,sc_arr, f0,gmax,R,T, 6, 0.0, 1, 0.0003, 0);
    return 0;
}
