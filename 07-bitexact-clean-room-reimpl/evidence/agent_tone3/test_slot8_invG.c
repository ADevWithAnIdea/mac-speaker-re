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

static void eval_invG(const float *x, const float *yref, size_t nf,
                      double f0, double gmax, double R, double T,
                      double fc_sm, double Q_sm, int filt_mode, int det_M, double tau_det, double tau_p) {
    // Smooth u = 1/G (or G_inv) through 20Hz Q=0.653 LPF!!
    // filt_mode:
    //   0: direct 1st-order shelf TDF-II with Kp = K*u (every sample!)
    //   1: direct 1st-order shelf DF-I with Kp = K*u (every sample!)
    //   2: parallel LP1(K*u): y = x + (1/u - 1) * LP1(K*u)(x) (every sample!)
    //   3: direct 1st-order shelf TDF-II with (b0,b1,a1) updated per block (512) + tau_p smoother!
    //   4: direct 1st-order shelf TDF-II with Kp = K*u updated per block (512) NO extra smoother!
    //   5: parallel LP1 with u smoothed, b0/a1 updated per block (512) + tau_p smoother!
    double fs = 48000.0;
    Bq sc_lp, lp_u;
    bq_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    bq_lp2(&lp_u, fc_sm, Q_sm, fs);
    double g_off = 0.1178;
    double u_init = pow(10.0, -(gmax + g_off)/20.0);
    lp_u.z1 = (1.0 - lp_u.b0)*u_init; lp_u.z2 = (lp_u.b2 - lp_u.a2)*u_init;

    double K = 2.0 * tan(M_PI * f0 / fs);
    double slope = 1.0 - 1.0/R;
    double a_det = (tau_det > 0) ? exp(-1.0/(fs*tau_det)) : 0.0;
    double a_p = (tau_p > 0) ? exp(-1.0/(fs*tau_p)) : 0.0;

    double *sc_arr = malloc(nf*sizeof(double));
    for (size_t i = 0; i < nf; i++) sc_arr[i] = step(&sc_lp, (double)x[i*2] + (double)x[i*2+1]);

    double pwr = 0.0, zL = 0.0, zR = 0.0, xL1 = 0.0, xR1 = 0.0, yL1 = 0.0, yR1 = 0.0;
    double Kp0 = K * u_init;
    double cur_b0 = (1+K)/(1+Kp0), cur_b1 = (K-1)/(1+Kp0), cur_a1 = (Kp0-1)/(1+Kp0);
    double tgt_b0 = cur_b0, tgt_b1 = cur_b1, tgt_a1 = cur_a1;
    double cur_pb0 = Kp0/(1+Kp0), tgt_pb0 = cur_pb0;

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
            // Smooth u = 1 / G = 10^(-cl / 20)!!
            double ut = pow(10.0, -(cl + g_off)/20.0);
            double u = step(&lp_u, ut);
            if (u < 0.05) u = 0.05;
            double G = 1.0 / u;

            double xL = x[i*2], xR = x[i*2+1], oL = xL, oR = xR;
            double Kp = K * u, d = 1.0 + Kp;
            if (filt_mode == 0) {
                double b0 = (1.0 + K)/d, b1 = (K - 1.0)/d, a1 = (Kp - 1.0)/d;
                oL = b0*xL + zL; zL = b1*xL - a1*oL;
                oR = b0*xR + zR; zR = b1*xR - a1*oR;
            } else if (filt_mode == 1) {
                double b0 = (1.0 + K)/d, b1 = (K - 1.0)/d, a1 = (Kp - 1.0)/d;
                oL = b0*xL + b1*xL1 - a1*yL1; xL1 = xL; yL1 = oL;
                oR = b0*xR + b1*xR1 - a1*yR1; xR1 = xR; yR1 = oR;
            } else if (filt_mode == 2) {
                double b0 = Kp/d, a1 = (Kp - 1.0)/d;
                double lpL = b0*xL + zL; zL = b0*xL - a1*lpL;
                double lpR = b0*xR + zR; zR = b0*xR - a1*lpR;
                oL = xL + (G - 1.0)*lpL; oR = xR + (G - 1.0)*lpR;
            } else if (filt_mode == 3) {
                if ((i & 511) == 0) { tgt_b0=(1+K)/d; tgt_b1=(K-1)/d; tgt_a1=(Kp-1)/d; }
                cur_b0 = a_p*cur_b0 + (1-a_p)*tgt_b0;
                cur_b1 = a_p*cur_b1 + (1-a_p)*tgt_b1;
                cur_a1 = a_p*cur_a1 + (1-a_p)*tgt_a1;
                oL = cur_b0*xL + zL; zL = cur_b1*xL - cur_a1*oL;
                oR = cur_b0*xR + zR; zR = cur_b1*xR - cur_a1*oR;
            } else if (filt_mode == 4) {
                if ((i & 511) == 0) { cur_b0=(1+K)/d; cur_b1=(K-1)/d; cur_a1=(Kp-1)/d; }
                oL = cur_b0*xL + zL; zL = cur_b1*xL - cur_a1*oL;
                oR = cur_b0*xR + zR; zR = cur_b1*xR - cur_a1*oR;
            } else if (filt_mode == 5) {
                if ((i & 511) == 0) { tgt_pb0=Kp/d; tgt_a1=(Kp-1)/d; }
                cur_pb0 = a_p*cur_pb0 + (1-a_p)*tgt_pb0;
                cur_a1  = a_p*cur_a1  + (1-a_p)*tgt_a1;
                double lpL = cur_pb0*xL + zL; zL = cur_pb0*xL - cur_a1*lpL;
                double lpR = cur_pb0*xR + zR; zR = cur_pb0*xR - cur_a1*lpR;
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
    printf("fm=%d M=%3d td=%.4f tp=%.3f fc=%4.1f Q=%.3f -> SNR=%6.2f dB  max=%.5f\n",
           filt_mode, det_M, tau_det, tau_p, fc_sm, Q_sm, 10.0*log10(sig/err), mx);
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
    printf("=== Smooth u = 1/G with fc=20.0, Q=0.653 ===\n");
    for (int fm = 0; fm <= 5; fm++)
        eval_invG(x, y, nf, f0, gmax, R, T, 20.0, 0.653, fm, 1, 0.0003, 0.022);
    printf("=== Best fm with sub-block M=32,64,128 and tau_det ===\n");
    for (int M = 32; M <= 128; M *= 2) {
        eval_invG(x, y, nf, f0, gmax, R, T, 20.0, 0.653, 0, M, 0.0, 0.0);
        eval_invG(x, y, nf, f0, gmax, R, T, 20.0, 0.653, 1, M, 0.0, 0.0);
        eval_invG(x, y, nf, f0, gmax, R, T, 20.0, 0.653, 2, M, 0.0, 0.0);
    }
    for (double td = 0.0005; td <= 0.003; td += 0.0005)
        eval_invG(x, y, nf, f0, gmax, R, T, 20.0, 0.653, 1, 1, td, 0.0);
    return 0;
}
