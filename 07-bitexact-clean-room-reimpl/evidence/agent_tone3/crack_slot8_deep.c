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

// Test LP1 realization (0=TDF-II, 1=DF-I, 2=DF-II, 3=1-pole y=a*y+(1-a)*x)
// x pole smoothing (0=2nd-order fc on pb0,a1; 1=1-pole tau on fp; 2=2nd-order fc on fp; 3=1-pole tau on a1; 4=2nd-order fc on Kp)
// x sidechain LP order (1=LP1, 2=LP2, 4=LP4)
static void eval_s8(const float *x, const float *yref, size_t nf,
                    double f0, double gmax, double R, double T,
                    int lp1_form, int psm_mode, double psm_param, int sc_ord, double fc_g, double Q_g,
                    int det_M, double tau_det, int verbose) {
    double fs = 48000.0;
    Bq sc1, sc2, lp_g, lp_p1, lp_p2;
    if (sc_ord == 1) {
        double K = tan(M_PI*f0/fs);
        sc1.b0 = K/(1+K); sc1.b1 = sc1.b0; sc1.b2 = 0; sc1.a1 = (K-1)/(1+K); sc1.a2 = 0; sc1.z1 = sc1.z2 = 0;
    } else if (sc_ord == 2) {
        bq_lp2(&sc1, f0, 0.7071067811865476, fs);
    } else {
        // LP4
        double c0 = 2*sin(M_PI/8), c1 = 2*sin(3*M_PI/8);
        bq_lp2(&sc1, f0, 1.0/c0, fs);
        bq_lp2(&sc2, f0, 1.0/c1, fs);
    }

    bq_lp2(&lp_g, fc_g, Q_g, fs);
    double g_off = 0.1178;
    double G_init = pow(10.0, (gmax + g_off)/20.0);
    lp_g.z1 = (1.0 - lp_g.b0)*G_init; lp_g.z2 = (lp_g.b2 - lp_g.a2)*G_init;

    double K = 2.0 * tan(M_PI * f0 / fs);
    double Kp0 = K / G_init;
    double pb0_0 = Kp0/(1+Kp0), a1_0 = (Kp0-1)/(1+Kp0);

    if (psm_mode == 0 || psm_mode == 2 || psm_mode == 4) {
        bq_lp2(&lp_p1, psm_param, Q_g, fs);
        bq_lp2(&lp_p2, psm_param, Q_g, fs);
        double v1 = (psm_mode==0) ? pb0_0 : Kp0;
        double v2 = a1_0;
        lp_p1.z1=(1-lp_p1.b0)*v1; lp_p1.z2=(lp_p1.b2-lp_p1.a2)*v1;
        lp_p2.z1=(1-lp_p2.b0)*v2; lp_p2.z2=(lp_p2.b2-lp_p2.a2)*v2;
    }
    double a_p = (psm_param > 0) ? exp(-1.0/(fs*psm_param)) : 0.0;
    double a_det = (tau_det > 0) ? exp(-1.0/(fs*tau_det)) : 0.0;
    double slope = 1.0 - 1.0/R;

    double *sc_arr = malloc(nf*sizeof(double));
    for (size_t i = 0; i < nf; i++) {
        double s = (double)x[i*2] + (double)x[i*2+1];
        s = step(&sc1, s);
        if (sc_ord == 4) s = step(&sc2, s);
        sc_arr[i] = s;
    }

    double pwr = 0.0, zL = 0.0, zR = 0.0, xL1 = 0.0, xR1 = 0.0, yL1 = 0.0, yR1 = 0.0;
    double cur_Kp = Kp0, cur_a1 = a1_0;
    double sig = 0.0, err = 0.0, mx = 0.0; size_t mx_i = 0;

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

            double Kp_tgt = K / G;
            double pb0, a1;
            if (psm_mode == 0) {
                pb0 = step(&lp_p1, Kp_tgt/(1+Kp_tgt));
                a1  = step(&lp_p2, (Kp_tgt-1)/(1+Kp_tgt));
            } else if (psm_mode == 1) {
                cur_Kp = a_p*cur_Kp + (1-a_p)*Kp_tgt;
                pb0 = cur_Kp/(1+cur_Kp); a1 = (cur_Kp-1)/(1+cur_Kp);
            } else if (psm_mode == 2) {
                double Kp = step(&lp_p1, Kp_tgt);
                if (Kp < 1e-5) Kp = 1e-5;
                pb0 = Kp/(1+Kp); a1 = (Kp-1)/(1+Kp);
            } else if (psm_mode == 3) {
                double a1t = (Kp_tgt-1)/(1+Kp_tgt);
                cur_a1 = a_p*cur_a1 + (1-a_p)*a1t;
                a1 = cur_a1; pb0 = 0.5*(1.0 + a1);
            } else {
                // psm_mode == 4: update target once per 512-block, smooth Kp with lp_p1!
                if ((i & 511) == 0) cur_Kp = Kp_tgt;
                double Kp = step(&lp_p1, cur_Kp);
                if (Kp < 1e-5) Kp = 1e-5;
                pb0 = Kp/(1+Kp); a1 = (Kp-1)/(1+Kp);
            }

            double xL = x[i*2], xR = x[i*2+1], lpL, lpR;
            if (lp1_form == 0) {
                lpL = pb0*xL + zL; zL = pb0*xL - a1*lpL;
                lpR = pb0*xR + zR; zR = pb0*xR - a1*lpR;
            } else if (lp1_form == 1) {
                lpL = pb0*(xL + xL1) - a1*yL1; xL1 = xL; yL1 = lpL;
                lpR = pb0*(xR + xR1) - a1*yR1; xR1 = xR; yR1 = lpR;
            } else if (lp1_form == 2) {
                double wL = xL - a1*zL; lpL = pb0*(wL + zL); zL = wL;
                double wR = xR - a1*zR; lpR = pb0*(wR + zR); zR = wR;
            } else {
                // 1-pole leaky: y = -a1*y + (1+a1)*x
                lpL = -a1*yL1 + (1.0+a1)*xL; yL1 = lpL;
                lpR = -a1*yR1 + (1.0+a1)*xR; yR1 = lpR;
            }
            double oL = xL + (G - 1.0)*lpL, oR = xR + (G - 1.0)*lpR;
            if (i >= 4096) {
                double rL = yref[i*2], rR = yref[i*2+1];
                sig += rL*rL + rR*rR;
                double dL = oL - rL, dR = oR - rR;
                err += dL*dL + dR*dR;
                if (fabs(dL) > mx) { mx = fabs(dL); mx_i = i; }
                if (fabs(dR) > mx) { mx = fabs(dR); mx_i = i; }
            }
        }
    }
    free(sc_arr);
    printf("lp1=%d psm=%d(%5.3f) sc=%d M=%2d td=%.4f -> SNR=%6.2f dB max=%.5f (@%zu)\n",
           lp1_form, psm_mode, psm_param, sc_ord, det_M, tau_det, 10.0*log10(sig/err), mx, mx_i);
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
    printf("=== 1. LP1 form (0=TDF2, 1=DF1, 2=DF2, 3=1pole) with psm=0(10Hz) ===\n");
    for (int f = 0; f < 4; f++) eval_s8(x,y,nf, f0,gmax,R,T, f, 0, 10.0, 2, 20.0, 0.653, 1, 0.0003, 0);
    printf("=== 2. Sidechain LP order (1, 2, 4) with DF-I & TDF-II ===\n");
    int scs[3]={1,2,4}; for (int si=0;si<3;si++){int sc=scs[si]; {
        eval_s8(x,y,nf, f0,gmax,R,T, 0, 0, 10.0, sc, 20.0, 0.653, 1, 0.0003, 0);
        eval_s8(x,y,nf, f0,gmax,R,T, 1, 0, 10.0, sc, 20.0, 0.653, 1, 0.0003, 0); }
    }
    printf("=== 3. Pole smoothing mode (0=2nd pb0/a1, 1=1pole Kp, 2=2nd Kp, 3=1pole a1, 4=blk+2nd Kp) ===\n");
    for (double fc = 6.0; fc <= 16.0; fc += 2.0) {
        eval_s8(x,y,nf, f0,gmax,R,T, 1, 0, fc, 2, 20.0, 0.653, 1, 0.0003, 0);
        eval_s8(x,y,nf, f0,gmax,R,T, 1, 2, fc, 2, 20.0, 0.653, 1, 0.0003, 0);
        eval_s8(x,y,nf, f0,gmax,R,T, 1, 4, fc, 2, 20.0, 0.653, 1, 0.0003, 0);
    }
    for (double tp = 0.010; tp <= 0.040; tp += 0.005) {
        eval_s8(x,y,nf, f0,gmax,R,T, 1, 1, tp, 2, 20.0, 0.653, 1, 0.0003, 0);
        eval_s8(x,y,nf, f0,gmax,R,T, 1, 3, tp, 2, 20.0, 0.653, 1, 0.0003, 0);
    }
    return 0;
}
