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
static void bq_bp(Bq *q, double f0, double Q, double fs) {
    double K = tan(M_PI * f0 / fs), d = 1.0 + K/Q + K*K;
    q->b0 = (K/Q)/d; q->b1 = 0.0; q->b2 = -q->b0;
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

/* Classic Olli Niemitalo / Regalia-Mitra 2-path allpass IIR Hilbert transformer (4 stages per path, z^-2 sections):
 * H_a(z) = prod (a_k + z^-2)/(1 + a_k*z^-2), H_b(z) = z^-1 * prod (b_k + z^-2)/(1 + b_k*z^-2)
 * Covers ~20 Hz .. 23980 Hz at 48 kHz with <0.5 deg phase error!
 * Wait: also test 1st-order real-pole allpass pairs (20 Hz..20 kHz)!
 */
typedef struct {
    double a[4], b[4];
    double xa1[4], xa2[4], ya1[4], ya2[4];
    double xb1[4], xb2[4], yb1[4], yb2[4];
    double prev_x;
} Hilb;

static void hilb_init(Hilb *h) {
    // Classic Niemitalo 8-pole (4+4) IIR Hilbert coefficients (transition ~15 Hz at 48 kHz)
    double ca[4] = {0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737};
    double cb[4] = {0.4021921162426, 0.8561710882420, 0.9722909545651, 0.9952884791278};
    for (int i=0;i<4;i++){
        h->a[i]=ca[i]*ca[i]; h->b[i]=cb[i]*cb[i];
        h->xa1[i]=h->xa2[i]=h->ya1[i]=h->ya2[i]=0;
        h->xb1[i]=h->xb2[i]=h->yb1[i]=h->yb2[i]=0;
    }
    h->prev_x = 0;
}
static inline double hilb_env2(Hilb *h, double x) {
    double va = x;
    for (int i=0;i<4;i++) {
        double c = h->a[i];
        double y = c*(h->ya2[i] - va) + h->xa2[i];
        h->xa2[i] = h->xa1[i]; h->xa1[i] = va;
        h->ya2[i] = h->ya1[i]; h->ya1[i] = y;
        va = y;
    }
    double vb = h->prev_x; h->prev_x = x;
    for (int i=0;i<4;i++) {
        double c = h->b[i];
        double y = c*(h->yb2[i] - vb) + h->xb2[i];
        h->xb2[i] = h->xb1[i]; h->xb1[i] = vb;
        h->yb2[i] = h->yb1[i]; h->yb1[i] = y;
        vb = y;
    }
    return 0.5 * (va*va + vb*vb);
}

int main(void) {
    const char *p_in = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *p_s8 = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32";
    const char *p_s10= "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s10_ref.f32";
    FILE *fi = fopen(p_in, "rb"), *f8 = fopen(p_s8, "rb"), *f10 = fopen(p_s10, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y8 = malloc(bytes), *y10 = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y8, 1, bytes, f8); fread(y10, 1, bytes, f10);
    fclose(fi); fclose(f8); fclose(f10);

    double fs = 48000.0;

    // 1. Test Hilbert on Slot 10 (type=15, noAR, f0=206.5508, Q=2.4, g=-12, R=3.0, T=-13.918274)
    {
        double f0 = 206.5507965, Q = 2.4000001, gmax = 12.0, R = 3.0, T = -13.9182739;
        Bq sc, bpL, bpR, lp_g;
        bq_bp(&sc, f0, Q, fs); bq_bp(&bpL, f0, Q, fs); bq_bp(&bpR, f0, Q, fs);
        bq_lp2(&lp_g, 20.0, 0.653, fs);
        double g_off = 0.1178, G0 = pow(10.0, g_off/20.0);
        lp_g.z1 = (1-lp_g.b0)*G0; lp_g.z2 = (lp_g.b2-lp_g.a2)*G0;
        Hilb hb; hilb_init(&hb);
        double sig=0, err=0, mx=0, slope = 1.0 - 1.0/R;
        for (size_t i=0;i<nf;i++) {
            double xL=x[i*2], xR=x[i*2+1];
            double s = step(&sc, xL + xR);
            double e2 = hilb_env2(&hb, s);
            double lvl = 10.0*log10(e2 + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl - T, 4.0);
            double cl = gmax - soft_knee(gmax - cut, 1.5);
            double G = step(&lp_g, pow(10.0, (-cl + g_off)/20.0));
            double oL = xL + (G - 1.0)*step(&bpL, xL);
            double oR = xR + (G - 1.0)*step(&bpR, xR);
            if (i >= 4096) {
                double rL=y10[i*2], rR=y10[i*2+1];
                sig += rL*rL + rR*rR;
                double dL=oL-rL, dR=oR-rR;
                err += dL*dL + dR*dR;
                if (fabs(dL)>mx) mx=fabs(dL);
                if (fabs(dR)>mx) mx=fabs(dR);
            }
        }
        printf("Slot 10 (type=15 noAR) with HILBERT envelope: SNR = %.2f dB, max = %.5f\n", 10*log10(sig/err), mx);
    }

    // 2. Test Hilbert on Slot 8 (type=17, noAR) across psm fc = 8..18 Hz and LP1 TDF-II vs DF-I!
    double f0 = 385.184, gmax = 12.3467, R = 2.5, T = -14.69522;
    for (int lp1 = 0; lp1 <= 1; lp1++) {
      for (double fcp = 8.0; fcp <= 20.0; fcp += 4.0) {
        Bq sc, lp_g, lp_p;
        bq_lp2(&sc, f0, 0.7071067811865476, fs);
        bq_lp2(&lp_g, 20.0, 0.653, fs);
        bq_lp2(&lp_p, fcp, 0.653, fs);
        double g_off = 0.1178, G0 = pow(10.0, (gmax + g_off)/20.0);
        lp_g.z1=(1-lp_g.b0)*G0; lp_g.z2=(lp_g.b2-lp_g.a2)*G0;
        double K = 2.0*M_PI*f0/fs, Kp0 = K/G0;
        lp_p.z1=(1-lp_p.b0)*Kp0; lp_p.z2=(lp_p.b2-lp_p.a2)*Kp0;
        Hilb hb; hilb_init(&hb);
        double zL=0,zR=0,xL1=0,xR1=0,yL1=0,yR1=0,cur_Kp=Kp0,slope=1.0-1.0/R;
        double sig=0,err=0,mx=0;
        for (size_t i=0;i<nf;i++) {
            double xL=x[i*2], xR=x[i*2+1];
            double s = step(&sc, xL + xR);
            double e2 = hilb_env2(&hb, s);
            double lvl = 10.0*log10(e2 + 1e-30) - 3.010299956639812;
            double boost = slope * soft_knee(T - lvl, 4.0);
            double cl = gmax - soft_knee(gmax - boost, 2.0);
            double G = step(&lp_g, pow(10.0, (cl + g_off)/20.0));
            if (G < 0.2) G = 0.2;
            if ((i & 511) == 0) cur_Kp = K / G;
            double Kp = step(&lp_p, cur_Kp);
            if (Kp < 1e-5) Kp = 1e-5;
            double pb0 = Kp/(1+Kp), a1 = (Kp-1)/(1+Kp);
            double lpL, lpR;
            if (lp1 == 0) { lpL = pb0*xL+zL; zL=pb0*xL-a1*lpL; lpR = pb0*xR+zR; zR=pb0*xR-a1*lpR; }
            else          { lpL = pb0*(xL+xL1)-a1*yL1; xL1=xL; yL1=lpL; lpR = pb0*(xR+xR1)-a1*yR1; xR1=xR; yR1=lpR; }
            double oL = xL + (G - 1.0)*lpL, oR = xR + (G - 1.0)*lpR;
            if (i >= 4096) {
                double rL=y8[i*2], rR=y8[i*2+1];
                sig += rL*rL + rR*rR;
                double dL=oL-rL, dR=oR-rR;
                err += dL*dL + dR*dR;
                if (fabs(dL)>mx) mx=fabs(dL);
                if (fabs(dR)>mx) mx=fabs(dR);
            }
        }
        printf("Slot 8 (HILBERT) lp1=%d fcp=%4.1f -> SNR = %6.2f dB, max = %.5f\n", lp1, fcp, 10*log10(sig/err), mx);
      }
    }
    return 0;
}
