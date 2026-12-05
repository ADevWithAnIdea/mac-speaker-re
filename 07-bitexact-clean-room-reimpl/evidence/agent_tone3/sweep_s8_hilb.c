#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

typedef struct {
    int n; double a[6], b[6];
    double xa1[6], ya1[6], xb1[6], yb1[6];
} Hilb;

static void hilb_init_poles(Hilb *h, double f_lo, double f_hi, int n, double fs_h) {
    memset(h, 0, sizeof(*h));
    h->n = n;
    // Log-spaced 1st-order allpass Hilbert poles across [f_lo, f_hi] (2n total poles, alternating A/B)
    double r = pow(f_hi / f_lo, 1.0 / (2*n - 1));
    for (int i = 0; i < n; i++) {
        double fa = f_lo * pow(r, 2*i);
        double fb = f_lo * pow(r, 2*i + 1);
        double ta = tan(M_PI * fa / fs_h), tb = tan(M_PI * fb / fs_h);
        h->a[i] = (1.0 - ta) / (1.0 + ta);
        h->b[i] = (1.0 - tb) / (1.0 + tb);
    }
}
static inline double hilb_step(Hilb *h, double x) {
    double va = x, vb = x;
    for (int i = 0; i < h->n; i++) {
        double ca = h->a[i], ya = h->xa1[i] + ca*(h->ya1[i] - va);
        h->xa1[i] = va; h->ya1[i] = ya; va = ya;
        double cb = h->b[i], yb = h->xb1[i] + cb*(h->yb1[i] - vb);
        h->xb1[i] = vb; h->yb1[i] = yb; vb = yb;
    }
    return 0.5 * (va*va + vb*vb);
}

static void eval_s8(const float *x, const float *y8, size_t nf,
                    double f_lo, int hn, int dec2,
                    int kp_mode, double kp_p1, double kp_p2, int delay_k, double Wlo, double Whi, int dump) {
    double fs = 48000.0, f0 = 385.184, gmax = 12.3467, R = 2.5, T = -14.69517;
    Bq sc8, lpg, lpp1, lpp2;
    bq_lp2(&sc8, f0, 0.7071067811865476, fs);
    bq_lp2(&lpg, 20.0, 0.653, fs);
    bq_lp2(&lpp1, kp_p1, kp_p2, fs);
    bq_lp2(&lpp2, kp_p1, kp_p2, fs);
    double g_off = 0.1178, G0 = pow(10.0, (gmax + g_off)/20.0);
    lpg.z1=(1-lpg.b0)*G0; lpg.z2=(lpg.b2-lpg.a2)*G0;
    double K = 2.0*M_PI*f0/fs, Kp0 = K/G0;
    lpp1.z1=(1-lpp1.b0)*Kp0; lpp1.z2=(lpp1.b2-lpp1.a2)*Kp0;
    lpp2.z1=(1-lpp2.b0)*Kp0; lpp2.z2=(lpp2.b2-lpp2.a2)*Kp0;
    double a1_0 = (Kp0-1)/(1+Kp0);
    if (kp_mode == 3) { // smooth a1 directly
        lpp1.z1=(1-lpp1.b0)*a1_0; lpp1.z2=(lpp1.b2-lpp1.a2)*a1_0;
    }

    Hilb hb; hilb_init_poles(&hb, f_lo, dec2 ? 10000.0 : 20000.0, hn, dec2 ? 24000.0 : 48000.0);
    double zL=0,zR=0,cur_Kp=Kp0,slope=1.0-1.0/R, e2=0;
    double sig=0,err=0,mx=0; size_t mxi=0;

    double *kp_ring = NULL; size_t ridx = 0;
    if (delay_k > 0) {
        kp_ring = malloc(delay_k * sizeof(double));
        for (int k=0;k<delay_k;k++) kp_ring[k] = Kp0;
    }

    for (size_t i=0;i<nf;i++) {
        double xL=x[i*2], xR=x[i*2+1];
        double s = step(&sc8, xL + xR);
        if (!dec2 || (i & 1)) e2 = hilb_step(&hb, s);
        double lvl = 10.0*log10(e2 + 1e-30) - 3.010299956639812;
        double boost = slope * soft_knee(T - lvl, Wlo);
        double cl = gmax - soft_knee(gmax - boost, Whi);
        double G = step(&lpg, pow(10.0, (cl + g_off)/20.0));
        if (G < 0.2) G = 0.2;

        double raw_Kp = K / G;
        double tgt_Kp = raw_Kp;
        if (delay_k > 0) {
            tgt_Kp = kp_ring[ridx];
            kp_ring[ridx] = raw_Kp;
            if (++ridx == (size_t)delay_k) ridx = 0;
        }
        double pb0, a1;
        if (kp_mode == 0) { // blk-update + lp2 on Kp
            if ((i & 511) == 0) cur_Kp = tgt_Kp;
            double Kp = step(&lpp1, cur_Kp);
            if (Kp < 1e-5) Kp = 1e-5;
            pb0 = Kp/(1+Kp); a1 = (Kp-1)/(1+Kp);
        } else if (kp_mode == 1) { // continuous lp2 on Kp (no blk hold)
            double Kp = step(&lpp1, tgt_Kp);
            if (Kp < 1e-5) Kp = 1e-5;
            pb0 = Kp/(1+Kp); a1 = (Kp-1)/(1+Kp);
        } else if (kp_mode == 2) { // cascade TWO lp2 on Kp (4th-order -> delay + overshoot!)
            double Kp = step(&lpp2, step(&lpp1, tgt_Kp));
            if (Kp < 1e-5) Kp = 1e-5;
            pb0 = Kp/(1+Kp); a1 = (Kp-1)/(1+Kp);
        } else if (kp_mode == 3) { // blk-update + lp2 on a1
            if ((i & 511) == 0) cur_Kp = (tgt_Kp-1)/(1+tgt_Kp);
            a1 = step(&lpp1, cur_Kp);
            if (a1 < -0.9999) a1 = -0.9999; if (a1 > 0.99) a1 = 0.99;
            pb0 = 0.5*(1.0 + a1);
        } else { // NO pole lag: Kp = K / G directly!
            double Kp = tgt_Kp;
            pb0 = Kp/(1+Kp); a1 = (Kp-1)/(1+Kp);
        }
        double lpL = pb0*xL+zL; zL=pb0*xL-a1*lpL;
        double lpR = pb0*xR+zR; zR=pb0*xR-a1*lpR;
        double oL = xL + (G - 1.0)*lpL, oR = xR + (G - 1.0)*lpR;
        if (i >= 4096) {
            double rL=y8[i*2], rR=y8[i*2+1];
            sig += rL*rL + rR*rR;
            double dL=oL-rL, dR=oR-rR;
            err += dL*dL + dR*dR;
            if (fabs(dL)>mx) { mx=fabs(dL); mxi=i; }
            if (fabs(dR)>mx) { mx=fabs(dR); mxi=i; }
        }
    }
    if (kp_ring) free(kp_ring);
    printf("flo=%5.2f n=%d dec=%d kpm=%d(%.1f,%.2f) dly=%4d W=(%.1f,%.1f) -> SNR=%6.2f dB max=%.5f (@%zu)\n",
           f_lo, hn, dec2, kp_mode, kp_p1, kp_p2, delay_k, Wlo, Whi, 10*log10(sig/err), mx, mxi);
}

int main(void) {
    const char *p_in = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *p_s8 = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32";
    FILE *fi = fopen(p_in, "rb"), *f8 = fopen(p_s8, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y8 = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y8, 1, bytes, f8);
    fclose(fi); fclose(f8);

    printf("=== 1. kp_mode & delay sweep ===\n");
    eval_s8(x,y8,nf, 13.26, 4, 1, 4, 16.0, 0.653, 0, 4.0, 2.0, 0);
    for (int dly = 0; dly <= 1536; dly += 256)
        eval_s8(x,y8,nf, 13.26, 4, 1, 1, 16.0, 0.653, dly, 4.0, 2.0, 0);
    for (double fc = 10.0; fc <= 24.0; fc += 2.0) {
        eval_s8(x,y8,nf, 13.26, 4, 1, 0, fc, 0.653, 0, 4.0, 2.0, 0);
        eval_s8(x,y8,nf, 13.26, 4, 1, 1, fc, 0.653, 0, 4.0, 2.0, 0);
        eval_s8(x,y8,nf, 13.26, 4, 1, 2, fc, 0.653, 0, 4.0, 2.0, 0);
    }
    eval_s8(x,y8,nf, 13.26, 4, 1, 3, 16.0, 0.653, 0, 4.0, 2.0, 0);
    printf("=== 2. Hilbert f_lo & knee sweep ===\n");
    for (double flo = 8.0; flo <= 24.0; flo += 4.0)
        eval_s8(x,y8,nf, flo, 4, 1, 1, 16.0, 0.653, 512, 4.0, 2.0, 0);
    for (double W = 0.0; W <= 6.0; W += 2.0)
        eval_s8(x,y8,nf, 13.26, 4, 1, 1, 16.0, 0.653, 512, W, W/2, 0);
    return 0;
}
