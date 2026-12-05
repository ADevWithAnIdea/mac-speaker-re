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

int main(void) {
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *p_ref = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32";
    FILE *fi = fopen(p_in, "rb"), *fr = fopen(p_ref, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y, 1, bytes, fr);
    fclose(fi); fclose(fr);

    double fs = 48000.0, f0 = 385.184, gmax = 12.3467, R = 2.5, T = -14.69522;
    Bq sc1, lp_g, lp_p;
    bq_lp2(&sc1, f0, 0.7071067811865476, fs);
    bq_lp2(&lp_g, 20.0, 0.653, fs);
    bq_lp2(&lp_p, 14.0, 0.653, fs);
    double g_off = 0.1178, G_init = pow(10.0, (gmax + g_off)/20.0);
    lp_g.z1 = (1.0 - lp_g.b0)*G_init; lp_g.z2 = (lp_g.b2 - lp_g.a2)*G_init;
    double K = 2.0 * tan(M_PI * f0 / fs), Kp0 = K / G_init;
    lp_p.z1 = (1.0 - lp_p.b0)*Kp0; lp_p.z2 = (lp_p.b2 - lp_p.a2)*Kp0;

    double a_det = exp(-1.0/(fs*0.0003)), pwr = 0.0, cur_Kp = Kp0;
    double xL1=0, xR1=0, yL1=0, yR1=0, slope = 1.0 - 1.0/R;

    // Track per-block stats around worst errors
    size_t nblk = nf / 512;
    double *berr = calloc(nblk, sizeof(double));
    double *bmx  = calloc(nblk, sizeof(double));
    double *bxr  = calloc(nblk, sizeof(double));
    double *bor  = calloc(nblk, sizeof(double));
    double *bmr  = calloc(nblk, sizeof(double));
    double *bG   = calloc(nblk, sizeof(double));
    double *bKp  = calloc(nblk, sizeof(double));
    double *blvl = calloc(nblk, sizeof(double));

    for (size_t i = 0; i < nf; i++) {
        double xL = x[i*2], xR = x[i*2+1];
        double sc = step(&sc1, xL + xR);
        pwr = a_det*pwr + (1.0 - a_det)*(sc*sc);
        double lvl = 10.0*log10(pwr + 1e-30) - 3.010299956639812;
        double boost = slope * soft_knee(T - lvl, 4.0);
        double cl = gmax - soft_knee(gmax - boost, 2.0);
        double Gt = pow(10.0, (cl + g_off)/20.0);
        double G = step(&lp_g, Gt);
        if ((i & 511) == 0) cur_Kp = K / G;
        double Kp = step(&lp_p, cur_Kp);
        double pb0 = Kp/(1+Kp), a1 = (Kp-1)/(1+Kp);
        double lpL = pb0*(xL + xL1) - a1*yL1; xL1 = xL; yL1 = lpL;
        double lpR = pb0*(xR + xR1) - a1*yR1; xR1 = xR; yR1 = lpR;
        double oL = xL + (G - 1.0)*lpL, oR = xR + (G - 1.0)*lpR;

        size_t bi = i / 512;
        if (bi < nblk) {
            double rL = y[i*2], rR = y[i*2+1];
            double dL = oL - rL, dR = oR - rR;
            berr[bi] += dL*dL + dR*dR;
            if (fabs(dL) > bmx[bi]) bmx[bi] = fabs(dL);
            if (fabs(dR) > bmx[bi]) bmx[bi] = fabs(dR);
            bxr[bi] += xL*xL + xR*xR;
            bor[bi] += rL*rL + rR*rR;
            bmr[bi] += oL*oL + oR*oR;
            bG[bi] += G; bKp[bi] += Kp; blvl[bi] += sc*sc;
        }
    }

    // Print chronological window around frame 147709 (bi=288) and 227077 (bi=443) and 96311 (bi=188)
    size_t centers[] = {188, 288, 443};
    for (int ci = 0; ci < 3; ci++) {
        size_t c = centers[ci];
        printf("\n=== Window around block %zu (frame %zu) ===\n", c, c*512);
        printf("blk   frame | x_rms  ora_rms mine_rms | sc_dB  | G_dB   fp_Hz | g_ora  g_mine diff  | err_rms max_err\n");
        for (size_t bi = c - 5; bi <= c + 8; bi++) {
            double xr = sqrt(bxr[bi]/1024), or_ = sqrt(bor[bi]/1024), mr = sqrt(bmr[bi]/1024);
            double er = sqrt(berr[bi]/1024);
            double scdb = 10*log10(blvl[bi]/512 + 1e-30) - 3.0103;
            double gdb = 20*log10(bG[bi]/512);
            double fp = atan(bKp[bi]/512)*fs/M_PI;
            double go = 20*log10((or_+1e-12)/(xr+1e-12)), gm = 20*log10((mr+1e-12)/(xr+1e-12));
            printf("%4zu %6zu | %.4f  %.4f   %.4f | %+6.1f | %+5.2f %6.1f | %+6.2f %+6.2f %+5.2f | %.5f %.5f\n",
                   bi, bi*512, xr, or_, mr, scdb, gdb, fp, go, gm, gm-go, er, bmx[bi]);
        }
    }
    return 0;
}
