#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_bp(Bq *q, double f0, double Q, double fs) {
    double w0 = 2.0 * M_PI * f0 / fs;
    double al = sin(w0) / (2.0 * Q), d = 1.0 + al;
    q->b0 = al/d; q->b1 = 0.0; q->b2 = -al/d;
    q->a1 = -2.0*cos(w0)/d; q->a2 = (1.0 - al)/d;
    q->z1 = q->z2 = 0.0;
}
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

// Test noAR detector models on Tone2 solo Slot 10 (f0=206.55, Q=3.0, g=-2.56, R=2.5, T=-27.77)!
// Models:
//   0: pwr = a*pwr + (1-a)*sc^2, lvl = 10*log10(pwr) + loff
//   1: env = a*env + (1-a)*|sc|, lvl = 20*log10(env) + loff
//   2: INSTANTANEOUS |sc| (tau=0!), lvl = 20*log10(|sc|) + loff, linear G smoothed at 20Hz Q=0.653!
//   3: INSTANTANEOUS sc^2 -> 10*log10(sc^2) + loff -> G smoothed at 20Hz! (same as 2)
//   4: 2-stage: fast peak/RMS (att=0, rel=tau) on |sc|!
//   5: 2-stage: fast peak/RMS (att=tau_a, rel=tau_r) on sc^2!
//   6: Sub-block RMS (sub-block size M = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)!
static double test_noar(const float *x, const float *yref, size_t nf,
                        double f0, double Q, double gmax, double R, double T,
                        int mode, double p1, double p2, double loff, int lin_sm) {
    double fs = 48000.0;
    Bq bp_sc, bp_L, bp_R, lp_g;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    bq_lp2(&lp_g, lin_sm ? 20.0 : 18.5, lin_sm ? 0.653 : 0.7071, fs);
    double g_off = 0.1178;
    double g0 = lin_sm ? pow(10.0, g_off/20.0) : g_off;
    lp_g.z1 = (1.0 - lp_g.b0)*g0; lp_g.z2 = (lp_g.b2 - lp_g.a2)*g0;

    double slope = 1.0 - 1.0/R, max_cut = fabs(gmax);
    double st = 0.0;
    double a1 = (p1 > 0) ? exp(-1.0/(fs*p1)) : 0.0;
    double a2 = (p2 > 0) ? exp(-1.0/(fs*p2)) : 0.0;
    double sig = 0.0, err = 0.0;

    if (mode == 6) {
        size_t M = (size_t)p1;
        for (size_t pos = 0; pos < nf; pos += M) {
            size_t m = (pos + M <= nf) ? M : (nf - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = step(&bp_sc, (double)x[(pos+k)*2] + (double)x[(pos+k)*2+1]);
                acc += sc*sc;
            }
            double lvl = 10.0*log10(acc/(double)m + 1e-30) + loff;
            double cut = slope * soft_knee(lvl - T, 4.0);
            double cl = max_cut - soft_knee(max_cut - cut, 2.0);
            double gt = lin_sm ? pow(10.0, (-cl + g_off)/20.0) : (-cl + g_off);
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double gs = step(&lp_g, gt);
                double gl = lin_sm ? gs : pow(10.0, gs/20.0);
                double xL = x[i*2], xR = x[i*2+1];
                double oL = xL + (gl - 1.0)*step(&bp_L, xL);
                double oR = xR + (gl - 1.0)*step(&bp_R, xR);
                if (i >= 4096) {
                    double rL = yref[i*2], rR = yref[i*2+1];
                    sig += rL*rL + rR*rR;
                    double dL = oL - rL, dR = oR - rR;
                    err += dL*dL + dR*dR;
                }
            }
        }
        return 10.0 * log10(sig / err);
    }

    for (size_t i = 0; i < nf; i++) {
        double xL = x[i*2], xR = x[i*2+1];
        double sc = step(&bp_sc, xL + xR);
        double lvl = -300.0;
        if (mode == 0) {
            st = a1*st + (1.0 - a1)*(sc*sc);
            lvl = 10.0*log10(st + 1e-30) + loff;
        } else if (mode == 1) {
            st = a1*st + (1.0 - a1)*fabs(sc);
            lvl = 20.0*log10(st + 1e-30) + loff;
        } else if (mode == 2) {
            lvl = 20.0*log10(fabs(sc) + 1e-30) + loff;
        } else if (mode == 4) {
            double v = fabs(sc);
            st = (v > st) ? (a1*st + (1.0-a1)*v) : (a2*st + (1.0-a2)*v);
            lvl = 20.0*log10(st + 1e-30) + loff;
        } else if (mode == 5) {
            double v = sc*sc;
            st = (v > st) ? (a1*st + (1.0-a1)*v) : (a2*st + (1.0-a2)*v);
            lvl = 10.0*log10(st + 1e-30) + loff;
        }
        double cut = slope * soft_knee(lvl - T, 4.0);
        double cl = max_cut - soft_knee(max_cut - cut, 2.0);
        double gt = lin_sm ? pow(10.0, (-cl + g_off)/20.0) : (-cl + g_off);
        double gs = step(&lp_g, gt);
        double gl = lin_sm ? gs : pow(10.0, gs/20.0);
        double oL = xL + (gl - 1.0)*step(&bp_L, xL);
        double oR = xR + (gl - 1.0)*step(&bp_R, xR);
        if (i >= 4096) {
            double rL = yref[i*2], rR = yref[i*2+1];
            sig += rL*rL + rR*rR;
            double dL = oL - rL, dR = oR - rR;
            err += dL*dL + dR*dR;
        }
    }
    return 10.0 * log10(sig / err);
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

    double f0=206.5453338623047, Q=3.0, gmax=-2.559999942779541, R=2.5, T=-27.770000457763672;
    printf("Baseline (pwr 0.3ms, dB sm): %.2f dB\n", test_noar(x,y,nf,f0,Q,gmax,R,T, 0, 0.0003, 0, -3.0103, 0));
    printf("Baseline (pwr 0.3ms, lin sm): %.2f dB\n", test_noar(x,y,nf,f0,Q,gmax,R,T, 0, 0.0003, 0, -3.0103, 1));
    printf("\nMode 0 (pwr 1-pole, lin sm):\n");
    double taus[] = {0.0, 0.00005, 0.0001, 0.0003, 0.001, 0.003, 0.005, 0.010, 0.020};
    for (int i=0;i<9;i++)
        printf("  tau=%7.5fs: loff=-3.01 -> %.2f dB | loff=-6.02 -> %.2f dB | loff=0 -> %.2f dB\n",
               taus[i],
               test_noar(x,y,nf,f0,Q,gmax,R,T, 0, taus[i], 0, -3.0103, 1),
               test_noar(x,y,nf,f0,Q,gmax,R,T, 0, taus[i], 0, -6.0206, 1),
               test_noar(x,y,nf,f0,Q,gmax,R,T, 0, taus[i], 0, 0.0, 1));
    printf("\nMode 2 (instantaneous |sc|, lin sm):\n");
    for (double lo = -6.0; lo <= 1.0; lo += 1.0)
        printf("  loff=%+5.1f: %.2f dB\n", lo, test_noar(x,y,nf,f0,Q,gmax,R,T, 2, 0, 0, lo, 1));
    printf("\nMode 4 (asymmetric |sc| peak: att=0, rel=tau, lin sm):\n");
    double rtaus[] = {0.001, 0.003, 0.005, 0.010, 0.020, 0.040};
    for (int i=0;i<6;i++)
        printf("  rel=%6.3fs: loff=-3.01 -> %.2f dB | loff=-6.02 -> %.2f dB\n",
               rtaus[i],
               test_noar(x,y,nf,f0,Q,gmax,R,T, 4, 0.0, rtaus[i], -3.0103, 1),
               test_noar(x,y,nf,f0,Q,gmax,R,T, 4, 0.0, rtaus[i], -6.0206, 1));
    printf("\nMode 6 (sub-block RMS M=1,2,4,8,16,32,64,128,256,512, lin sm):\n");
    int Ms[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512};
    for (int i=0;i<10;i++)
        printf("  M=%3d: loff=-3.01 -> %.2f dB | loff=-1.0 -> %.2f dB\n",
               Ms[i],
               test_noar(x,y,nf,f0,Q,gmax,R,T, 6, Ms[i], 0, -3.0103, 1),
               test_noar(x,y,nf,f0,Q,gmax,R,T, 6, Ms[i], 0, -1.0, 1));
    return 0;
}
