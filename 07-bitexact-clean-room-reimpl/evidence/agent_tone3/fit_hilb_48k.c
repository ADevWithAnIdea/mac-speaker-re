#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Measured exact oracle lag=0..15 for sc = 0.01 * (delta[0] - delta[2]) at full 48 kHz! */
static const double ora[16] = {
    0.000346, 0.004698, 0.002158, 0.007010,
    0.000833, 0.000533, 0.000456, 0.000368,
    0.000315, 0.000256, 0.000218, 0.000179,
    0.000150, 0.000122, 0.000109, 0.000102
};

/* Run N-section 1st-order allpass chain: H(z) = (z^-1 - c) / (1 - c*z^-1) => y[n] = x[n-1] + c*(y[n-1] - x[n])
 * Note: (c + z^-1)/(1 + c*z^-1) has pole at -c; (z^-1 - c)/(1 - c*z^-1) has pole at +c!
 * For positive real poles at +c (low-freq Hilbert allpass): y[n] = -c*x[n] + x[n-1] + c*y[n-1] = x[n-1] + c*(y[n-1] - x[n])!
 */
static void run_ap_chain(const double *x, double *y, int n, const double *c, int ns) {
    double tmp[64];
    for (int i = 0; i < n; i++) y[i] = x[i];
    for (int s = 0; s < ns; s++) {
        double cs = c[s], x1 = 0.0, y1 = 0.0;
        for (int i = 0; i < n; i++) {
            double xi = y[i];
            double yi = x1 + cs * (y1 - xi);
            x1 = xi; y1 = yi;
            tmp[i] = yi;
        }
        for (int i = 0; i < n; i++) y[i] = tmp[i];
    }
}

static double eval_model(const double *ca, int na, const double *cb, int nb, int delay_b, double *out_env) {
    double sc[32] = {0};
    sc[0] = 0.01; sc[2] = -0.01;
    double I[32], Q0[32], Q[32];
    run_ap_chain(sc, I, 16, ca, na);
    run_ap_chain(sc, Q0, 16, cb, nb);
    for (int i = 0; i < 16; i++) Q[i] = (i >= delay_b) ? Q0[i - delay_b] : 0.0;
    double sse = 0.0;
    for (int i = 0; i < 16; i++) {
        double e = 0.5 * hypot(I[i], Q[i]);
        if (out_env) out_env[i] = e;
        double d = (e - ora[i]) / (ora[i] + 1e-4);
        sse += d * d;
    }
    return sqrt(sse / 16.0);
}

/* Simple coordinate-descent / Nelder-Mead polish on N poles in (-1, 1) */
static double fit_poles(int na, int nb, int delay_b, double *ca, double *cb) {
    double step = 0.05;
    double best = eval_model(ca, na, cb, nb, delay_b, NULL);
    for (int it = 0; it < 200; it++) {
        int imp = 0;
        for (int k = 0; k < na; k++) {
            double orig = ca[k];
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                double cand = orig + sgn * step;
                if (cand <= -0.999 || cand >= 0.999) continue;
                ca[k] = cand;
                double v = eval_model(ca, na, cb, nb, delay_b, NULL);
                if (v < best) { best = v; orig = cand; imp = 1; }
                else ca[k] = orig;
            }
        }
        for (int k = 0; k < nb; k++) {
            double orig = cb[k];
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                double cand = orig + sgn * step;
                if (cand <= -0.999 || cand >= 0.999) continue;
                cb[k] = cand;
                double v = eval_model(ca, na, cb, nb, delay_b, NULL);
                if (v < best) { best = v; orig = cand; imp = 1; }
                else cb[k] = orig;
            }
        }
        if (!imp) step *= 0.5;
        if (step < 1e-7) break;
    }
    return best;
}

int main(void) {
    /* Try (na, nb, delay_b) = (2,2,0), (2,2,1), (2,3,0), (3,3,0), (3,3,1), (4,4,0), (1,2,0), (1,1,1)! */
    int configs[][3] = {
        {1,1,0}, {1,1,1}, {2,1,0}, {2,2,0}, {2,2,1}, {3,2,0}, {3,3,0}, {3,3,1}, {4,4,0}
    };
    for (int ci = 0; ci < 9; ci++) {
        int na = configs[ci][0], nb = configs[ci][1], db = configs[ci][2];
        double best_all = 1e9, bca[4]={0}, bcb[4]={0};
        /* Multi-start with geometric poles! */
        for (int trial = 0; trial < 12; trial++) {
            double ca[4]={0}, cb[4]={0};
            double f_lo = 60.0 + trial * 15.0;
            for (int k = 0; k < na; k++) {
                double f = f_lo * pow(18000.0 / f_lo, (2.0*k) / (na + nb));
                double t = tan(M_PI * f / 48000.0);
                ca[k] = (1.0 - t) / (1.0 + t);
            }
            for (int k = 0; k < nb; k++) {
                double f = f_lo * pow(18000.0 / f_lo, (2.0*k + 1.0) / (na + nb));
                double t = tan(M_PI * f / 48000.0);
                cb[k] = (1.0 - t) / (1.0 + t);
            }
            if (trial >= 6) { ca[na-1] = -0.3 * (trial - 5); }
            double v = fit_poles(na, nb, db, ca, cb);
            if (v < best_all) {
                best_all = v;
                for (int k=0;k<na;k++) bca[k]=ca[k];
                for (int k=0;k<nb;k++) bcb[k]=cb[k];
            }
        }
        printf("(%d,%d,d=%d) rel_rms=%.5f | A=[", na, nb, db, best_all);
        for (int k=0;k<na;k++) printf("%+.5f%s", bca[k], k+1<na?",":"");
        printf("] B=[");
        for (int k=0;k<nb;k++) printf("%+.5f%s", bcb[k], k+1<nb?",":"");
        printf("]\n");
        if (best_all < 0.08) {
            double env[16]; eval_model(bca, na, bcb, nb, db, env);
            for (int i = 0; i < 16; i++)
                printf("   lag %2d: fit=%.6f  ora=%.6f  (err=%+.6f)\n", i, env[i], ora[i], env[i]-ora[i]);
        }
    }
    return 0;
}
