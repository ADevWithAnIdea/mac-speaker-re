#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* 15 measured exact |phi(3000 Hz; f0) - 90 deg| points! */
static const int NP = 15;
static const double f0s[15]  = {200, 300, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 6000, 8000, 10000, 12000};
static const double dphis[15]= {50.87, 34.65, 16.03, 4.19, 0.57, 3.07, 2.21, 3.44, 3.63, 4.34, 7.92, 16.04, 24.75, 33.45, 32.32};

/* Phase of 1st-order allpass H(z) = (z^-1 - c) / (1 - c*z^-1) at angular freq w:
 * H(e^jw) = (e^-jw - c) / (1 - c*e^-jw) = e^-jw * (1 - c*e^jw)/(1 - c*e^-jw)
 * arg H(e^jw) = -w - 2*atan2(c*sin(w), 1 - c*cos(w))
 * Equivalently with c = (1 - t)/(1 + t), t = tan(pi*fp/fs): arg H = -2*atan(tan(w/2) / t)!
 * Wait: check bilinear vs exp(-2*pi*fp/fs) vs unwarped!
 */
static double ap_phase(double w, double fp, double fs, int mode) {
    double c;
    if (mode == 0) { /* bilinear: t = tan(pi*fp/fs), clamp fp < 0.49*fs */
        double fpc = (fp > 0.495*fs) ? 0.495*fs : fp;
        double t = tan(M_PI * fpc / fs);
        c = (1.0 - t) / (1.0 + t);
    } else if (mode == 1) { /* unwarped bilinear: t = pi*fp/fs */
        double t = M_PI * fp / fs;
        c = (1.0 - t) / (1.0 + t);
    } else { /* matched-Z: c = exp(-2*pi*fp/fs) */
        c = exp(-2.0 * M_PI * fp / fs);
    }
    /* arg((z^-1 - c)/(1 - c*z^-1)) at z = e^jw */
    double cw = cos(w), sw = sin(w);
    /* num = (cw - c) - j*sw, den = (1 - c*cw) + j*c*sw */
    double p_num = atan2(-sw, cw - c);
    double p_den = atan2(c*sw, 1.0 - c*cw);
    return p_num - p_den;
}

static double eval_ratios(const double *ra, int na, const double *rb, int nb, int delay_b, int mode, int verbose) {
    double w = 2.0 * M_PI * 3000.0 / 48000.0;
    double sse = 0.0;
    for (int i = 0; i < NP; i++) {
        double pa = 0.0, pb = -delay_b * w;
        for (int k = 0; k < na; k++) pa += ap_phase(w, ra[k] * f0s[i], 48000.0, mode);
        for (int k = 0; k < nb; k++) pb += ap_phase(w, rb[k] * f0s[i], 48000.0, mode);
        double diff = fmod(fabs(pa - pb) * 180.0 / M_PI, 360.0);
        if (diff > 180.0) diff = 360.0 - diff;
        double err90 = fabs(diff - 90.0);
        double d = err90 - dphis[i];
        sse += d * d;
        if (verbose) {
            printf("  f0=%5.0f (fin/f0=%6.3f): sim=%6.2f deg  ora=%6.2f deg  (err=%+6.2f)\n",
                   f0s[i], 3000.0/f0s[i], err90, dphis[i], d);
        }
    }
    return sqrt(sse / NP);
}

/* Also check our measured lag=0..15 impulse response at f0 = 12000 Hz! */
static double eval_imp12k(const double *ra, int na, const double *rb, int nb, int delay_b, int mode) {
    static const double ora12[16] = {
        0.066928, 1.099154, 0.411184, 0.333363, 0.275699, 0.230065, 0.196269, 0.162883,
        0.142380, 0.114523, 0.099411, 0.080690, 0.066928, 0.056203, 0.048026, 0.042133
    };
    double ca[4], cb[4];
    for (int k = 0; k < na; k++) {
        double fp = ra[k] * 12000.0;
        if (mode == 0) { double fpc = (fp>23760)?23760:fp; double t=tan(M_PI*fpc/48000.0); ca[k]=(1-t)/(1+t); }
        else if (mode == 1) { double t=M_PI*fp/48000.0; ca[k]=(1-t)/(1+t); }
        else ca[k] = exp(-2*M_PI*fp/48000.0);
    }
    for (int k = 0; k < nb; k++) {
        double fp = rb[k] * 12000.0;
        if (mode == 0) { double fpc = (fp>23760)?23760:fp; double t=tan(M_PI*fpc/48000.0); cb[k]=(1-t)/(1+t); }
        else if (mode == 1) { double t=M_PI*fp/48000.0; cb[k]=(1-t)/(1+t); }
        else cb[k] = exp(-2*M_PI*fp/48000.0);
    }
    double I[16]={0}, Q0[16]={0}; I[0]=1.0; Q0[0]=1.0;
    for (int s=0;s<na;s++){double c=ca[s],x1=0,y1=0; for(int i=0;i<16;i++){double xi=I[i],yi=x1+c*(y1-xi);x1=xi;y1=yi;I[i]=yi;}}
    for (int s=0;s<nb;s++){double c=cb[s],x1=0,y1=0; for(int i=0;i<16;i++){double xi=Q0[i],yi=x1+c*(y1-xi);x1=xi;y1=yi;Q0[i]=yi;}}
    double sse = 0;
    for (int i = 0; i < 16; i++) {
        double q = (i >= delay_b) ? Q0[i - delay_b] : 0.0;
        double e = hypot(I[i], q);
        double d = e - ora12[i];
        sse += d*d;
    }
    return sqrt(sse / 16.0);
}

int main(void) {
    /* Fit (1,1), (2,1), (2,2), (3,3) with modes 0 (bilinear), 1 (unwarped), 2 (matched-Z), delay_b = 0, 1! */
    int cfgs[][3] = {{1,1,0},{1,1,1},{2,1,0},{2,2,0},{2,2,1},{3,3,0}};
    for (int ci = 0; ci < 6; ci++) {
        int na = cfgs[ci][0], nb = cfgs[ci][1], db = cfgs[ci][2];
        for (int mode = 0; mode < 3; mode++) {
            double best = 1e9, bra[4]={0}, brb[4]={0};
            for (int tr = 0; tr < 8; tr++) {
                double ra[4], rb[4];
                double r0 = 0.1 + 0.05 * tr, mult = 3.0 + 0.8 * tr;
                for (int k = 0; k < na; k++) ra[k] = r0 * pow(mult, 2*k);
                for (int k = 0; k < nb; k++) rb[k] = r0 * pow(mult, 2*k + 1);
                double step = 0.3;
                double cur = eval_ratios(ra, na, rb, nb, db, mode, 0);
                for (int it = 0; it < 200; it++) {
                    int imp = 0;
                    for (int k = 0; k < na; k++) {
                        double o = ra[k];
                        for (int s = -1; s <= 1; s += 2) {
                            ra[k] = o * exp(s * step);
                            double v = eval_ratios(ra, na, rb, nb, db, mode, 0);
                            if (v < cur) { cur = v; o = ra[k]; imp = 1; } else ra[k] = o;
                        }
                    }
                    for (int k = 0; k < nb; k++) {
                        double o = rb[k];
                        for (int s = -1; s <= 1; s += 2) {
                            rb[k] = o * exp(s * step);
                            double v = eval_ratios(ra, na, rb, nb, db, mode, 0);
                            if (v < cur) { cur = v; o = rb[k]; imp = 1; } else rb[k] = o;
                        }
                    }
                    if (!imp) step *= 0.5;
                    if (step < 1e-6) break;
                }
                if (cur < best) { best = cur; for(int k=0;k<na;k++)bra[k]=ra[k]; for(int k=0;k<nb;k++)brb[k]=rb[k]; }
            }
            double imp_e = eval_imp12k(bra, na, brb, nb, db, mode);
            printf("(%d+%d d=%d) m=%d: phi_rms=%5.2f deg  imp12k_rms=%.4f | A=[", na, nb, db, mode, best, imp_e);
            for (int k=0;k<na;k++) printf("%.4f%s", bra[k], k+1<na?",":"");
            printf("] B=[");
            for (int k=0;k<nb;k++) printf("%.4f%s", brb[k], k+1<nb?",":"");
            printf("]\n");
            if (best < 1.5) eval_ratios(bra, na, brb, nb, db, mode, 1);
        }
    }
    return 0;
}
