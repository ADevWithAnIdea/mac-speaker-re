#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const int NP = 15;
static const double f0s[15]  = {200, 300, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 6000, 8000, 10000, 12000};
static const double dphis[15]= {50.87, 34.65, 16.03, 4.19, 0.57, 3.07, 2.21, 3.44, 3.63, 4.34, 7.92, 16.04, 24.75, 33.45, 32.32};

static const double ora12[16] = {
    0.066928, 1.099154, 0.411184, 0.333363, 0.275699, 0.230065, 0.196269, 0.162883,
    0.142380, 0.114523, 0.099411, 0.080690, 0.066928, 0.056203, 0.048026, 0.042133
};

static double pole_c(double fp, double fs, int mode) {
    if (mode == 0) {
        if (fp > 0.499*fs) fp = 0.499*fs;
        double t = tan(M_PI * fp / fs);
        return (1.0 - t) / (1.0 + t);
    } else if (mode == 1) {
        double t = M_PI * fp / fs;
        return (1.0 - t) / (1.0 + t);
    } else {
        return exp(-2.0 * M_PI * fp / fs);
    }
}

static double ap_phase_c(double w, double c) {
    double cw = cos(w), sw = sin(w);
    return atan2(-sw, cw - c) - atan2(c*sw, 1.0 - c*cw);
}

/* Also test: what if branch A is a BIQUAD (2nd-order allpass with complex OR real poles) and branch B is 1st-order / 2nd-order?
 * And what if there is a 2x-decimation OR full 48kHz? We already know full 48kHz from lag=0..15!
 */
static double eval_joint(const double *ra, int na, const double *rb, int nb, int delay_b, int mode, int verbose) {
    double w = 2.0 * M_PI * 3000.0 / 48000.0;
    double sse_phi = 0.0;
    for (int i = 0; i < NP; i++) {
        double pa = 0.0, pb = -delay_b * w;
        for (int k = 0; k < na; k++) pa += ap_phase_c(w, pole_c(ra[k]*f0s[i], 48000.0, mode));
        for (int k = 0; k < nb; k++) pb += ap_phase_c(w, pole_c(rb[k]*f0s[i], 48000.0, mode));
        double diff = fmod(fabs(pa - pb) * 180.0 / M_PI, 360.0);
        if (diff > 180.0) diff = 360.0 - diff;
        double d = fabs(diff - 90.0) - dphis[i];
        sse_phi += d * d;
    }
    double phi_rms = sqrt(sse_phi / NP);

    /* Impulse response at f0 = 12000 Hz */
    double I[16]={0}, Q0[16]={0}; I[0]=1.0; Q0[0]=1.0;
    for (int s=0;s<na;s++){double c=pole_c(ra[s]*12000.0,48000.0,mode),x1=0,y1=0; for(int i=0;i<16;i++){double xi=I[i],yi=x1+c*(y1-xi);x1=xi;y1=yi;I[i]=yi;}}
    for (int s=0;s<nb;s++){double c=pole_c(rb[s]*12000.0,48000.0,mode),x1=0,y1=0; for(int i=0;i<16;i++){double xi=Q0[i],yi=x1+c*(y1-xi);x1=xi;y1=yi;Q0[i]=yi;}}
    double sse_imp = 0.0;
    for (int i = 0; i < 16; i++) {
        double q = (i >= delay_b) ? Q0[i - delay_b] : 0.0;
        double e = hypot(I[i], q);
        double d = e - ora12[i];
        sse_imp += d * d;
    }
    double imp_rms = sqrt(sse_imp / 16.0);
    if (verbose) {
        printf("  phi_rms=%.2f deg, imp_rms=%.5f\n", phi_rms, imp_rms);
        for (int i = 0; i < 16; i++) {
            double q = (i >= delay_b) ? Q0[i - delay_b] : 0.0;
            printf("    lag %2d: sim=%.6f  ora=%.6f  (I=%+.5f Q=%+.5f)\n", i, hypot(I[i], q), ora12[i], I[i], q);
        }
    }
    return phi_rms + 60.0 * imp_rms;
}

int main(void) {
    int cfgs[][3] = {{1,1,0},{1,1,1},{2,1,0},{2,1,1},{1,2,0},{2,2,0},{2,2,1},{3,2,0},{3,3,0},{3,3,1}};
    for (int ci = 0; ci < 10; ci++) {
        int na = cfgs[ci][0], nb = cfgs[ci][1], db = cfgs[ci][2];
        for (int mode = 0; mode < 3; mode++) {
            double best = 1e9, bra[4]={0}, brb[4]={0};
            for (int tr = 0; tr < 12; tr++) {
                double ra[4], rb[4];
                double r0 = 0.10 + 0.04 * tr, mult = 2.5 + 0.5 * tr;
                for (int k = 0; k < na; k++) ra[k] = r0 * pow(mult, 2*k);
                for (int k = 0; k < nb; k++) rb[k] = r0 * pow(mult, 2*k + 1);
                double step = 0.35;
                double cur = eval_joint(ra, na, rb, nb, db, mode, 0);
                for (int it = 0; it < 250; it++) {
                    int imp = 0;
                    for (int k = 0; k < na; k++) {
                        double o = ra[k];
                        for (int s = -1; s <= 1; s += 2) {
                            ra[k] = o * exp(s * step);
                            double v = eval_joint(ra, na, rb, nb, db, mode, 0);
                            if (v < cur) { cur = v; o = ra[k]; imp = 1; } else ra[k] = o;
                        }
                    }
                    for (int k = 0; k < nb; k++) {
                        double o = rb[k];
                        for (int s = -1; s <= 1; s += 2) {
                            rb[k] = o * exp(s * step);
                            double v = eval_joint(ra, na, rb, nb, db, mode, 0);
                            if (v < cur) { cur = v; o = rb[k]; imp = 1; } else rb[k] = o;
                        }
                    }
                    if (!imp) step *= 0.5;
                    if (step < 1e-6) break;
                }
                if (cur < best) { best = cur; for(int k=0;k<na;k++)bra[k]=ra[k]; for(int k=0;k<nb;k++)brb[k]=rb[k]; }
            }
            printf("(%d+%d d=%d) m=%d: obj=%6.3f | A=[", na, nb, db, mode, best);
            for (int k=0;k<na;k++) printf("%.4f%s", bra[k], k+1<na?",":"");
            printf("] B=[");
            for (int k=0;k<nb;k++) printf("%.4f%s", brb[k], k+1<nb?",":"");
            printf("]\n");
            if (best < 4.5) eval_joint(bra, na, brb, nb, db, mode, 1);
        }
    }
    return 0;
}
