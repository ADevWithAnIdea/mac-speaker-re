#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* ALL 24 measured exact (f0, f_in, |phi - 90 deg|) points!! */
typedef struct { double f0, fin, dphi; } Pt;
static const Pt pts[] = {
    /* From f_in = 3000 Hz sweep */
    {200,  3000, 50.87}, {300,  3000, 34.65}, {500,  3000, 16.03}, {750,  3000,  4.19},
    {1000, 3000,  0.57}, {1250, 3000,  3.07}, {1500, 3000,  2.21}, {2000, 3000,  3.44},
    {2500, 3000,  3.63}, {3000, 3000,  4.34}, {4000, 3000,  7.92}, {6000, 3000, 16.04},
    {8000, 3000, 24.75}, {10000,3000, 33.45}, {12000,3000, 32.32},
    /* From f_in = 6000, 12000 Hz sweep */
    {1000, 6000, 17.25}, {1000,12000, 50.90},
    {3000, 6000,  5.31}, {3000,12000,  8.08},
    {6000, 6000, 16.00}, {6000,12000, 15.32},
    {12000,6000, 60.00}, {12000,12000,64.10}
};
static const int NP = sizeof(pts)/sizeof(pts[0]);

static double ap1_phase(double w, double c) {
    double cw = cos(w), sw = sin(w);
    return atan2(-sw, cw - c) - atan2(c*sw, 1.0 - c*cw);
}

/* Check pole formulas:
 *  m=0: bilinear c = (1 - tan(pi*fp/fs))/(1 + tan(pi*fp/fs)) (no clamp, wraps!)
 *  m=1: unwarped c = (1 - pi*fp/fs)/(1 + pi*fp/fs)
 *  m=2: matched-Z c = exp(-2*pi*fp/fs)
 *  m=3: bilinear using K0 = tan(pi*f0/fs) => c = (1 - r*K0)/(1 + r*K0)
 *  m=4: 2x-decimated (fs_eff = 24000) bilinear with c = (1 - tan(pi*fp/24000))/(1 + tan)
 *  m=5: 2x-decimated (fs_eff = 24000) unwarped c = (1 - pi*fp/24000)/(1 + pi*fp/24000)
 *  m=6: 1-pole using w0 = 2*pi*f0/fs: c = 1 - r*w0 (forward Euler!)
 */
static double calc_c(double r, double f0, int mode) {
    double fs = (mode == 4 || mode == 5) ? 24000.0 : 48000.0;
    double fp = r * f0;
    if (mode == 0 || mode == 4) {
        if (fp > 0.495*fs) fp = 0.495*fs;
        double t = tan(M_PI * fp / fs);
        return (1.0 - t) / (1.0 + t);
    } else if (mode == 1 || mode == 5) {
        double t = M_PI * fp / fs;
        return (1.0 - t) / (1.0 + t);
    } else if (mode == 2) {
        return exp(-2.0 * M_PI * fp / fs);
    } else if (mode == 3) {
        double t = r * tan(M_PI * f0 / fs);
        return (1.0 - t) / (1.0 + t);
    } else {
        double c = 1.0 - r * (2.0 * M_PI * f0 / fs);
        if (c < -0.99) c = -0.99;
        return c;
    }
}

static double eval(const double *ra, int na, const double *rb, int nb, int db, int mode, int verbose) {
    double fs = (mode == 4 || mode == 5) ? 24000.0 : 48000.0;
    double sse = 0.0;
    for (int i = 0; i < NP; i++) {
        double w = 2.0 * M_PI * pts[i].fin / fs;
        double pa = 0.0, pb = -db * w;
        for (int k = 0; k < na; k++) pa += ap1_phase(w, calc_c(ra[k], pts[i].f0, mode));
        for (int k = 0; k < nb; k++) pb += ap1_phase(w, calc_c(rb[k], pts[i].f0, mode));
        double diff = fmod(fabs(pa - pb) * 180.0 / M_PI, 360.0);
        if (diff > 180.0) diff = 360.0 - diff;
        double err90 = fabs(diff - 90.0);
        double d = err90 - pts[i].dphi;
        sse += d * d;
        if (verbose) printf("  f0=%5.0f fin=%5.0f: sim=%6.2f ora=%6.2f (err=%+6.2f)\n", pts[i].f0, pts[i].fin, err90, pts[i].dphi, d);
    }
    return sqrt(sse / NP);
}

int main(void) {
    int cfgs[][3] = {{1,1,0},{2,1,0},{2,1,1},{2,2,0},{2,2,1},{3,3,0}};
    for (int ci = 0; ci < 6; ci++) {
        int na = cfgs[ci][0], nb = cfgs[ci][1], db = cfgs[ci][2];
        for (int mode = 0; mode < 7; mode++) {
            double best = 1e9, bra[4]={0}, brb[4]={0};
            for (int tr = 0; tr < 6; tr++) {
                double ra[4], rb[4];
                double r0 = 0.15 + 0.08*tr, m = 2.8 + 0.6*tr;
                for (int k=0;k<na;k++) ra[k]=r0*pow(m,2*k);
                for (int k=0;k<nb;k++) rb[k]=r0*pow(m,2*k+1);
                double step = 0.35, cur = eval(ra,na,rb,nb,db,mode,0);
                for (int it=0;it<180;it++){
                    int imp=0;
                    for(int k=0;k<na;k++){double o=ra[k]; for(int s=-1;s<=1;s+=2){ra[k]=o*exp(s*step); double v=eval(ra,na,rb,nb,db,mode,0); if(v<cur){cur=v;o=ra[k];imp=1;} else ra[k]=o;}}
                    for(int k=0;k<nb;k++){double o=rb[k]; for(int s=-1;s<=1;s+=2){rb[k]=o*exp(s*step); double v=eval(ra,na,rb,nb,db,mode,0); if(v<cur){cur=v;o=rb[k];imp=1;} else rb[k]=o;}}
                    if(!imp) step*=0.5; if(step<1e-6) break;
                }
                if(cur<best){best=cur; for(int k=0;k<na;k++)bra[k]=ra[k]; for(int k=0;k<nb;k++)brb[k]=rb[k];}
            }
            if (best < 7.0) {
                printf("(%d+%d d=%d) m=%d: rms=%5.2f deg | A=[", na, nb, db, mode, best);
                for(int k=0;k<na;k++) printf("%.4f%s", bra[k], k+1<na?",":"");
                printf("] B=[");
                for(int k=0;k<nb;k++) printf("%.4f%s", brb[k], k+1<nb?",":"");
                printf("]\n");
                if (best < 2.2) eval(bra,na,brb,nb,db,mode,1);
            }
        }
    }
    return 0;
}
