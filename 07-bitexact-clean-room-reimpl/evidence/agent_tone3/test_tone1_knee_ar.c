#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_bp(Bq *q, double f0, double Q, double fs) {
    double w0 = 2.0 * M_PI * f0 / fs, al = sin(w0)/(2.0*Q), d = 1.0 + al;
    q->b0=al/d; q->b1=0; q->b2=-al/d; q->a1=-2*cos(w0)/d; q->a2=(1-al)/d; q->z1=q->z2=0;
}
static void bq_lp2(Bq *q, double fc, double Q, double fs) {
    double K = tan(M_PI*fc/fs), d = 1.0 + K/Q + K*K;
    q->b0=(K*K)/d; q->b1=2*q->b0; q->b2=q->b0;
    q->a1=2*(K*K-1)/d; q->a2=(1-K/Q+K*K)/d; q->z1=q->z2=0;
}
static void bq_hp3(Bq *q1, Bq *q2, double f0, double fs) {
    double K = tan(M_PI*f0/fs), d2 = 1 + K + K*K;
    q1->a1=2*(K*K-1)/d2; q1->a2=(1-K+K*K)/d2;
    q1->b0=((1+q1->a2)-q1->a1)*0.25; q1->b1=-2*q1->b0; q1->b2=q1->b0; q1->z1=q1->z2=0;
    q2->a1=(K-1)/(K+1); q2->a2=0; q2->b0=(1-q2->a1)*0.5; q2->b1=-q2->b0; q2->b2=0; q2->z1=q2->z2=0;
}
static inline double step(Bq *q, double x) {
    double y=q->b0*x+q->z1; q->z1=q->b1*x-q->a1*y+q->z2; q->z2=q->b2*x-q->a2*y; return y;
}
static inline double softplus(double u, double s) {
    if (s <= 0) return u > 0 ? u : 0;
    double z = u / s;
    if (z > 30.0) return u;
    if (z < -30.0) return 0.0;
    return s * log1p(exp(z));
}
static inline double quad_knee(double u, double W) {
    if (W <= 0) return u > 0 ? u : 0;
    double h = 0.5*W; if (u <= -h) return 0; if (u >= h) return u;
    double t = u + h; return (t*t)/(2*W);
}
static inline double hyp_knee(double u, double c) {
    return 0.5 * (u + sqrt(u*u + c*c));
}

int main(void) {
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/02_VirtBass.f32";
    const char *p_ref = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/03_Tone1.f32";
    FILE *fi = fopen(p_in, "rb"), *fr = fopen(p_ref, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y, 1, bytes, fr); fclose(fi); fclose(fr);

    double *xL=malloc(nf*8), *xR=malloc(nf*8), *bL=malloc(nf*8), *bR=malloc(nf*8);
    size_t nblk = (nf + 511)/512; double *rms_blk = malloc(nblk*8);
    double fs = 48000.0;
    Bq hp1L, hp2L, hp1R, hp2R, bp_sc, bp_L, bp_R;
    bq_hp3(&hp1L,&hp2L,90.0,fs); bq_hp3(&hp1R,&hp2R,90.0,fs);
    bq_bp(&bp_sc,574.7650756835938,1.600000023841858,fs);
    bq_bp(&bp_L, 574.7650756835938,1.600000023841858,fs);
    bq_bp(&bp_R, 574.7650756835938,1.600000023841858,fs);
    double sig_all = 0;
    for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
        size_t m = (pos+512<=nf)?512:(nf-pos); double acc=0;
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k;
            xL[i]=step(&hp2L,step(&hp1L,x[i*2])); xR[i]=step(&hp2R,step(&hp1R,x[i*2+1]));
            bL[i]=step(&bp_L,xL[i]); bR[i]=step(&bp_R,xR[i]);
            double sc=step(&bp_sc,xL[i]+xR[i]); acc+=sc*sc;
            if (i>=2048) sig_all += (double)y[i*2]*y[i*2] + (double)y[i*2+1]*y[i*2+1];
        }
        rms_blk[bi]=sqrt(acc/(double)m);
    }

    double dt=512.0/fs, a_att=exp(-dt/0.100), a_rel=exp(-dt/0.200), T=-25.748336791992188;
    // Test: 0=quad(4,1.5), 1=softplus(s1,s2), 2=hyperbolic(c1,c2), 3=quad in lvl domain (both W=4..6), 4=sample-rate AR on held rms!
    printf("=== Knee + AR update comparison on 03_Tone1 (v075) ===\n");
    for (int kmode = 0; kmode <= 4; kmode++) {
      double ps[] = {0.4, 0.5, 0.6, 0.7, 0.8, 1.0};
      int np = (kmode == 0) ? 1 : 6;
      for (int pi=0; pi<np; pi++) {
        double p = ps[pi];
        Bq lp; bq_lp2(&lp, 20.0, 0.654, fs);
        double g_off = 0.1178, g0 = pow(10.0, g_off/20.0);
        lp.z1=(1-lp.b0)*g0; lp.z2=(lp.b2-lp.a2)*g0;
        double env=0, err=0, mx=0;
        double a_att_s = exp(-1.0/(fs*0.100)), a_rel_s = exp(-1.0/(fs*0.200));
        for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
            size_t m=(pos+512<=nf)?512:(nf-pos); double rms=rms_blk[bi];
            if (kmode != 4) env = (rms>env)?(a_att*env+(1-a_att)*rms):(a_rel*env+(1-a_rel)*rms);
            double gt = 1.0;
            if (kmode != 4) {
                double lvl = 20*log10(env+1e-30) - 3.010299956639812;
                double cl = 0;
                if (kmode == 0) {
                    double cut = 0.5*quad_knee(lvl-T, 4.0);
                    cl = 6.0 - quad_knee(6.0-cut, 1.5);
                } else if (kmode == 1) {
                    double cut = 0.5*softplus(lvl-T, p);
                    cl = 6.0 - softplus(6.0-cut, p*0.5);
                } else if (kmode == 2) {
                    double cut = 0.5*hyp_knee(lvl-T, p);
                    cl = 6.0 - hyp_knee(6.0-cut, p*0.5);
                } else if (kmode == 3) {
                    double W = 4.0 + p*4.0;
                    double cut = 0.5*quad_knee(lvl-T, W);
                    cl = 6.0 - quad_knee(6.0-cut, W*0.5);
                }
                gt = pow(10.0, (-cl + g_off)/20.0);
            }
            for (size_t k=0;k<m;k++) {
                if (kmode == 4) {
                    env = (rms>env)?(a_att_s*env+(1-a_att_s)*rms):(a_rel_s*env+(1-a_rel_s)*rms);
                    double lvl = 20*log10(env+1e-30) - 3.010299956639812;
                    double cut = 0.5*softplus(lvl-T, p);
                    double cl = 6.0 - softplus(6.0-cut, p*0.5);
                    gt = pow(10.0, (-cl + g_off)/20.0);
                }
                double gl = step(&lp, gt); size_t i=pos+k;
                if (i>=2048) {
                    double dL=(xL[i]+(gl-1)*bL[i])-y[i*2], dR=(xR[i]+(gl-1)*bR[i])-y[i*2+1];
                    err += dL*dL + dR*dR;
                    if (fabs(dL)>mx) mx=fabs(dL); if (fabs(dR)>mx) mx=fabs(dR);
                }
            }
        }
        printf("  kmode=%d p=%.2f -> SNR = %6.3f dB, max = %.3e\n", kmode, p, 10*log10(sig_all/err), mx);
      }
    }
    return 0;
}
