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
static double soft_knee(double x, double W) {
    if (W <= 0) return x > 0 ? x : 0;
    double h = 0.5*W; if (x <= -h) return 0; if (x >= h) return x;
    double t = x + h; return (t*t)/(2*W);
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
    for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
        size_t m = (pos+512<=nf)?512:(nf-pos); double acc=0;
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k;
            xL[i]=step(&hp2L,step(&hp1L,x[i*2])); xR[i]=step(&hp2R,step(&hp1R,x[i*2+1]));
            bL[i]=step(&bp_L,xL[i]); bR[i]=step(&bp_R,xR[i]);
            double sc=step(&bp_sc,xL[i]+xR[i]); acc+=sc*sc;
        }
        rms_blk[bi]=sqrt(acc/(double)m);
    }

    double thresh = -25.748336791992188;
    // Test AR modes:
    //   0 = linear env (baseline)
    //   1 = dB-domain lvl_ar (block-rate, floor = p_fl)
    //   2 = dB-domain lvl_ar (sample-rate on held blk_db, floor = p_fl)
    //   3 = power-domain pwr_ar (block-rate)
    //   4 = dB-domain gain_ar (smooth cut_db after knee/clamp)
    //   5 = dB-domain lvl_ar with tau scale factor!
    printf("=== Testing AR domain & time constant on 03_Tone1 (v075) ===\n");
    for (int mode = 0; mode <= 4; mode++) {
      double floors[4] = {-80.0, -100.0, -120.0, -160.0};
      int nfl = (mode == 1 || mode == 2) ? 4 : 1;
      for (int fi_ = 0; fi_ < nfl; fi_++) {
        double fl = floors[fi_];
        double dt = (mode == 2) ? (1.0/fs) : (512.0/fs);
        double a_att = exp(-dt/0.100), a_rel = exp(-dt/0.200);
        Bq lp; bq_lp2(&lp, 20.0, 0.654, fs);
        double g_off = 0.1178, g0 = pow(10.0, g_off/20.0);
        lp.z1 = (1-lp.b0)*g0; lp.z2 = (lp.b2-lp.a2)*g0;
        double st = (mode == 1 || mode == 2) ? fl : 0.0;
        double sig=0, err=0, mx=0;
        for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
            size_t m = (pos+512<=nf)?512:(nf-pos);
            double rms = rms_blk[bi];
            double raw_db = 20.0*log10(rms + 1e-30) - 3.010299956639812;
            if (raw_db < fl) raw_db = fl;
            double gt = 1.0;
            if (mode == 0) {
                st = (rms > st) ? (a_att*st + (1-a_att)*rms) : (a_rel*st + (1-a_rel)*rms);
                double lvl = 20*log10(st + 1e-30) - 3.010299956639812;
                double cut = 0.5*soft_knee(lvl - thresh, 4.0);
                double cl = 6.0 - soft_knee(6.0 - cut, 2.0);
                gt = pow(10.0, (-cl + g_off)/20.0);
            } else if (mode == 1) {
                st = (raw_db > st) ? (a_att*st + (1-a_att)*raw_db) : (a_rel*st + (1-a_rel)*raw_db);
                double cut = 0.5*soft_knee(st - thresh, 4.0);
                double cl = 6.0 - soft_knee(6.0 - cut, 2.0);
                gt = pow(10.0, (-cl + g_off)/20.0);
            } else if (mode == 3) {
                double p = rms*rms;
                st = (p > st) ? (a_att*st + (1-a_att)*p) : (a_rel*st + (1-a_rel)*p);
                double lvl = 10*log10(st + 1e-30) - 3.010299956639812;
                double cut = 0.5*soft_knee(lvl - thresh, 4.0);
                double cl = 6.0 - soft_knee(6.0 - cut, 2.0);
                gt = pow(10.0, (-cl + g_off)/20.0);
            } else if (mode == 4) {
                double cut = 0.5*soft_knee(raw_db - thresh, 4.0);
                double cl = 6.0 - soft_knee(6.0 - cut, 2.0);
                st = (cl > st) ? (a_att*st + (1-a_att)*cl) : (a_rel*st + (1-a_rel)*cl);
                gt = pow(10.0, (-st + g_off)/20.0);
            }
            for (size_t k=0;k<m;k++) {
                if (mode == 2) {
                    st = (raw_db > st) ? (a_att*st + (1-a_att)*raw_db) : (a_rel*st + (1-a_rel)*raw_db);
                    double cut = 0.5*soft_knee(st - thresh, 4.0);
                    double cl = 6.0 - soft_knee(6.0 - cut, 2.0);
                    gt = pow(10.0, (-cl + g_off)/20.0);
                }
                double gl = step(&lp, gt);
                size_t idx = pos + k;
                if (idx >= 2048) {
                    double oL=xL[idx]+(gl-1)*bL[idx], oR=xR[idx]+(gl-1)*bR[idx];
                    double rL=y[idx*2], rR=y[idx*2+1], dL=oL-rL, dR=oR-rR;
                    sig+=rL*rL+rR*rR; err+=dL*dL+dR*dR;
                    if(fabs(dL)>mx) mx=fabs(dL); if(fabs(dR)>mx) mx=fabs(dR);
                }
            }
        }
        printf("  mode=%d floor=%6.1f -> SNR = %6.3f dB, max = %.4e\n", mode, fl, 10*log10(sig/err), mx);
      }
    }
    return 0;
}
