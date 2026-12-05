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
    size_t nblk = (nf + 511)/512;
    double *rms_blk = malloc(nblk*8), *abs_blk = malloc(nblk*8), *sc_arr = malloc(nf*8);
    double fs = 48000.0;
    Bq hp1L, hp2L, hp1R, hp2R, bp_sc, bp_L, bp_R;
    bq_hp3(&hp1L,&hp2L,90.0,fs); bq_hp3(&hp1R,&hp2R,90.0,fs);
    bq_bp(&bp_sc,574.7650756835938,1.600000023841858,fs);
    bq_bp(&bp_L, 574.7650756835938,1.600000023841858,fs);
    bq_bp(&bp_R, 574.7650756835938,1.600000023841858,fs);

    // 1. First compute ORACLE UPPER BOUND: optimal constant G per 512-block!
    // Since y = x + (G - 1)*BP(x), optimal (G - 1) = sum((y - x)*BP) / sum(BP^2)!
    double sig_all = 0, err_opt = 0, mx_opt = 0;
    double *G_opt = malloc(nblk*8);
    for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
        size_t m = (pos+512<=nf)?512:(nf-pos);
        double acc=0, acc_a=0, num=0, den=0;
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k;
            xL[i]=step(&hp2L,step(&hp1L,x[i*2])); xR[i]=step(&hp2R,step(&hp1R,x[i*2+1]));
            bL[i]=step(&bp_L,xL[i]); bR[i]=step(&bp_R,xR[i]);
            double sc=step(&bp_sc,xL[i]+xR[i]); sc_arr[i]=sc;
            acc+=sc*sc; acc_a+=fabs(sc);
            num += ((double)y[i*2] - xL[i])*bL[i] + ((double)y[i*2+1] - xR[i])*bR[i];
            den += bL[i]*bL[i] + bR[i]*bR[i];
        }
        rms_blk[bi] = sqrt(acc/(double)m);
        abs_blk[bi] = acc_a/(double)m;
        double gm1 = (den > 1e-12) ? (num / den) : 0.0;
        G_opt[bi] = 1.0 + gm1;
        if (pos >= 2048) {
            for (size_t k=0;k<m;k++) {
                size_t i=pos+k;
                double dL = (xL[i] + gm1*bL[i]) - y[i*2];
                double dR = (xR[i] + gm1*bR[i]) - y[i*2+1];
                sig_all += (double)y[i*2]*y[i*2] + (double)y[i*2+1]*y[i*2+1];
                err_opt += dL*dL + dR*dR;
                if (fabs(dL)>mx_opt) mx_opt=fabs(dL);
                if (fabs(dR)>mx_opt) mx_opt=fabs(dR);
            }
        }
    }
    printf("1. Optimal per-block G (tests HP3 + parallel BP audio path): SNR = %.2f dB, max = %.3e\n",
           10*log10(sig_all/err_opt), mx_opt);

    // 2. Sweep tau_att_mult, tau_rel_mult, knee (Wlo, Whi), and sample-rate vs block-rate AR!
    double thresh = -25.748336791992188;
    printf("\n2. Sweep tau_att / tau_rel multipliers (linear env, block-rate RMS):\n");
    for (double sa = 0.7; sa <= 1.35; sa += 0.1) {
        for (double sr = 0.7; sr <= 1.35; sr += 0.1) {
            double dt = 512.0/fs, a_att = exp(-dt/(0.100*sa)), a_rel = exp(-dt/(0.200*sr));
            Bq lp; bq_lp2(&lp, 20.0, 0.654, fs);
            double g_off = 0.1178, g0 = pow(10.0, g_off/20.0);
            lp.z1=(1-lp.b0)*g0; lp.z2=(lp.b2-lp.a2)*g0;
            double env=0, err=0, mx=0;
            for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
                size_t m=(pos+512<=nf)?512:(nf-pos); double rms=rms_blk[bi];
                env = (rms>env)?(a_att*env+(1-a_att)*rms):(a_rel*env+(1-a_rel)*rms);
                double lvl = 20*log10(env+1e-30) - 3.010299956639812;
                double cut = 0.5*soft_knee(lvl-thresh, 4.0);
                double cl = 6.0 - soft_knee(6.0-cut, 1.5);
                double gt = pow(10.0, (-cl + g_off)/20.0);
                for (size_t k=0;k<m;k++) {
                    double gl = step(&lp, gt); size_t i=pos+k;
                    if (i>=2048) {
                        double dL=(xL[i]+(gl-1)*bL[i])-y[i*2], dR=(xR[i]+(gl-1)*bR[i])-y[i*2+1];
                        err += dL*dL + dR*dR;
                        if (fabs(dL)>mx) mx=fabs(dL); if (fabs(dR)>mx) mx=fabs(dR);
                    }
                }
            }
            double snr = 10*log10(sig_all/err);
            if (snr > 57.5 || (fabs(sa-1.0)<0.01 && fabs(sr-1.0)<0.01))
                printf("  sa=%.1f sr=%.1f -> SNR=%.3f dB, max=%.3e\n", sa, sr, snr, mx);
        }
    }

    // 3. Print G_opt(bi) vs G_mine(bi) on worst blocks 1054..1068 and 185..196 and 668..675!
    printf("\n3. Compare G_opt vs G_mine(sa=1,sr=1) on blocks 1054..1068 & 668..675:\n");
    {
        double dt = 512.0/fs, a_att = exp(-dt/0.100), a_rel = exp(-dt/0.200);
        Bq lp; bq_lp2(&lp, 20.0, 0.654, fs);
        double g_off = 0.1178, g0 = pow(10.0, g_off/20.0);
        lp.z1=(1-lp.b0)*g0; lp.z2=(lp.b2-lp.a2)*g0;
        double env=0;
        for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
            size_t m=(pos+512<=nf)?512:(nf-pos); double rms=rms_blk[bi];
            env = (rms>env)?(a_att*env+(1-a_att)*rms):(a_rel*env+(1-a_rel)*rms);
            double lvl = 20*log10(env+1e-30) - 3.010299956639812;
            double cut = 0.5*soft_knee(lvl-thresh, 4.0);
            double cl = 6.0 - soft_knee(6.0-cut, 1.5);
            double gt = pow(10.0, (-cl + g_off)/20.0);
            double gsum = 0;
            for (size_t k=0;k<m;k++) gsum += step(&lp, gt);
            double gmean = gsum / (double)m;
            if ((bi >= 1054 && bi <= 1068) || (bi >= 668 && bi <= 675) || (bi >= 186 && bi <= 196)) {
                printf("  blk %4zu | sc_dB=%+6.2f env_dB=%+6.2f | G_opt=%+7.4f dB  G_mine=%+7.4f dB  diff=%+7.4f dB\n",
                       bi, 20*log10(rms+1e-30)-3.0103, lvl, 20*log10(G_opt[bi]), 20*log10(gmean), 20*log10(gmean/G_opt[bi]));
            }
        }
    }
    return 0;
}
