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
static void bq_hp3(Bq *q1, Bq *q2, double f0, double fs) {
    double K = tan(M_PI * f0 / fs);
    double d2 = 1.0 + K + K*K;
    q1->a1 = 2.0*(K*K - 1.0)/d2; q1->a2 = (1.0 - K + K*K)/d2;
    q1->b0 = ((1.0 + q1->a2) - q1->a1) * 0.25; q1->b1 = -2.0*q1->b0; q1->b2 = q1->b0;
    q1->z1 = q1->z2 = 0.0;
    q2->a1 = (K - 1.0)/(K + 1.0); q2->a2 = 0.0;
    q2->b0 = (1.0 - q2->a1) * 0.5; q2->b1 = -q2->b0; q2->b2 = 0.0;
    q2->z1 = q2->z2 = 0.0;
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
static double softplus(double x, double k) {
    if (k <= 0.0) return x > 0.0 ? x : 0.0;
    double z = x / k;
    if (z > 30.0) return x;
    if (z < -30.0) return 0.0;
    return k * log(1.0 + exp(z));
}

static double eval(const double *xL, const double *xR, const double *bL, const double *bR,
                   const double *rms_blk, const float *yref, size_t nf,
                   double fc, double Qs, int knee_type, double k_lo, double k_hi,
                   double g_off_db, int ar_mode) {
    double fs = 48000.0;
    Bq lp_g; bq_lp2(&lp_g, fc, Qs, fs);
    double g0 = pow(10.0, g_off_db/20.0);
    lp_g.z1 = (1.0 - lp_g.b0)*g0; lp_g.z2 = (lp_g.b2 - lp_g.a2)*g0;

    size_t bs = 512;
    double dt = (double)bs / fs;
    double a_att = (ar_mode==0) ? exp(-dt/0.100) : (ar_mode==1) ? (1.0/(1.0+dt/0.100)) : (1.0 - dt/0.100);
    double a_rel = (ar_mode==0) ? exp(-dt/0.200) : (ar_mode==1) ? (1.0/(1.0+dt/0.200)) : (1.0 - dt/0.200);
    double env = 0.0, thresh = -25.748336791992188;
    double sig = 0.0, err = 0.0;

    for (size_t pos = 0, bi = 0; pos < nf; pos += bs, bi++) {
        size_t m = (pos + bs <= nf) ? bs : (nf - pos);
        double rms = rms_blk[bi];
        env = (rms > env) ? (a_att*env + (1.0-a_att)*rms) : (a_rel*env + (1.0-a_rel)*rms);
        double lvl_db = 20.0*log10(env + 1e-30) - 3.010299956639812;
        double cut, clamped;
        if (knee_type == 0) {
            cut = 0.5 * soft_knee(lvl_db - thresh, k_lo);
            clamped = 6.0 - soft_knee(6.0 - cut, k_hi);
        } else {
            cut = 0.5 * softplus(lvl_db - thresh, k_lo);
            clamped = 6.0 - softplus(6.0 - cut, k_hi);
        }
        double g_target = pow(10.0, (-clamped + g_off_db)/20.0);
        for (size_t k = 0; k < m; k++) {
            double gl = step(&lp_g, g_target);
            size_t idx = pos + k;
            if (idx >= 2048) {
                double oL = xL[idx] + (gl - 1.0)*bL[idx];
                double oR = xR[idx] + (gl - 1.0)*bR[idx];
                double rL = yref[idx*2], rR = yref[idx*2+1];
                sig += rL*rL + rR*rR;
                double dL = oL - rL, dR = oR - rR;
                err += dL*dL + dR*dR;
            }
        }
    }
    return 10.0 * log10(sig / err);
}

int main(void) {
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/02_VirtBass.f32";
    const char *p_ref = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/03_Tone1.f32";
    FILE *fi = fopen(p_in, "rb"), *fr = fopen(p_ref, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y, 1, bytes, fr);
    fclose(fi); fclose(fr);

    // Precompute HP3 + BP_L, BP_R, rms_blk once!
    double *xL = malloc(nf*sizeof(double)), *xR = malloc(nf*sizeof(double));
    double *bL = malloc(nf*sizeof(double)), *bR = malloc(nf*sizeof(double));
    size_t nblk = (nf + 511) / 512;
    double *rms_blk = malloc(nblk*sizeof(double));
    double fs = 48000.0;
    Bq hp1L, hp2L, hp1R, hp2R, bp_sc, bp_L, bp_R;
    bq_hp3(&hp1L, &hp2L, 90.0, fs); bq_hp3(&hp1R, &hp2R, 90.0, fs);
    double f0 = 574.7650756835938, Q = 1.600000023841858;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    for (size_t pos = 0, bi = 0; pos < nf; pos += 512, bi++) {
        size_t m = (pos + 512 <= nf) ? 512 : (nf - pos);
        double acc = 0.0;
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            xL[i] = step(&hp2L, step(&hp1L, (double)x[i*2]));
            xR[i] = step(&hp2R, step(&hp1R, (double)x[i*2+1]));
            bL[i] = step(&bp_L, xL[i]);
            bR[i] = step(&bp_R, xR[i]);
            double sc = step(&bp_sc, xL[i] + xR[i]);
            acc += sc * sc;
        }
        rms_blk[bi] = sqrt(acc / (double)m);
    }

    printf("=== Sweep knee_type, k_lo, k_hi, fc, Qs, ar_mode ===\n");
    double best = 0;
    for (int arm = 0; arm < 3; arm++) {
        double s = eval(xL,xR,bL,bR,rms_blk,y,nf, 20.0, 0.653, 0, 4.0, 2.0, 0.1178, arm);
        printf("  ar_mode=%d (0=exp,1=1/(1+x),2=1-x): SNR=%.3f dB\n", arm, s);
    }
    for (int kt = 0; kt < 2; kt++) {
        double b_s = 0, b_kl = 0, b_kh = 0;
        for (int il = 0; il <= 12; il++)
        for (int ih = 0; ih <= 10; ih++) {
            double kl = kt ? (il * 0.15) : (il * 0.5);
            double kh = kt ? (ih * 0.1)  : (ih * 0.5);
            double s = eval(xL,xR,bL,bR,rms_blk,y,nf, 20.0, 0.653, kt, kl, kh, 0.1178, 0);
            if (s > b_s) { b_s = s; b_kl = kl; b_kh = kh; }
        }
        printf("  knee_type=%d (%s): best SNR=%.3f dB at k_lo=%.2f k_hi=%.2f\n", kt, kt?"softplus":"quad", b_s, b_kl, b_kh);
    }
    // Check g_off_db and fc, Qs around best knee!
    for (double go = 0.04; go <= 0.14; go += 0.02) {
        double s = eval(xL,xR,bL,bR,rms_blk,y,nf, 20.0, 0.653, 0, 3.0, 2.0, go, 0);
        printf("  g_off=%+.3f dB (quad 3.0,2.0): SNR=%.3f dB\n", go, s);
    }
    // Check fc, Qs grid with quad(3.0, 2.0), g_off=0.08:
    for (double fc = 17.0; fc <= 23.0; fc += 1.0)
    for (double Qs = 0.55; Qs <= 0.75; Qs += 0.05) {
        double s = eval(xL,xR,bL,bR,rms_blk,y,nf, fc, Qs, 0, 3.0, 2.0, 0.08, 0);
        if (s > best) { best = s; printf("  NEW BEST: fc=%.1f Qs=%.2f -> SNR=%.3f dB\n", fc, Qs, s); }
    }
    return 0;
}
