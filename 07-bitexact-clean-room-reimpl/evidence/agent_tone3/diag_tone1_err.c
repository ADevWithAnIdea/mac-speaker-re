#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    // 2nd-order section (c = 1.0)
    double d2 = 1.0 + K + K*K;
    q1->a1 = 2.0*(K*K - 1.0)/d2; q1->a2 = (1.0 - K + K*K)/d2;
    q1->b0 = ((1.0 + q1->a2) - q1->a1) * 0.25; q1->b1 = -2.0*q1->b0; q1->b2 = q1->b0;
    q1->z1 = q1->z2 = 0.0;
    // 1st-order section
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

static void eval_model(const float *x, const float *yref, size_t nf,
                       int lin_smooth, double fc, double Qs, double k_lo, double k_hi,
                       double lvl_off, double g_off_db, double att_scale, double rel_scale,
                       int env_mode, int verbose) {
    // env_mode: 0=RMS linear AR, 1=power AR, 2=dB AR, 3=sample-rate RMS AR, 4=sample-rate |sc| AR
    double fs = 48000.0;
    Bq hp1L, hp2L, hp1R, hp2R, bp_sc, bp_L, bp_R, lp_g;
    bq_hp3(&hp1L, &hp2L, 90.0, fs);
    bq_hp3(&hp1R, &hp2R, 90.0, fs);
    double f0 = 574.7650756835938, Q = 1.600000023841858, thresh = -25.748336791992188;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    bq_lp2(&lp_g, fc, Qs, fs);
    double g0 = lin_smooth ? pow(10.0, g_off_db/20.0) : g_off_db;
    lp_g.z1 = (1.0 - lp_g.b0) * g0;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * g0;

    size_t bs = 512;
    double dt = (double)bs / fs;
    double a_att = exp(-dt / (0.100 * att_scale));
    double a_rel = exp(-dt / (0.200 * rel_scale));
    double env = 0.0;
    double sig = 0.0, err = 0.0, mx = 0.0;
    size_t mx_idx = 0;

    for (size_t pos = 0; pos < nf; pos += bs) {
        size_t m = (pos + bs <= nf) ? bs : (nf - pos);
        double xL[512], xR[512], sc_buf[512];
        double acc = 0.0;
        for (size_t k = 0; k < m; k++) {
            xL[k] = step(&hp2L, step(&hp1L, (double)x[(pos+k)*2]));
            xR[k] = step(&hp2R, step(&hp1R, (double)x[(pos+k)*2 + 1]));
            double sc = step(&bp_sc, xL[k] + xR[k]);
            sc_buf[k] = sc;
            acc += sc * sc;
        }
        double rms = sqrt(acc / (double)m);
        if (env_mode == 0) {
            env = (rms > env) ? (a_att*env + (1.0-a_att)*rms) : (a_rel*env + (1.0-a_rel)*rms);
        } else if (env_mode == 1) {
            double p = acc / (double)m;
            env = (p > env) ? (a_att*env + (1.0-a_att)*p) : (a_rel*env + (1.0-a_rel)*p);
        }
        double env_lin = (env_mode == 1) ? sqrt(env) : env;
        double lvl_db = 20.0*log10(env_lin + 1e-30) + lvl_off;
        double cut = 0.5 * soft_knee(lvl_db - thresh, k_lo);
        double clamped = 6.0 - soft_knee(6.0 - cut, k_hi);
        double g_target_db = -clamped + g_off_db;
        double g_target = lin_smooth ? pow(10.0, g_target_db/20.0) : g_target_db;

        for (size_t k = 0; k < m; k++) {
            double gs = step(&lp_g, g_target);
            double gl = lin_smooth ? gs : pow(10.0, gs/20.0);
            double oL = xL[k] + (gl - 1.0) * step(&bp_L, xL[k]);
            double oR = xR[k] + (gl - 1.0) * step(&bp_R, xR[k]);
            if (pos + k >= 2048) {
                double rL = yref[(pos+k)*2], rR = yref[(pos+k)*2+1];
                sig += rL*rL + rR*rR;
                double dL = oL - rL, dR = oR - rR;
                err += dL*dL + dR*dR;
                if (fabs(dL) > mx) { mx = fabs(dL); mx_idx = pos+k; }
                if (fabs(dR) > mx) { mx = fabs(dR); mx_idx = pos+k; }
            }
        }
    }
    double snr = 10.0 * log10(sig / err);
    printf("lin=%d fc=%5.2f Qs=%6.4f k=(%4.1f,%4.1f) loff=%+6.3f goff=%+6.4f att=%.3f rel=%.3f em=%d -> SNR=%6.2f dB max=%.3e (@%zu)\n",
           lin_smooth, fc, Qs, k_lo, k_hi, lvl_off, g_off_db, att_scale, rel_scale, env_mode, snr, mx, mx_idx);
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

    // Baseline (current stage08_tone3.c)
    eval_model(x, y, nf, 0, 18.5, 0.7071, 4.0, 2.0, -3.0103, 0.1178, 1.0, 1.0, 0, 0);
    // Linear smoother (fitted fc=20.02, Q=0.6528)
    eval_model(x, y, nf, 1, 20.02, 0.6528, 4.0, 2.0, -3.0103, 0.1178, 1.0, 1.0, 0, 0);
    eval_model(x, y, nf, 1, 20.00, 0.6528, 4.0, 2.0, -3.0103, 0.1178, 1.0, 1.0, 0, 0);
    // Test different att/rel scales & knee widths & lvl_off!
    for (double lo = -3.5; lo <= -2.5; lo += 0.25)
        eval_model(x, y, nf, 1, 20.02, 0.6528, 4.0, 2.0, lo, 0.1178, 1.0, 1.0, 0, 0);
    for (double sc = 0.4; sc <= 1.2; sc += 0.2)
        eval_model(x, y, nf, 1, 20.02, 0.6528, 4.0, 2.0, -3.0103, 0.1178, sc, sc, 0, 0);
    // Test power AR vs RMS AR!
    eval_model(x, y, nf, 1, 20.02, 0.6528, 4.0, 2.0, -3.0103, 0.1178, 1.0, 1.0, 1, 0);
    eval_model(x, y, nf, 1, 20.02, 0.6528, 4.0, 2.0, -3.0103, 0.1178, 0.5, 0.5, 1, 0);
    free(x); free(y);
    return 0;
}
