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
    double h = 0.5 * W;
    if (x <= -h) return 0.0;
    if (x >= h) return x;
    double t = x + h;
    return (t*t)/(2.0*W);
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

    double fs = 48000.0;
    Bq hp1L, hp2L, hp1R, hp2R, bp_sc, bp_L, bp_R, lp_g;
    bq_hp3(&hp1L, &hp2L, 90.0, fs); bq_hp3(&hp1R, &hp2R, 90.0, fs);
    double f0 = 574.7650756835938, Q = 1.600000023841858, thresh = -25.748336791992188;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    bq_lp2(&lp_g, 20.02, 0.6528, fs);
    double g0 = pow(10.0, 0.1178/20.0);
    lp_g.z1 = (1.0 - lp_g.b0) * g0; lp_g.z2 = (lp_g.b2 - lp_g.a2) * g0;

    size_t bs = 512;
    double dt = (double)bs / fs;
    double a_att = exp(-dt / 0.100), a_rel = exp(-dt / 0.200);
    double env = 0.0;

    // Track per-block: rms_db, env_db, G_mine_db, G_ora_db (LS fit of y - x_hp = (G-1)*bp over the block!), block err!
    printf("blk   frame    | rms_dB env_dB  L-T   | g_mine  g_ora   err_dB | blk_max_err\n");
    double tot_err_by_region[4] = {0}; // 0: quiet (L-T < -3), 1: lower knee (-3..+3), 2: linear (+3..+10), 3: upper/clamp (>+10)
    for (size_t pos = 0; pos < nf; pos += bs) {
        size_t m = (pos + bs <= nf) ? bs : (nf - pos);
        double xL[512], xR[512], bL[512], bR[512];
        double acc = 0.0;
        for (size_t k = 0; k < m; k++) {
            xL[k] = step(&hp2L, step(&hp1L, (double)x[(pos+k)*2]));
            xR[k] = step(&hp2R, step(&hp1R, (double)x[(pos+k)*2 + 1]));
            double sc = step(&bp_sc, xL[k] + xR[k]);
            acc += sc * sc;
        }
        double rms = sqrt(acc / (double)m);
        env = (rms > env) ? (a_att*env + (1.0-a_att)*rms) : (a_rel*env + (1.0-a_rel)*rms);
        double rms_db = 20.0*log10(rms + 1e-30) - 3.010299956639812;
        double lvl_db = 20.0*log10(env + 1e-30) - 3.010299956639812;
        double cut = 0.5 * soft_knee(lvl_db - thresh, 4.0);
        double clamped = 6.0 - soft_knee(6.0 - cut, 2.0);
        double g_target = pow(10.0, (-clamped + 0.1178)/20.0);

        double num = 0.0, den = 0.0, g_sum = 0.0, bmx = 0.0, berr = 0.0;
        for (size_t k = 0; k < m; k++) {
            double gl = step(&lp_g, g_target);
            bL[k] = step(&bp_L, xL[k]); bR[k] = step(&bp_R, xR[k]);
            double oL = xL[k] + (gl - 1.0)*bL[k], oR = xR[k] + (gl - 1.0)*bR[k];
            double rL = y[(pos+k)*2], rR = y[(pos+k)*2+1];
            double dL = oL - rL, dR = oR - rR;
            berr += dL*dL + dR*dR;
            if (fabs(dL) > bmx) bmx = fabs(dL);
            if (fabs(dR) > bmx) bmx = fabs(dR);
            num += (rL - xL[k])*bL[k] + (rR - xR[k])*bR[k];
            den += bL[k]*bL[k] + bR[k]*bR[k];
            g_sum += gl;
        }
        if (pos >= 2048) {
            double lt = lvl_db - thresh;
            int reg = (lt < -3.0) ? 0 : (lt < 3.0) ? 1 : (lt < 10.0) ? 2 : 3;
            tot_err_by_region[reg] += berr;
        }
        double g_ora = (den > 1e-12) ? (1.0 + num/den) : 1.0;
        double g_mine = g_sum / m;
        if ((pos >= 90000 && pos <= 105000) || (bmx > 1.2e-3 && pos >= 2048)) {
            printf("%4zu %7zu | %+6.1f %+6.1f %+5.1f | %+7.4f %+7.4f %+7.4f | %.3e\n",
                   pos/bs, pos, rms_db, lvl_db, lvl_db-thresh, 20*log10(g_mine), 20*log10(g_ora),
                   20*log10(g_mine) - 20*log10(g_ora), bmx);
        }
    }
    double te = tot_err_by_region[0]+tot_err_by_region[1]+tot_err_by_region[2]+tot_err_by_region[3];
    printf("\nError energy share by (L-T) region:\n");
    printf("  quiet (<-3 dB)      : %5.1f%%\n", 100*tot_err_by_region[0]/te);
    printf("  low knee (-3..+3 dB): %5.1f%%\n", 100*tot_err_by_region[1]/te);
    printf("  linear (+3..+10 dB) : %5.1f%%\n", 100*tot_err_by_region[2]/te);
    printf("  high/clamp (>+10 dB): %5.1f%%\n", 100*tot_err_by_region[3]/te);
    free(x); free(y);
    return 0;
}
