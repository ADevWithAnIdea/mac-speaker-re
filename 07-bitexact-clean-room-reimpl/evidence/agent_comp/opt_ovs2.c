
#include "proto_comp2.c"

static void make_bw2_lp(Bq *q, double fc, double fs) {
    double k = tan(M_PI * fc / fs);
    double d = 1.0 + M_SQRT2 * k + k * k;
    float a1 = (float)(2.0 * (k * k - 1.0) / d);
    float a2 = (float)((1.0 - M_SQRT2 * k + k * k) / d);
    float b0 = ((1.0f + a2) + a1) * 0.25f;
    *q = (Bq){b0, 2.0f * b0, b0, a1, a2, 0.0f, 0.0f};
}
static void make_bw2_hp(Bq *q, double fc, double fs) {
    double k = tan(M_PI * fc / fs);
    double d = 1.0 + M_SQRT2 * k + k * k;
    float a1 = (float)(2.0 * (k * k - 1.0) / d);
    float a2 = (float)((1.0 - M_SQRT2 * k + k * k) / d);
    float b0 = (float)(1.0 / d);
    *q = (Bq){b0, -2.0f * b0, b0, a1, a2, 0.0f, 0.0f};
}
static void make_ap2(Bq *q, double fc, double fs) {
    double k = tan(M_PI * fc / fs);
    double d = 1.0 + M_SQRT2 * k + k * k;
    float a1 = (float)(2.0 * (k * k - 1.0) / d);
    float a2 = (float)((1.0 - M_SQRT2 * k + k * k) / d);
    *q = (Bq){a2, a1, 1.0f, a1, a2, 0.0f, 0.0f};
}

double eval_band_loss(int band_idx, double f0, double f1, double f2,
                      float b0, float b1, float b2, float a1, float a2,
                      const float *in2, const float *ref2, size_t n) {
    const double fs = 48000.0;
    BandDyn bd;
    band_init(&bd, band_idx, -40.0, 4.0, -40.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 1, fs);
    bd.n_ovs = 1;
    for (int c = 0; c < 2; c++) bd.ovs_bq[c][0] = (Bq){b0, b1, b2, a1, a2, 0.0f, 0.0f};
    float *bk[2], *rk[2];
    double e2 = 0.0;
    for (int c = 0; c < 2; c++) {
        bk[c] = (float *)malloc(n * sizeof(float));
        rk[c] = (float *)malloc(n * sizeof(float));
        float *tmp = (float *)malloc(n * sizeof(float));
        for (size_t i = 0; i < n; i++) tmp[i] = in2[2*i + c];
        Bq q1, q2;
        if (band_idx == 0) {
            make_bw2_lp(&q1, f1, fs); make_bw2_lp(&q2, f0, fs);
        } else {
            make_bw2_hp(&q1, f1, fs); make_bw2_hp(&q2, f2, fs);
        }
        bq_process(&q1, tmp, tmp, n);
        bq_process(&q2, tmp, bk[c], n);
        free(tmp);
    }
    band_process_stereo(&bd, bk[0], bk[1], n);
    for (int c = 0; c < 2; c++) {
        Bq q1, q2, ap;
        if (band_idx == 0) {
            make_bw2_lp(&q2, f0, fs); make_bw2_lp(&q1, f1, fs); make_ap2(&ap, f2, fs);
        } else {
            make_bw2_hp(&q2, f2, fs); make_bw2_hp(&q1, f1, fs); make_ap2(&ap, f0, fs);
        }
        bq_process(&q2, bk[c], rk[c], n);
        bq_process(&q1, rk[c], rk[c], n);
        bq_process(&ap, rk[c], rk[c], n);
        for (size_t i = 0; i < n; i++) {
            double d = (double)rk[c][i] - (double)ref2[2*i + c];
            e2 += d * d;
        }
        free(bk[c]); free(rk[c]);
    }
    free(bd.pk_ring);
    return e2;
}
