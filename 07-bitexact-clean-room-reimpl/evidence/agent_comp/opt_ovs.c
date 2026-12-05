
#include "proto_comp2.c"
double eval_b3_loss(float b0, float b1, float b2, float a1, float a2,
                    const float *in2, const float *ref2, size_t n, double f2_hz,
                    uint32_t hp2_b0, uint32_t hp2_a1, uint32_t hp2_a2) {
    const double fs = 48000.0;
    float in_g  = 1.0f;
    float out_g = 1.0f;
    BandDyn bd;
    band_init(&bd, 3, -40.0, 4.0, -40.0, 0.0, 0.0, 1.0, 0, 0, 0, 0, 1, fs);
    bd.n_ovs = 1;
    for (int c = 0; c < 2; c++) bd.ovs_bq[c][0] = (Bq){b0, b1, b2, a1, a2, 0.0f, 0.0f};
    float *b3[2], *r3[2];
    double e2 = 0.0;
    for (int c = 0; c < 2; c++) {
        b3[c] = (float *)malloc(n * sizeof(float));
        r3[c] = (float *)malloc(n * sizeof(float));
        float *tmp = (float *)malloc(n * sizeof(float));
        for (size_t i = 0; i < n; i++) tmp[i] = in2[2*i + c] * in_g;
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq hp2 = make_xover_bq(hp2_b0, -1, hp2_a1, hp2_a2, 1.0f);
        bq_process(&hp1, tmp, tmp, n);
        bq_process(&hp2, tmp, b3[c], n);
        free(tmp);
    }
    band_process_stereo(&bd, b3[0], b3[1], n);
    for (int c = 0; c < 2; c++) {
        Bq hp2 = make_xover_bq(hp2_b0, -1, hp2_a1, hp2_a2, 1.0f);
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq ap0 = make_ap_bq(0xbffb42ee, 0x3f76b1f6);
        bq_process(&hp2, b3[c], r3[c], n);
        bq_process(&hp1, r3[c], r3[c], n);
        bq_process(&ap0, r3[c], r3[c], n);
        for (size_t i = 0; i < n; i++) {
            double d = (double)r3[c][i] * out_g - (double)ref2[2*i + c];
            e2 += d * d;
        }
        free(b3[c]); free(r3[c]);
    }
    free(bd.pk_ring);
    return e2;
}
