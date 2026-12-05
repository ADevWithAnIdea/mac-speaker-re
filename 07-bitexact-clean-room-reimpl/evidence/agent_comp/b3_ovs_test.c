
#include "proto_comp2.c"
void run_b3_custom_ovs(float b0, float b1, float b2, float a1, float a2,
                       const float *in2, float *out2, size_t n) {
    const double fs = 48000.0;
    const double f2 = 7982.1142578125;
    float in_g  = (float)pow(10.0, -10.0 / 20.0);
    float out_g = (float)pow(10.0,  14.5 / 20.0);
    float bg3   = (float)pow(10.0, -1.5 / 20.0);
    double bwc3 = 10000.0 / (20000.0 - f2);
    BandDyn bd;
    band_init(&bd, 3, -28.391326904296875, 2.299999952316284, -17.725563049316406, 0.0, 50.0, bwc3, 0, 0, 0, 0, 1, fs);
    bd.n_ovs = 1;
    for (int c = 0; c < 2; c++) {
        bd.ovs_bq[c][0] = (Bq){b0, b1, b2, a1, a2, 0.0f, 0.0f};
    }
    float *b3[2], *r3[2];
    for (int c = 0; c < 2; c++) {
        b3[c] = (float *)malloc(n * sizeof(float));
        r3[c] = (float *)malloc(n * sizeof(float));
        float *tmp = (float *)malloc(n * sizeof(float));
        for (size_t i = 0; i < n; i++) tmp[i] = in2[2*i + c] * in_g;
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq hp2 = make_xover_bq(0x3eee9a52, -1, 0xbf1f7f6a, 0x3e76d4ed, bg3);
        bq_process(&hp1, tmp, tmp, n);
        bq_process(&hp2, tmp, b3[c], n);
        free(tmp);
    }
    band_process_stereo(&bd, b3[0], b3[1], n);
    for (int c = 0; c < 2; c++) {
        Bq hp2 = make_xover_bq(0x3eee9a52, -1, 0xbf1f7f6a, 0x3e76d4ed, 1.0f);
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq ap0 = make_ap_bq(0xbffb42ee, 0x3f76b1f6);
        bq_process(&hp2, b3[c], r3[c], n);
        bq_process(&hp1, r3[c], r3[c], n);
        bq_process(&ap0, r3[c], r3[c], n);
        for (size_t i = 0; i < n; i++) out2[2*i + c] = r3[c][i] * out_g;
        free(b3[c]); free(r3[c]);
    }
    free(bd.pk_ring);
}
