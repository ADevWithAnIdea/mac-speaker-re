
#include "proto_comp2.c"
void run_4band_mask(int band_mask, int use_bwc, int use_ovs, int use_sat,
                    const float *in2, float *out2, size_t n) {
    const double fs = 48000.0;
    const double f0 = 200.00006103515625;
    const double f1 = 1102.7935791015625;
    const double f2 = 7982.1142578125;
    float in_g  = (float)pow(10.0, -10.0 / 20.0);
    float out_g = (float)pow(10.0,  14.5 / 20.0);
    float bg[4] = {
        (float)pow(10.0,  0.0 / 20.0),
        (float)pow(10.0, -0.5 / 20.0),
        (float)pow(10.0, -0.20000000298023224 / 20.0),
        (float)pow(10.0, -1.5 / 20.0),
    };
    double bwc[4] = {
        use_bwc ? (100.0 / f0) : 1.0,
        use_bwc ? (900.0 / (f1 - f0)) : 1.0,
        use_bwc ? (9000.0 / (f2 - f1)) : 1.0,
        use_bwc ? (10000.0 / (20000.0 - f2)) : 1.0,
    };
    BandDyn bd[4];
    band_init(&bd[0], 0, -34.837528228759766, 4.5,               -20.546785354614258, 2.200002670288086,  50.0, bwc[0], use_ovs, 0.0, f0,  use_sat, 1, fs);
    band_init(&bd[1], 1, -24.99478530883789,  4.699999809265137, -20.54106330871582,  2.049999237060547,  50.0, bwc[1], use_ovs, f0,  f1,  use_sat, 1, fs);
    band_init(&bd[2], 2, -19.35447883605957,  3.299999952316284, -19.826005935668945, 0.6999993324279785, 50.0, bwc[2], use_ovs, f1,  f2,  use_sat, 1, fs);
    band_init(&bd[3], 3, -28.391326904296875, 2.299999952316284, -17.725563049316406, 0.0,                50.0, bwc[3], use_ovs, f2,  0.0, use_sat, 1, fs);

    float *x[2], *lo[2], *hi[2], *b[4][2], *r[4][2], *s01[2], *s23[2];
    for (int c = 0; c < 2; c++) {
        x[c] = (float *)malloc(n * sizeof(float));
        lo[c] = (float *)malloc(n * sizeof(float));
        hi[c] = (float *)malloc(n * sizeof(float));
        s01[c] = (float *)malloc(n * sizeof(float));
        s23[c] = (float *)malloc(n * sizeof(float));
        for (int k = 0; k < 4; k++) {
            b[k][c] = (float *)malloc(n * sizeof(float));
            r[k][c] = (float *)malloc(n * sizeof(float));
        }
        for (size_t i = 0; i < n; i++) x[c][i] = in2[2*i + c] * in_g;
    }
    for (int c = 0; c < 2; c++) {
        Bq lp1 = make_xover_bq(0x3b9aad80, +1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq lp0 = make_xover_bq(0x39306800, +1, 0xbffb42ee, 0x3f76b1f6, bg[0]);
        Bq hp0 = make_xover_bq(0x3f7b4df3, -1, 0xbffb42ee, 0x3f76b1f6, bg[1]);
        Bq lp2 = make_xover_bq(0x3e1e35d2, +1, 0xbf1f7f6a, 0x3e76d4ed, bg[2]);
        Bq hp2 = make_xover_bq(0x3eee9a52, -1, 0xbf1f7f6a, 0x3e76d4ed, bg[3]);
        bq_process(&lp1, x[c], lo[c], n);
        bq_process(&hp1, x[c], hi[c], n);
        bq_process(&lp0, lo[c], b[0][c], n);
        bq_process(&hp0, lo[c], b[1][c], n);
        bq_process(&lp2, hi[c], b[2][c], n);
        bq_process(&hp2, hi[c], b[3][c], n);
    }
    for (int k = 0; k < 4; k++) {
        if (band_mask & (1 << k)) {
            band_process_stereo(&bd[k], b[k][0], b[k][1], n);
        } else {
            memset(b[k][0], 0, n * sizeof(float));
            memset(b[k][1], 0, n * sizeof(float));
        }
    }
    for (int c = 0; c < 2; c++) {
        Bq lp0 = make_xover_bq(0x39306800, +1, 0xbffb42ee, 0x3f76b1f6, 1.0f);
        Bq hp0 = make_xover_bq(0x3f7b4df3, -1, 0xbffb42ee, 0x3f76b1f6, 1.0f);
        Bq lp2 = make_xover_bq(0x3e1e35d2, +1, 0xbf1f7f6a, 0x3e76d4ed, 1.0f);
        Bq hp2 = make_xover_bq(0x3eee9a52, -1, 0xbf1f7f6a, 0x3e76d4ed, 1.0f);
        Bq lp1 = make_xover_bq(0x3b9aad80, +1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq ap0 = make_ap_bq(0xbffb42ee, 0x3f76b1f6);
        Bq ap2 = make_ap_bq(0xbf1f7f6a, 0x3e76d4ed);
        bq_process(&lp0, b[0][c], r[0][c], n);
        bq_process(&hp0, b[1][c], r[1][c], n);
        bq_process(&lp2, b[2][c], r[2][c], n);
        bq_process(&hp2, b[3][c], r[3][c], n);
        for (size_t i = 0; i < n; i++) {
            s01[c][i] = r[0][c][i] + r[1][c][i];
            s23[c][i] = r[2][c][i] + r[3][c][i];
        }
        bq_process(&lp1, s01[c], s01[c], n);
        bq_process(&ap2, s01[c], s01[c], n);
        bq_process(&hp1, s23[c], s23[c], n);
        bq_process(&ap0, s23[c], s23[c], n);
        for (size_t i = 0; i < n; i++) out2[2*i + c] = (s01[c][i] + s23[c][i]) * out_g;
    }
    for (int k = 0; k < 4; k++) free(bd[k].pk_ring);
    for (int c = 0; c < 2; c++) {
        free(x[c]); free(lo[c]); free(hi[c]); free(s01[c]); free(s23[c]);
        for (int k = 0; k < 4; k++) { free(b[k][c]); free(r[k][c]); }
    }
}
