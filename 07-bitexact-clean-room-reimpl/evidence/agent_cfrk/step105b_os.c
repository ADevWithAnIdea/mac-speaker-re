
#include <math.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF

static void run_fir(int mode, const float *h, int ntaps, const float *in, float *out, size_t n) {
    float buf[64] = {0};
    double bufd[64] = {0};
    for (size_t i = 0; i < n; i++) {
        float x = in[i];
        if (mode == 0) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            float acc = 0.0f;
            for (int k = 0; k < ntaps; k++) acc = acc + h[k] * buf[k];
            out[i] = acc;
        } else if (mode == 1) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            float acc = 0.0f;
            for (int k = 0; k < ntaps; k++) acc = fmaf(h[k], buf[k], acc);
            out[i] = acc;
        } else if (mode == 2) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            float acc = 0.0f;
            for (int k = ntaps - 1; k >= 0; k--) acc = acc + h[k] * buf[k];
            out[i] = acc;
        } else if (mode == 3) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            float acc = 0.0f;
            for (int k = ntaps - 1; k >= 0; k--) acc = fmaf(h[k], buf[k], acc);
            out[i] = acc;
        } else if (mode == 4) {
            float y = h[0] * x + buf[0];
            for (int k = 0; k < ntaps - 2; k++) buf[k] = h[k + 1] * x + buf[k + 1];
            buf[ntaps - 2] = h[ntaps - 1] * x;
            out[i] = y;
        } else if (mode == 5) {
            float y = fmaf(h[0], x, buf[0]);
            for (int k = 0; k < ntaps - 2; k++) buf[k] = fmaf(h[k + 1], x, buf[k + 1]);
            buf[ntaps - 2] = h[ntaps - 1] * x;
            out[i] = y;
        } else if (mode == 6) {
            memmove(buf + 1, buf, (ntaps - 1)*sizeof(float)); buf[0] = x;
            double acc = 0.0;
            for (int k = 0; k < ntaps; k++) acc += (double)h[k] * (double)buf[k];
            out[i] = (float)acc;
        } else if (mode == 7) {
            double xd = (double)x;
            double y = (double)h[0] * xd + bufd[0];
            for (int k = 0; k < ntaps - 2; k++) bufd[k] = (double)h[k + 1] * xd + bufd[k + 1];
            bufd[ntaps - 2] = (double)h[ntaps - 1] * xd;
            out[i] = (float)y;
        }
    }
}

void test_os1_scalar(int mode, const float *u25, const float *in, float *out, size_t n, float sf, float inv_sf) {
    float h49[49];
    for (int i = 0; i < 49; i++) h49[i] = u25[abs(i - 24)];
    float *up_in = (float*)malloc(2*n*sizeof(float));
    float *up_out = (float*)malloc(2*n*sizeof(float));
    float *dn_out = (float*)malloc(2*n*sizeof(float));
    for (size_t i = 0; i < n; i++) { up_in[2*i] = 2.0f * (in[i] * sf); up_in[2*i+1] = 0.0f; }
    run_fir(mode, h49, 49, up_in, up_out, 2*n);
    run_fir(mode, h49, 49, up_out, dn_out, 2*n);
    for (size_t i = 0; i < n; i++) out[i] = (i < 24) ? 0.0f : (dn_out[2*i] * inv_sf);
    free(up_in); free(up_out); free(dn_out);
}
