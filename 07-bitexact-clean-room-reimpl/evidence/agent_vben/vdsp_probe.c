
#include <Accelerate/Accelerate.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

void test_biquadm_f32(const double *coeffs, size_t M, const float *inL, const float *inR,
                      float *outL, float *outR, size_t N, size_t bs) {
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, M, 2);
    for (size_t pos = 0; pos < N; pos += bs) {
        size_t n = (pos + bs <= N) ? bs : (N - pos);
        const float *ins[2] = { inL + pos, inR + pos };
        float *outs[2] = { outL + pos, outR + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, n);
    }
    vDSP_biquadm_DestroySetup(setup);
}

void test_deq22_f32(const float *coeffs5_per_sec, size_t M, const float *in, float *out, size_t N, size_t bs) {
    float *buf_a = (float *)calloc(N + 4, sizeof(float));
    float *buf_b = (float *)calloc(N + 4, sizeof(float));
    memcpy(buf_a + 2, in, N * sizeof(float));
    for (size_t m = 0; m < M; m++) {
        const float *B = coeffs5_per_sec + 5 * m;
        float x_hist[2] = {0, 0};
        float y_hist[2] = {0, 0};
        float *tmp_in = (float *)calloc(bs + 2, sizeof(float));
        float *tmp_out = (float *)calloc(bs + 2, sizeof(float));
        for (size_t pos = 0; pos < N; pos += bs) {
            size_t n = (pos + bs <= N) ? bs : (N - pos);
            tmp_in[0] = x_hist[0]; tmp_in[1] = x_hist[1];
            memcpy(tmp_in + 2, buf_a + 2 + pos, n * sizeof(float));
            tmp_out[0] = y_hist[0]; tmp_out[1] = y_hist[1];
            vDSP_deq22(tmp_in, 1, B, tmp_out, 1, n);
            memcpy(buf_b + 2 + pos, tmp_out + 2, n * sizeof(float));
            x_hist[0] = tmp_in[n]; x_hist[1] = tmp_in[n + 1];
            y_hist[0] = tmp_out[n]; y_hist[1] = tmp_out[n + 1];
        }
        free(tmp_in); free(tmp_out);
        float *t = buf_a; buf_a = buf_b; buf_b = t;
    }
    memcpy(out, buf_a + 2, N * sizeof(float));
    free(buf_a); free(buf_b);
}
