
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#pragma STDC FP_CONTRACT OFF

void nld3_tanhf(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = 3.8f * tanhf(0.8f * x[i]);
}
void nld3_vvtanhf(const float *x, float *y, int n) {
    float *tmp = (float *)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) tmp[i] = 0.8f * x[i];
    vvtanhf(y, tmp, &n);
    for (int i = 0; i < n; i++) y[i] = 3.8f * y[i];
    free(tmp);
}
void nld3_tanhd(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = (float)(3.8 * tanh(0.8 * (double)x[i]));
}
void nld3_expf(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) {
        float e = expf(1.6f * x[i]);
        y[i] = 3.8f * ((e - 1.0f) / (e + 1.0f));
    }
}
void nld3_expf2(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) {
        float u = 0.8f * x[i];
        float ep = expf(u), em = expf(-u);
        y[i] = 3.8f * ((ep - em) / (ep + em));
    }
}
