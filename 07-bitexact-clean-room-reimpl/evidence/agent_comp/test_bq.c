
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

void run_deq22(const float *F, const float *x, float *y, size_t n, size_t bs) {
    // vDSP_deq22 requires 2-sample prefix on input and output!
    float xb[2050], yb[2050];
    float x_m2 = 0, x_m1 = 0, y_m2 = 0, y_m1 = 0;
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        xb[0] = x_m2; xb[1] = x_m1;
        yb[0] = y_m2; yb[1] = y_m1;
        for (size_t i = 0; i < m; i++) xb[i + 2] = x[pos + i];
        vDSP_deq22(xb, 1, F, yb, 1, m);
        for (size_t i = 0; i < m; i++) y[pos + i] = yb[i + 2];
        x_m2 = xb[m]; x_m1 = xb[m + 1];
        y_m2 = yb[m]; y_m1 = yb[m + 1];
    }
}

void run_tdf2_nofma(float b0, float b1, float b2, float a1, float a2, const float *x, float *y, size_t n) {
    #pragma STDC FP_CONTRACT OFF
    float z1 = 0.0f, z2 = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i];
        float yi = b0 * xi + z1;
        z1 = b1 * xi - a1 * yi + z2;
        z2 = b2 * xi - a2 * yi;
        y[i] = yi;
    }
}

void run_tdf2_fma(float b0, float b1, float b2, float a1, float a2, const float *x, float *y, size_t n) {
    #pragma STDC FP_CONTRACT OFF
    float z1 = 0.0f, z2 = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i];
        float yi = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
        z2 = fmaf(-a2, yi, b2 * xi);
        y[i] = yi;
    }
}

void run_df1_nofma(float b0, float b1, float b2, float a1, float a2, const float *x, float *y, size_t n) {
    #pragma STDC FP_CONTRACT OFF
    float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i];
        float yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = xi; y2 = y1; y1 = yi;
        y[i] = yi;
    }
}

void run_df1_fma(float b0, float b1, float b2, float a1, float a2, const float *x, float *y, size_t n) {
    #pragma STDC FP_CONTRACT OFF
    float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i];
        float yi = fmaf(-a2, y2, fmaf(-a1, y1, fmaf(b2, x2, fmaf(b1, x1, b0 * xi))));
        x2 = x1; x1 = xi; y2 = y1; y1 = yi;
        y[i] = yi;
    }
}

void run_df2_nofma(float b0, float b1, float b2, float a1, float a2, const float *x, float *y, size_t n) {
    #pragma STDC FP_CONTRACT OFF
    float w1 = 0, w2 = 0;
    for (size_t i = 0; i < n; i++) {
        float w = x[i] - a1 * w1 - a2 * w2;
        float yi = b0 * w + b1 * w1 + b2 * w2;
        w2 = w1; w1 = w;
        y[i] = yi;
    }
}

void run_df2_fma(float b0, float b1, float b2, float a1, float a2, const float *x, float *y, size_t n) {
    #pragma STDC FP_CONTRACT OFF
    float w1 = 0, w2 = 0;
    for (size_t i = 0; i < n; i++) {
        float w = fmaf(-a2, w2, fmaf(-a1, w1, x[i]));
        float yi = fmaf(b2, w2, fmaf(b1, w1, b0 * w));
        w2 = w1; w1 = w;
        y[i] = yi;
    }
}
