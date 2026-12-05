
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>

#pragma STDC FP_CONTRACT OFF

void apply_nld3_tanhf(const float *u, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = 3.8f * tanhf(0.8f * u[i]);
}
void apply_nld3_vvtanhf(const float *u, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = 0.8f * u[i];
    vvtanhf(y, y, &n);
    for (int i = 0; i < n; i++) y[i] = 3.8f * y[i];
}
void apply_nld3_f64(const float *u, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = (float)(3.8 * tanh(0.8 * (double)u[i]));
}
void apply_nld3_fast_tanh(const float *u, float *y, int n) {
    /* Check if (exp(2x)-1)/(exp(2x)+1) */
    for (int i = 0; i < n; i++) {
        float e = expf(1.6f * u[i]);
        y[i] = 3.8f * ((e - 1.0f) / (e + 1.0f));
    }
}

void run_alc_env(
    const float *x, float *out, size_t n,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, float init_val, int mode
) {
    float s1 = init_val, s2 = init_val;
    int hold = H;
    for (size_t k = 0; k < n; k++) {
        float ax = fabsf(x[k]);
        float s1_old = s1;
        if (ax > s1) {
            if (mode == 0)      s1 = s1 + a_att * (ax - s1);
            else if (mode == 1) s1 = fmaf(a_att, ax - s1, s1);
            else if (mode == 2) s1 = b_att * s1 + a_att * ax;
            else                s1 = fmaf(b_att, s1, a_att * ax);

            int fast2 = (s1_old > s2);
            float a2 = fast2 ? a_att : a_rel;
            float b2 = fast2 ? b_att : b_rel;
            if (mode == 0)      s2 = s2 + a2 * (s1 - s2);
            else if (mode == 1) s2 = fmaf(a2, s1 - s2, s2);
            else if (mode == 2) s2 = b2 * s2 + a2 * s1;
            else                s2 = fmaf(b2, s2, a2 * s1);
            hold = H;
        } else {
            if (hold > 0) {
                if (ax > th * s1) hold = H;
                else hold--;
            } else {
                if (mode == 0)      s1 = s1 + a_rel * (ax - s1);
                else if (mode == 1) s1 = fmaf(a_rel, ax - s1, s1);
                else if (mode == 2) s1 = b_rel * s1 + a_rel * ax;
                else                s1 = fmaf(b_rel, s1, a_rel * ax);
            }
            if (mode == 0)      s2 = s2 + a_rel * (s1 - s2);
            else if (mode == 1) s2 = fmaf(a_rel, s1 - s2, s2);
            else if (mode == 2) s2 = b_rel * s2 + a_rel * s1;
            else                s2 = fmaf(b_rel, s2, a_rel * s1);
        }
        out[k] = s2;
    }
}
