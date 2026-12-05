
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void run_de_pair(
    int mode,
    const double *c_pre,
    const double *c_post,
    const float *in,
    float *out,
    size_t n
) {
    // mode 0: scalar TDF-II f32 FMA (f32 coeffs) [current]
    // mode 1: scalar TDF-II f64 state, f64 coeffs
    // mode 2: scalar TDF-II f64 state, f32 coeffs
    // mode 3: vDSP_biquadD (f64 coeffs, f64 state)
    // mode 4: vDSP_biquad  (f32 state)
    // mode 5: DF-I f64 state, f64 coeffs
    // mode 6: DF-II f64 state, f64 coeffs
    // mode 7: TDF-II f64 state, f64 coeffs, NO f32 round between pre and post? (Wait: saturator sits between pre & post -> MUST be f32 between!)
    float *mid = (float*)malloc(n * sizeof(float));
    if (mode == 0) {
        const double *cs[2] = { c_pre, c_post };
        const float *src[2] = { in, mid };
        float *dst[2] = { mid, out };
        for (int k = 0; k < 2; k++) {
            float b0=cs[k][0], b1=cs[k][1], b2=cs[k][2], a1=cs[k][3], a2=cs[k][4];
            float z1=0, z2=0;
            for (size_t i = 0; i < n; i++) {
                float x = src[k][i];
                float y = fmaf(b0, x, z1);
                z1 = fmaf(-a1, y, fmaf(b1, x, z2));
                z2 = fmaf(b2, x, -a2 * y);
                dst[k][i] = y;
            }
        }
    } else if (mode == 1 || mode == 2) {
        const double *cs[2] = { c_pre, c_post };
        const float *src[2] = { in, mid };
        float *dst[2] = { mid, out };
        for (int k = 0; k < 2; k++) {
            double b0 = (mode==2) ? (double)(float)cs[k][0] : cs[k][0];
            double b1 = (mode==2) ? (double)(float)cs[k][1] : cs[k][1];
            double b2 = (mode==2) ? (double)(float)cs[k][2] : cs[k][2];
            double a1 = (mode==2) ? (double)(float)cs[k][3] : cs[k][3];
            double a2 = (mode==2) ? (double)(float)cs[k][4] : cs[k][4];
            double z1=0, z2=0;
            for (size_t i = 0; i < n; i++) {
                double x = (double)src[k][i];
                double y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                dst[k][i] = (float)y;
            }
        }
    } else if (mode == 3) {
        double *di = (double*)malloc(n*sizeof(double));
        double *do_ = (double*)malloc(n*sizeof(double));
        vDSP_biquad_SetupD s1 = vDSP_biquad_CreateSetupD(c_pre, 1);
        vDSP_biquad_SetupD s2 = vDSP_biquad_CreateSetupD(c_post, 1);
        double d1[4]={0}, d2[4]={0};
        for (size_t i=0;i<n;i++) di[i] = (double)in[i];
        vDSP_biquadD(s1, d1, di, 1, do_, 1, n);
        for (size_t i=0;i<n;i++) di[i] = (double)(float)do_[i];
        vDSP_biquadD(s2, d2, di, 1, do_, 1, n);
        for (size_t i=0;i<n;i++) out[i] = (float)do_[i];
        vDSP_biquad_DestroySetupD(s1); vDSP_biquad_DestroySetupD(s2);
        free(di); free(do_);
    } else if (mode == 4) {
        vDSP_biquad_Setup s1 = vDSP_biquad_CreateSetup(c_pre, 1);
        vDSP_biquad_Setup s2 = vDSP_biquad_CreateSetup(c_post, 1);
        float d1[4]={0}, d2[4]={0};
        vDSP_biquad(s1, d1, in, 1, mid, 1, n);
        vDSP_biquad(s2, d2, mid, 1, out, 1, n);
        vDSP_biquad_DestroySetup(s1); vDSP_biquad_DestroySetup(s2);
    } else if (mode == 5) { // DF-I f64
        const double *cs[2] = { c_pre, c_post };
        const float *src[2] = { in, mid };
        float *dst[2] = { mid, out };
        for (int k = 0; k < 2; k++) {
            double b0=cs[k][0], b1=cs[k][1], b2=cs[k][2], a1=cs[k][3], a2=cs[k][4];
            double x1=0, x2=0, y1=0, y2=0;
            for (size_t i=0;i<n;i++) {
                double x = (double)src[k][i];
                double y = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2;
                x2=x1; x1=x; y2=y1; y1=y;
                dst[k][i] = (float)y;
            }
        }
    } else if (mode == 6) { // DF-II f64
        const double *cs[2] = { c_pre, c_post };
        const float *src[2] = { in, mid };
        float *dst[2] = { mid, out };
        for (int k = 0; k < 2; k++) {
            double b0=cs[k][0], b1=cs[k][1], b2=cs[k][2], a1=cs[k][3], a2=cs[k][4];
            double w1=0, w2=0;
            for (size_t i=0;i<n;i++) {
                double x = (double)src[k][i];
                double w = x - a1*w1 - a2*w2;
                double y = b0*w + b1*w1 + b2*w2;
                w2=w1; w1=w;
                dst[k][i] = (float)y;
            }
        }
    }
    free(mid);
}
