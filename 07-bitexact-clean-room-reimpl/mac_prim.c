/* Fast C shim calling native macOS libSystem and Accelerate/vDSP primitives
 * from Python ctypes for Half-1 bit-exact clean-room DSP verification.
 */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void mac_vsmul(const float *in, float scalar, float *out, size_t n) {
    vDSP_vsmul(in, 1, &scalar, out, 1, n);
}

void mac_vrampmul(const float *in, float start, float step, float *out, size_t n) {
    float s = start;
    float st = step;
    vDSP_vrampmul(in, 1, &s, &st, out, 1, n);
}

void mac_vrampmul_f64_gain(const float *in, double start, double step, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = (float)((double)in[i] * (start + (double)i * step));
    }
}

void mac_vrampmul_f32_acc(const float *in, float start, float step, float *out, size_t n) {
    float g = start;
    for (size_t i = 0; i < n; i++) {
        out[i] = in[i] * g;
        g += step;
    }
}

void mac_biquad_vdsp_f32(const double *coeffs, size_t sections, float *delay,
                         const float *in, float *out, size_t n) {
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(coeffs, (vDSP_Length)sections);
    vDSP_biquad(setup, delay, in, 1, out, 1, (vDSP_Length)n);
    vDSP_biquad_DestroySetup(setup);
}

void mac_biquad_vdsp_f64(const double *coeffs, size_t sections, double *delay,
                         const float *in, float *out, size_t n) {
    vDSP_biquad_SetupD setup = vDSP_biquad_CreateSetupD(coeffs, (vDSP_Length)sections);
    double *din = (double *)malloc(n * sizeof(double));
    double *dout = (double *)malloc(n * sizeof(double));
    for (size_t i = 0; i < n; i++) din[i] = (double)in[i];
    vDSP_biquadD(setup, delay, din, 1, dout, 1, (vDSP_Length)n);
    for (size_t i = 0; i < n; i++) out[i] = (float)dout[i];
    free(din);
    free(dout);
    vDSP_biquad_DestroySetupD(setup);
}

void mac_biquad_tdf2_f64(double b0, double b1, double b2, double a1, double a2,
                         double *z1, double *z2, const float *in, float *out, size_t n) {
    double s1 = *z1, s2 = *z2;
    for (size_t i = 0; i < n; i++) {
        double x = (double)in[i];
        double y = b0 * x + s1;
        s1 = b1 * x - a1 * y + s2;
        s2 = b2 * x - a2 * y;
        out[i] = (float)y;
    }
    *z1 = s1;
    *z2 = s2;
}

void mac_biquad_df1_f64(double b0, double b1, double b2, double a1, double a2,
                        double *st, const float *in, float *out, size_t n) {
    double x1 = st[0], x2 = st[1], y1 = st[2], y2 = st[3];
    for (size_t i = 0; i < n; i++) {
        double x = (double)in[i];
        double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        out[i] = (float)y;
    }
    st[0] = x1; st[1] = x2; st[2] = y1; st[3] = y2;
}

void mac_biquad_tdf2_f32(float b0, float b1, float b2, float a1, float a2,
                         float *z1, float *z2, const float *in, float *out, size_t n) {
    float s1 = *z1, s2 = *z2;
    for (size_t i = 0; i < n; i++) {
        float x = in[i];
        float y = b0 * x + s1;
        s1 = b1 * x - a1 * y + s2;
        s2 = b2 * x - a2 * y;
        out[i] = y;
    }
    *z1 = s1;
    *z2 = s2;
}

void mac_biquad_df1_f32(float b0, float b1, float b2, float a1, float a2,
                        float *st, const float *in, float *out, size_t n) {
    float x1 = st[0], x2 = st[1], y1 = st[2], y2 = st[3];
    for (size_t i = 0; i < n; i++) {
        float x = in[i];
        float y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        out[i] = y;
    }
    st[0] = x1; st[1] = x2; st[2] = y1; st[3] = y2;
}

void mac_conv_vdsp(const float *sig, size_t sig_len, const float *filt, size_t filt_len,
                   float *out, size_t out_len) {
    vDSP_conv(sig, 1, filt + filt_len - 1, -1, out, 1, (vDSP_Length)out_len, (vDSP_Length)filt_len);
}
