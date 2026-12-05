
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const double PId = 3.14159265358979323846;
static const float  PIf = 3.14159265358979323846f;

// 1) Peaking EQ (type=1, AlgorithmVersion=1): 3-point matched at f=0, fs/6, fs/3
void design_peaking_f64(double f0, double Q, double gain_db, double fs, double out5[5]) {
    int inv = (gain_db < 0.0);
    double g = fabs(gain_db);
    double G = pow(10.0, g / 20.0);
    double A = sqrt(G);
    double w0 = 2.0 * PId * f0 / fs;
    double Qp = Q * A;
    double q = w0 / (2.0 * Qp);
    double disc = 1.0 - 1.0 / (4.0 * Qp * Qp);
    double a1 = (disc >= 0.0) ? (-2.0 * exp(-q) * cos(w0 * sqrt(disc)))
                              : (-2.0 * exp(-q) * cosh(w0 * sqrt(-disc)));
    double a2 = exp(-2.0 * q);

    double ws[3] = { 0.0, PId / 3.0, 2.0 * PId / 3.0 };
    double fs3[3] = { 0.0, fs / 6.0, fs / 3.0 };
    double M[3];
    for (int i = 0; i < 3; i++) {
        double re = 1.0 + a1 * cos(ws[i]) + a2 * cos(2.0 * ws[i]);
        double im = -a1 * sin(ws[i]) - a2 * sin(2.0 * ws[i]);
        double A2 = re * re + im * im;
        double u = fs3[i] / f0;
        double t = 1.0 - u * u;
        double num2 = t * t + (u * A / Q) * (u * A / Q);
        double den2 = t * t + (u / (Q * A)) * (u / (Q * A));
        M[i] = A2 * (num2 / den2);
    }
    double B0 = M[0];
    double B1 = B0 + 2.0 * (M[2] - M[1]);
    double B2 = (6.0 * M[1] - 4.0 * B0 - 2.0 * M[2]) / 3.0;
    double sB0 = sqrt(B0), sB1 = sqrt(B1);
    double W = 0.5 * (sB0 + sB1);
    double b1 = 0.5 * (sB0 - sB1);
    double b0 = 0.5 * (W + sqrt(W * W + B2));
    double b2 = W - b0;
    if (inv) {
        out5[0] = 1.0 / b0; out5[1] = a1 / b0; out5[2] = a2 / b0; out5[3] = b1 / b0; out5[4] = b2 / b0;
    } else {
        out5[0] = b0; out5[1] = b1; out5[2] = b2; out5[3] = a1; out5[4] = a2;
    }
}

void design_peaking_f32(float f0, float Q, float gain_db, float fs, double out5[5]) {
    int inv = (gain_db < 0.0f);
    float g = fabsf(gain_db);
    float G = powf(10.0f, g / 20.0f);
    float A = sqrtf(G);
    float w0 = 2.0f * PIf * f0 / fs;
    float Qp = Q * A;
    float q = w0 / (2.0f * Qp);
    float disc = 1.0f - 1.0f / (4.0f * Qp * Qp);
    float a1 = (disc >= 0.0f) ? (-2.0f * expf(-q) * cosf(w0 * sqrtf(disc)))
                              : (-2.0f * expf(-q) * coshf(w0 * sqrtf(-disc)));
    float a2 = expf(-2.0f * q);

    float ws[3] = { 0.0f, PIf / 3.0f, 2.0f * PIf / 3.0f };
    float fs3[3] = { 0.0f, fs / 6.0f, fs / 3.0f };
    float M[3];
    for (int i = 0; i < 3; i++) {
        float re = 1.0f + a1 * cosf(ws[i]) + a2 * cosf(2.0f * ws[i]);
        float im = -a1 * sinf(ws[i]) - a2 * sinf(2.0f * ws[i]);
        float A2 = re * re + im * im;
        float u = fs3[i] / f0;
        float t = 1.0f - u * u;
        float n1 = u * A / Q;
        float d1 = u / (Q * A);
        M[i] = A2 * ((t * t + n1 * n1) / (t * t + d1 * d1));
    }
    float B0 = M[0];
    float B1 = B0 + 2.0f * (M[2] - M[1]);
    float B2 = (6.0f * M[1] - 4.0f * B0 - 2.0f * M[2]) / 3.0f;
    float sB0 = sqrtf(B0), sB1 = sqrtf(B1);
    float W = 0.5f * (sB0 + sB1);
    float b1 = 0.5f * (sB0 - sB1);
    float b0 = 0.5f * (W + sqrtf(W * W + B2));
    float b2 = W - b0;
    if (inv) {
        out5[0] = 1.0f / b0; out5[1] = a1 / b0; out5[2] = a2 / b0; out5[3] = b1 / b0; out5[4] = b2 / b0;
    } else {
        out5[0] = b0; out5[1] = b1; out5[2] = b2; out5[3] = a1; out5[4] = a2;
    }
}

void run_bqm_4ch(const double *coeffs, size_t n_sec, const float *in4, float *out4, size_t n_frames, size_t bs) {
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, (vDSP_Length)n_sec, 4);
    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        const float *ins[4] = { in4 + pos, in4 + n_frames + pos, in4 + 2*n_frames + pos, in4 + 3*n_frames + pos };
        float *outs[4] = { out4 + pos, out4 + n_frames + pos, out4 + 2*n_frames + pos, out4 + 3*n_frames + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(setup);
}
