
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const float  PIf = 3.14159265358979323846f;
static const double PId = 3.14159265358979323846;

// Type 1: 3-point magnitude-matched Peaking EQ (AlgorithmVersion=1)
void design_peaking_v2(float f0, float Q, float gain_db, float fs, double out5[5]) {
    int inv = (gain_db < 0.0f);
    float g = fabsf(gain_db);
    float G = powf(10.0f, g / 20.0f);
    float A = sqrtf(G);
    float w0 = 2.0f * PIf * (f0 / fs);
    float sigma = w0 / (2.0f * Q * A);
    float disc_p = w0 * w0 - sigma * sigma;
    float a1, a2;
    if (disc_p >= 0.0f) {
        a1 = -2.0f * expf(-sigma) * cosf(sqrtf(disc_p));
    } else {
        a1 = -2.0f * expf(-sigma) * coshf(sqrtf(-disc_p));
    }
    a2 = expf(-2.0f * sigma);

    float s0 = 1.0f + a1 + a2;
    float M0 = s0 * s0;
    float r1 = 1.0f + 0.5f * a1 - 0.5f * a2, i1 = 0.8660254037844386f * (a1 + a2);
    float r2 = 1.0f - 0.5f * a1 - 0.5f * a2, i2 = 0.8660254037844386f * (a1 - a2);
    float A_1 = r1 * r1 + i1 * i1;
    float A_2 = r2 * r2 + i2 * i2;

    float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
    float d1 = w0 * w0 - w1 * w1, d2 = w0 * w0 - w2 * w2;
    float q1 = w0 * w1 / Q, q2 = w0 * w2 / Q;
    float H1 = (d1 * d1 + G * q1 * q1) / (d1 * d1 + q1 * q1 / G);
    float H2 = (d2 * d2 + G * q2 * q2) / (d2 * d2 + q2 * q2 / G);

    float M1 = A_1 * H1, M2 = A_2 * H2;
    float B1 = M0 - 2.0f * M1 + 2.0f * M2;
    float B2 = 2.0f * M1 - (4.0f / 3.0f) * M0 - (2.0f / 3.0f) * M2;
    float sB1 = sqrtf(B1);
    float W = 0.5f * (s0 + sB1);
    float b1 = 0.5f * (s0 - sB1);
    float disc = W * W + B2;
    float b0 = (disc >= 0.0f) ? (0.5f * (W + sqrtf(disc))) : (0.5f * W);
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
