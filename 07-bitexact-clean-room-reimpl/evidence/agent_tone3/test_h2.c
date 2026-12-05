#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Observed M2_err/u22 (from oracle coeffs - f64 expected M2) for f0=20, Q=5, g=1.5..6.0:
static const float GS[8] = { 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 5.0f, 6.0f };
static const float M2E[8] = { -3.82f, -0.10f, -0.38f, +7.34f, +11.04f, +6.75f, +5.38f, +7.22f };

int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    const double u22 = 1.0 / (1 << 22);
    float f0 = 20.0f, Q = 5.0f;
    float w0 = 2.0f*PIf*(f0/fs), w2 = 2.0f*PIf/3.0f;

    printf("TARGET M2_err/u22:  ");
    for (int i = 0; i < 8; i++) printf(" %+6.2f", M2E[i]);
    printf("\n");

    for (int hm = 0; hm < 12; hm++) {
        printf("hm=%2d:              ", hm);
        for (int i = 0; i < 8; i++) {
            float g = GS[i];
            float G = powf(10.0f, g/20.0f), A = sqrtf(G);
            float H2;
            if (hm == 0) {
                float d = w0*w0 - w2*w2, q = w0*w2/Q;
                H2 = (d*d + G*q*q) / (d*d + q*q/G);
            } else if (hm == 1) {
                float d = w2*w2 - w0*w0, q1 = w0*w2*A/Q, q2 = w0*w2/(Q*A);
                H2 = (d*d + q1*q1) / (d*d + q2*q2);
            } else if (hm == 2) {
                float u = (fs/3.0f)/f0, d = 1.0f - u*u, q = u/Q;
                H2 = (d*d + G*q*q) / (d*d + q*q/G);
            } else if (hm == 3) {
                float u = (fs/3.0f)/f0, d = 1.0f - u*u, q1 = u*A/Q, q2 = u/(Q*A);
                H2 = (d*d + q1*q1) / (d*d + q2*q2);
            } else if (hm == 4) {
                // Using f2 = 16000 Hz directly: (f0^2 - f^2)^2 + (f0*f/Q)^2 * G
                float f2 = fs/3.0f, d = f0*f0 - f2*f2, q = f0*f2/Q;
                H2 = (d*d + G*q*q) / (d*d + q*q/G);
            } else if (hm == 5) {
                // Using analog magnitude |H(jw)| = sqrt(...) then squared!
                float d = w0*w0 - w2*w2, q1 = w0*w2*A/Q, q2 = w0*w2/(Q*A);
                float h = sqrtf((d*d + q1*q1) / (d*d + q2*q2));
                H2 = h * h;
            } else if (hm == 6) {
                // Using u = f/f0 - f0/f -> (u*Q)^2 + G / ((u*Q)^2 + 1/G)
                float f2 = fs/3.0f, u = f2/f0 - f0/f2, t = u*Q;
                H2 = (t*t + G) / (t*t + 1.0f/G);
            } else if (hm == 7) {
                // Using (f/f0 - f0/f)*Q with A^2 and 1/A^2: (t^2 + A^2) / (t^2 + 1/A^2)
                float u = w2/w0 - w0/w2, t = u*Q;
                H2 = (t*t + A*A) / (t*t + 1.0f/(A*A));
            } else if (hm == 8) {
                // Using B_w = w0/Q: ((w^2 - w0^2)^2 + (G*B*w)^2) / ((w^2 - w0^2)^2 + (B*w)^2) ... wait: A*B vs B/A
                float B = w0/Q, d = w2*w2 - w0*w0;
                float n = B*A*w2, de = (B/A)*w2;
                H2 = (d*d + n*n) / (d*d + de*de);
            } else if (hm == 9) {
                // Using 1 + (G^2 - 1) / (1 + ((w^2-w0^2)*Q*A/(w*w0))^2) -- wait: peaking peak is G, so G^2
                // Wait: in AlgV=1, H_peak = G (amplitude), so |H|^2_peak = G^2! Wait: check!
                // Wait: earlier we used G = 10^(g/20) so G*q^2 / (q^2/G) = G^2!
                float f2 = fs/3.0f, r = (f2/f0 - f0/f2)*Q;
                float r2 = r*r;
                H2 = (G*r2 + G*G) / (G*r2 + 1.0f);
            } else if (hm == 10) {
                // Complex division |(s^2 + s*w0*A/Q + w0^2) / (s^2 + s*w0/(Q*A) + w0^2)|^2!
                float d = w0*w0 - w2*w2;
                float n_im = w2*w0*A/Q, d_im = w2*w0/(Q*A);
                float den = d*d + d_im*d_im;
                float re = (d*d + n_im*d_im) / den;
                float im = (n_im*d - d*d_im) / den;
                H2 = re*re + im*im;
            } else {
                // Analog s-plane with 2*pi*f0, 2*pi*f2
                float W0 = 2.0f*PIf*f0, W2 = 2.0f*PIf*(fs/3.0f);
                float d = W0*W0 - W2*W2, q = W0*W2/Q;
                H2 = (d*d + G*q*q) / (d*d + q*q/G);
            }
            double w0d = 2.0*M_PI*(20.0/48000.0), w2d = 2.0*M_PI/3.0;
            double Gd = pow(10.0, g/20.0);
            double dd = w0d*w0d - w2d*w2d, qd = w0d*w2d/5.0;
            double H2d = (dd*dd + Gd*qd*qd) / (dd*dd + qd*qd/Gd);
            double diff = ((double)H2 - H2d) * 9.0 / u22;
            printf(" %+6.2f", diff);
        }
        printf("\n");
    }
    return 0;
}
