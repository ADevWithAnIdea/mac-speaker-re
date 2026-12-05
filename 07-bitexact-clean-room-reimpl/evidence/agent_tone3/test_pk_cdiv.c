#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "pk20_data.h"

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float s32 = 0.8660254037844386f;

    /* Test complex division H(jw) = (d + j*n)/(d + j*k), dB roundtrip, and w = 0, pi/3, 2*pi/3! */
    for (int hm = 0; hm < 10; hm++) {
        int ex0=0, ex1=0, ex2=0, tot=0, maxu=0;
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float a1 = PK20[i].a1, a2 = PK20[i].a2;
            float G = powf(10.0f, 0.05f * g), A = sqrtf(G);
            float w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
            float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
            float ws[2] = {w1, w2};
            double Hsq[2];
            for (int k = 0; k < 2; k++) {
                float w = ws[k];
                float d = w0*w0 - w*w;
                float n = w0*w*A/Q, dn = w0*w/(Q*A);
                if (hm == 0) {
                    /* complex division -> hypotf -> square */
                    float den = d*d + dn*dn;
                    float re = (d*d + n*dn) / den;
                    float im = (n*d - d*dn) / den;
                    float h = sqrtf(re*re + im*im);
                    Hsq[k] = (double)h * (double)h;
                } else if (hm == 1) {
                    /* complex division -> re^2 + im^2 directly! */
                    float den = d*d + dn*dn;
                    float re = (d*d + n*dn) / den;
                    float im = (n*d - d*dn) / den;
                    Hsq[k] = (double)(re*re + im*im);
                } else if (hm == 2) {
                    /* std::complex<float> division (w0^2-w^2 + j*w0*w*A/Q) / (w0^2-w^2 + j*w0*w/(Q*A)) -> abs */
                    float den = d*d + dn*dn;
                    float re = (d*d + n*dn) / den;
                    float im = (n*d - d*dn) / den;
                    float h = hypotf(re, im);
                    Hsq[k] = (double)h * (double)h;
                } else if (hm == 3) {
                    /* Analog peaking in parallel form: H(jw) = 1 + (G - 1) * (j*w*w0/Qp) / (w0^2 - w^2 + j*w*w0/Qp)!!
                       OH!! TEST THIS!!
                       Let bp = (j*dn) / (d + j*dn) = (dn^2 + j*d*dn) / (d^2 + dn^2)
                       H = (1 + (G-1)*dn^2/den) + j * ((G-1)*d*dn/den) !! */
                    float den = d*d + dn*dn;
                    float re = 1.0f + (G - 1.0f) * (dn*dn) / den;
                    float im = (G - 1.0f) * (d*dn) / den;
                    Hsq[k] = (double)(re*re + im*im);
                } else if (hm == 4) {
                    /* Same parallel form WITH sqrtf! */
                    float den = d*d + dn*dn;
                    float re = 1.0f + (G - 1.0f) * (dn*dn) / den;
                    float im = (G - 1.0f) * (d*dn) / den;
                    float h = sqrtf(re*re + im*im);
                    Hsq[k] = (double)h * (double)h;
                } else if (hm == 5) {
                    /* 1 + (G^2 - 1) * dn^2 / (d^2 + dn^2) -> sqrtf! */
                    float h = sqrtf(1.0f + (G*G - 1.0f) * (dn*dn) / (d*d + dn*dn));
                    Hsq[k] = (double)h * (double)h;
                } else if (hm == 6) {
                    /* Same as 5 WITHOUT sqrtf! */
                    Hsq[k] = (double)(1.0f + (G*G - 1.0f) * (dn*dn) / (d*d + dn*dn));
                } else if (hm == 7) {
                    /* Same as 5 with G = powf(10, 0.05*g), dB gain: 10^(g_at_w / 20)! */
                    float ratio = (d*d + n*n) / (d*d + dn*dn);
                    float db = 10.0f * log10f(ratio);
                    float h = powf(10.0f, 0.05f * db);
                    Hsq[k] = (double)h * (double)h;
                } else if (hm == 8) {
                    /* f32 d = (w/w0 - w0/w), H = sqrtf((d^2 + (A/Q)^2)/(d^2 + 1/(Q*A)^2)) */
                    float r = w/w0 - w0/w;
                    float h = sqrtf((r*r + (A/Q)*(A/Q)) / (r*r + 1.0f/((Q*A)*(Q*A))));
                    Hsq[k] = (double)h * (double)h;
                } else {
                    /* Baseline hm=0 from earlier */
                    float h = sqrtf((d*d + n*n) / (d*d + dn*dn));
                    Hsq[k] = (double)h * (double)h;
                }
            }
            float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1 + a2);
            float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1 - a2);
            double A1 = (double)(r1*r1 + i1*i1), A2 = (double)(r2*r2 + i2*i2);
            double s0 = 1.0 + (double)a1 + (double)a2, M0 = s0*s0;
            double M1 = A1 * Hsq[0], M2 = A2 * Hsq[1];
            double B1 = M0 - 2*M1 + 2*M2, B2 = 2*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
            double W = 0.5*(s0 + sqrt(B1)), b1d = 0.5*(s0 - sqrt(B1));
            double b0d = 0.5*(W + sqrt(W*W + B2)), b2d = W - b0d;
            int u0 = ulpd((float)b0d, PK20[i].b0), u1 = ulpd((float)b1d, PK20[i].b1), u2 = ulpd((float)b2d, PK20[i].b2);
            if (!u0) ex0++; if (!u1) ex1++; if (!u2) ex2++;
            tot += abs(u0) + abs(u1) + abs(u2);
            if (abs(u0) > maxu) maxu = abs(u0);
            if (abs(u1) > maxu) maxu = abs(u1);
            if (abs(u2) > maxu) maxu = abs(u2);
        }
        printf("hm=%d: ex=(%2d,%2d,%2d)/20 tot=%4d max=%2d\n", hm, ex0, ex1, ex2, tot, maxu);
    }
    return 0;
}
