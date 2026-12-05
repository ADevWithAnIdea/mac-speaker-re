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

/* Test zero solver GIVEN the EXACT oracle (a1, a2) so zero-solver errors are 100% isolated from the 3 1-ULP a1 misses! */
static void test_zero_variants(const char *tag) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;

    /* Grid:
       hm = |H_ana(w)|^2 formula (0..11)
       am = |A(e^{jw})|^2 formula (0..7)
       sm = solver precision / form (0..5)
    */
    int best_tot = 999999;
    for (int hm = 0; hm < 12; hm++)
    for (int am = 0; am < 8; am++)
    for (int sm = 0; sm < 4; sm++) {
        int ex0 = 0, ex1 = 0, ex2 = 0, tot = 0, maxu = 0;
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float a1 = PK20[i].a1, a2 = PK20[i].a2;

            float Gf = powf(10.0f, 0.05f * g);
            float Af = sqrtf(Gf);
            double Gd = pow(10.0, (double)g / 20.0);
            double Ad = sqrt(Gd);
            float w0f = (float)(2.0 * PId * (double)f0 / 48000.0);
            double w0d = 2.0 * PId * (double)f0 / 48000.0;
            float w1f = PIf / 3.0f, w2f = 2.0f * PIf / 3.0f;
            double w1d = PId / 3.0, w2d = 2.0 * PId / 3.0;

            /* 1. Compute H1sq, H2sq = |H_ana(w1)|^2, |H_ana(w2)|^2 */
            double H1sq = 1.0, H2sq = 1.0;
            if (hm == 0) {
                /* current: f32 sqrtf -> square in double */
                float d1 = w0f*w0f - w1f*w1f, d2 = w0f*w0f - w2f*w2f;
                float n1 = w0f*w1f*Af/Q, k1 = w0f*w1f/(Q*Af);
                float n2 = w0f*w2f*Af/Q, k2 = w0f*w2f/(Q*Af);
                float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
                H1sq = (double)h1 * (double)h1;
                H2sq = (double)h2 * (double)h2;
            } else if (hm == 1) {
                /* f32 NO sqrtf (direct ratio of squares in f32) */
                float d1 = w0f*w0f - w1f*w1f, d2 = w0f*w0f - w2f*w2f;
                float n1 = w0f*w1f*Af/Q, k1 = w0f*w1f/(Q*Af);
                float n2 = w0f*w2f*Af/Q, k2 = w0f*w2f/(Q*Af);
                H1sq = (double)((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                H2sq = (double)((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hm == 2) {
                /* f32 frequency ratio form: f1 = fs/6 = 8000, f2 = fs/3 = 16000!
                   |H(f)|^2 = ((f0^2 - f^2)^2 + (A*f0*f/Q)^2) / ((f0^2 - f^2)^2 + (f0*f/(Q*A))^2) */
                float f1 = 8000.0f, f2 = 16000.0f;
                float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                float n1 = f0*f1*Af/Q, k1 = f0*f1/(Q*Af);
                float n2 = f0*f2*Af/Q, k2 = f0*f2/(Q*Af);
                H1sq = (double)((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                H2sq = (double)((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hm == 3) {
                /* f32 frequency ratio form WITH sqrtf */
                float f1 = 8000.0f, f2 = 16000.0f;
                float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                float n1 = f0*f1*Af/Q, k1 = f0*f1/(Q*Af);
                float n2 = f0*f2*Af/Q, k2 = f0*f2/(Q*Af);
                float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            } else if (hm == 4) {
                /* f32 normalized u = w/w0 (or f/f0): (1 - u^2)^2 + (A*u/Q)^2 */
                float u1 = 8000.0f / f0, u2 = 16000.0f / f0;
                float d1 = 1.0f - u1*u1, d2 = 1.0f - u2*u2;
                float n1 = u1*Af/Q, k1 = u1/(Q*Af);
                float n2 = u2*Af/Q, k2 = u2/(Q*Af);
                H1sq = (double)((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                H2sq = (double)((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hm == 5) {
                /* f32 u = w/w0 WITH sqrtf */
                float u1 = w1f / w0f, u2 = w2f / w0f;
                float d1 = 1.0f - u1*u1, d2 = 1.0f - u2*u2;
                float n1 = u1*Af/Q, k1 = u1/(Q*Af);
                float n2 = u2*Af/Q, k2 = u2/(Q*Af);
                float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            } else if (hm == 6) {
                /* f32 1 + (G^2 - 1)/(1 + Q^2*(u - 1/u)^2)  WAIT: check AlgVer=1 formula!
                   In AlgVer=1, Qp = Q*A, Qz = Q/A -> |H|^2 = ((1-u^2)^2 + (u*A/Q)^2)/((1-u^2)^2 + (u/(Q*A))^2)
                   = 1 + ((A^2 - 1/A^2)*(u/Q)^2) / ((1-u^2)^2 + (u/(Q*A))^2)
                   = 1 + (G - 1/G) / (1/G + Q^2*(u - 1/u)^2)
                   = 1 + (G^2 - 1) / (1 + G*Q^2*(u - 1/u)^2) !! */
                float u1 = 8000.0f / f0, u2 = 16000.0f / f0;
                float x1 = u1 - 1.0f/u1, x2 = u2 - 1.0f/u2;
                H1sq = (double)(1.0f + (Gf*Gf - 1.0f) / (1.0f + Gf*Q*Q*x1*x1));
                H2sq = (double)(1.0f + (Gf*Gf - 1.0f) / (1.0f + Gf*Q*Q*x2*x2));
            } else if (hm == 7) {
                /* f64 exact |H_ana|^2 (f/f0) */
                double u1 = 8000.0 / (double)f0, u2 = 16000.0 / (double)f0;
                double d1 = 1.0 - u1*u1, d2 = 1.0 - u2*u2;
                double n1 = u1*Ad/(double)Q, k1 = u1/((double)Q*Ad);
                double n2 = u2*Ad/(double)Q, k2 = u2/((double)Q*Ad);
                H1sq = (d1*d1 + n1*n1)/(d1*d1 + k1*k1);
                H2sq = (d2*d2 + n2*n2)/(d2*d2 + k2*k2);
            } else if (hm == 8) {
                /* f64 exact |H_ana|^2 with f32 G, A! */
                double u1 = 8000.0 / (double)f0, u2 = 16000.0 / (double)f0;
                double d1 = 1.0 - u1*u1, d2 = 1.0 - u2*u2;
                double n1 = u1*(double)Af/(double)Q, k1 = u1/((double)Q*(double)Af);
                double n2 = u2*(double)Af/(double)Q, k2 = u2/((double)Q*(double)Af);
                H1sq = (d1*d1 + n1*n1)/(d1*d1 + k1*k1);
                H2sq = (d2*d2 + n2*n2)/(d2*d2 + k2*k2);
            } else if (hm == 9) {
                /* f32 |H_ana|^2 using (w0*w0 - w*w) with w0 = 2*PIf*f0/48000.0f! */
                float w0p = 2.0f * PIf * f0 / 48000.0f;
                float d1 = w0p*w0p - w1f*w1f, d2 = w0p*w0p - w2f*w2f;
                float n1 = w0p*w1f*Af/Q, k1 = w0p*w1f/(Q*Af);
                float n2 = w0p*w2f*Af/Q, k2 = w0p*w2f/(Q*Af);
                H1sq = (double)((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                H2sq = (double)((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hm == 10) {
                /* f32 sqrtf(H1sq) with f32 (d1*d1 + n1*n1)/(d1*d1 + k1*k1) where d1 = (w1/w0 - w0/w1) */
                float r1 = w1f/w0f - w0f/w1f, r2 = w2f/w0f - w0f/w2f;
                float h1 = sqrtf((r1*r1 + (Af/Q)*(Af/Q)) / (r1*r1 + (1.0f/(Q*Af))*(1.0f/(Q*Af))));
                float h2 = sqrtf((r2*r2 + (Af/Q)*(Af/Q)) / (r2*r2 + (1.0f/(Q*Af))*(1.0f/(Q*Af))));
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            } else {
                /* f64 exact with w0d = 2*PId*f0/48000, w1d = PId/3, w2d = 2*PId/3 */
                double d1 = w0d*w0d - w1d*w1d, d2 = w0d*w0d - w2d*w2d;
                double n1 = w0d*w1d*Ad/(double)Q, k1 = w0d*w1d/((double)Q*Ad);
                double n2 = w0d*w2d*Ad/(double)Q, k2 = w0d*w2d/((double)Q*Ad);
                H1sq = (d1*d1 + n1*n1)/(d1*d1 + k1*k1);
                H2sq = (d2*d2 + n2*n2)/(d2*d2 + k2*k2);
            }

            /* 2. Compute A1, A2 = |A(e^{jw})|^2 at w=pi/3, 2*pi/3 */
            double A1 = 1.0, A2 = 1.0;
            if (am == 0) {
                /* current f32 r^2+i^2 */
                const float s32 = 0.8660254037844386f;
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1 + a2);
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1 - a2);
                A1 = (double)(r1*r1 + i1*i1); A2 = (double)(r2*r2 + i2*i2);
            } else if (am == 1) {
                /* f32 Vicanek basis: A0=(1+a1+a2)^2, A1v=(1-a1+a2)^2, A2v=-4*a2!
                   At pi/3 (phi1=1/4, phi0=3/4, phi2=3/4): 0.75*A0 + 0.25*A1v + 0.75*A2v
                   At 2pi/3 (phi1=3/4, phi0=1/4, phi2=3/4): 0.25*A0 + 0.75*A1v + 0.75*A2v */
                float s0 = 1.0f + a1 + a2, s1 = 1.0f - a1 + a2;
                float A0 = s0*s0, A1v = s1*s1, A2v = -4.0f*a2;
                A1 = (double)(0.75f*A0 + 0.25f*A1v + 0.75f*A2v);
                A2 = (double)(0.25f*A0 + 0.75f*A1v + 0.75f*A2v);
            } else if (am == 2) {
                /* f32 direct polynomial: 1 + a1^2 + a2^2 + a1*(1+a2) - a2  and  1 + a1^2 + a2^2 - a1*(1+a2) - a2! */
                float base = 1.0f + a1*a1 + a2*a2 - a2;
                float cross = a1 * (1.0f + a2);
                A1 = (double)(base + cross);
                A2 = (double)(base - cross);
            } else if (am == 3) {
                /* f32 r = 1 + a1*c + a2*(2c^2-1) using cosf(PIf/3), sinf(PIf/3) */
                float c1 = cosf(PIf/3.0f), s1 = sinf(PIf/3.0f);
                float c2 = cosf(2.0f*PIf/3.0f), s2 = sinf(2.0f*PIf/3.0f);
                float r1 = 1.0f + a1*c1 + a2*c2, i1 = -a1*s1 - a2*s2;
                float r2 = 1.0f + a1*c2 + a2*c1, i2 = -a1*s2 - a2*(-s1);
                A1 = (double)(r1*r1 + i1*i1); A2 = (double)(r2*r2 + i2*i2);
            } else if (am == 4) {
                /* f64 exact! */
                double a1d = a1, a2d = a2;
                double s0 = 1.0 + a1d + a2d, s1 = 1.0 - a1d + a2d;
                double A0 = s0*s0, A1v = s1*s1, A2v = -4.0*a2d;
                A1 = 0.75*A0 + 0.25*A1v + 0.75*A2v;
                A2 = 0.25*A0 + 0.75*A1v + 0.75*A2v;
            } else if (am == 5) {
                /* f32 sqrtf(A1) * h1 -> squared in f32! */
                const float s32 = 0.8660254037844386f;
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1 + a2);
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1 - a2);
                float m1 = sqrtf(r1*r1 + i1*i1) * (float)sqrt(H1sq);
                float m2 = sqrtf(r2*r2 + i2*i2) * (float)sqrt(H2sq);
                A1 = (double)(m1*m1) / H1sq; /* hack to pass M1 = m1*m1 */
                A2 = (double)(m2*m2) / H2sq;
            } else if (am == 6) {
                /* f32 M1 = A1f * H1sqf directly in f32! */
                const float s32 = 0.8660254037844386f;
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1 + a2);
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1 - a2);
                float A1f = r1*r1 + i1*i1, A2f = r2*r2 + i2*i2;
                A1 = (double)(A1f * (float)H1sq) / H1sq;
                A2 = (double)(A2f * (float)H2sq) / H2sq;
            } else {
                /* f32 Vicanek A0,A1v,A2v -> M1,M2 in f32! */
                float s0 = 1.0f + a1 + a2, s1 = 1.0f - a1 + a2;
                float A0 = s0*s0, A1v = s1*s1, A2v = -4.0f*a2;
                float A1f = 0.75f*A0 + 0.25f*A1v + 0.75f*A2v;
                float A2f = 0.25f*A0 + 0.75f*A1v + 0.75f*A2v;
                A1 = (double)(A1f * (float)H1sq) / H1sq;
                A2 = (double)(A2f * (float)H2sq) / H2sq;
            }

            /* 3. Solve for b0, b1, b2 */
            double M0d = (1.0 + (double)a1 + (double)a2); M0d *= M0d;
            double M1d = A1 * H1sq;
            double M2d = A2 * H2sq;
            float b0=0, b1=0, b2=0;
            if (sm == 0) {
                double B1d = M0d - 2.0*M1d + 2.0*M2d;
                double B2d = 2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
                double s0d = 1.0 + (double)a1 + (double)a2;
                double sB1 = sqrt(B1d);
                double Wd = 0.5*(s0d + sB1);
                double b1d = 0.5*(s0d - sB1);
                double b0d = 0.5*(Wd + sqrt(Wd*Wd + B2d));
                double b2d = Wd - b0d;
                b0 = (float)b0d; b1 = (float)b1d; b2 = (float)b2d;
            } else if (sm == 1) {
                /* R1 = M1d, R2 = M2d, B0 = M0d, B1 = ..., B2 = ... with b2 = -B2/(4*b0) */
                double B1d = M0d - 2.0*M1d + 2.0*M2d;
                double B2d = (6.0*M1d - 4.0*M0d - 2.0*M2d) / 3.0;
                double s0d = 1.0 + (double)a1 + (double)a2;
                double sB1 = sqrt(B1d);
                double Wd = 0.5*(s0d + sB1);
                double b1d = 0.5*(s0d - sB1);
                double b0d = 0.5*(Wd + sqrt(Wd*Wd + B2d));
                double b2d = -B2d / (4.0 * b0d);
                b0 = (float)b0d; b1 = (float)b1d; b2 = (float)b2d;
            } else if (sm == 2) {
                /* f32 B0, B1, B2 -> double sqrt? or f32 M0, M1, M2 -> double solve */
                float s0f = 1.0f + a1 + a2;
                float M0f = s0f*s0f, M1f = (float)M1d, M2f = (float)M2d;
                double B1d = (double)M0f - 2.0*(double)M1f + 2.0*(double)M2f;
                double B2d = 2.0*(double)M1f - (4.0/3.0)*(double)M0f - (2.0/3.0)*(double)M2f;
                double sB1 = sqrt(B1d);
                double Wd = 0.5*((double)s0f + sB1);
                double b1d = 0.5*((double)s0f - sB1);
                double b0d = 0.5*(Wd + sqrt(Wd*Wd + B2d));
                double b2d = Wd - b0d;
                b0 = (float)b0d; b1 = (float)b1d; b2 = (float)b2d;
            } else {
                /* Pure float32 solve! */
                float s0f = 1.0f + a1 + a2;
                float M0f = s0f*s0f, M1f = (float)M1d, M2f = (float)M2d;
                float B1f = M0f - 2.0f*M1f + 2.0f*M2f;
                float B2f = 2.0f*M1f - (4.0f/3.0f)*M0f - (2.0f/3.0f)*M2f;
                float sB1 = sqrtf(B1f);
                float Wf = 0.5f*(s0f + sB1);
                b1 = 0.5f*(s0f - sB1);
                b0 = 0.5f*(Wf + sqrtf(Wf*Wf + B2f));
                b2 = Wf - b0;
            }

            int u0 = ulpd(b0, PK20[i].b0), u1 = ulpd(b1, PK20[i].b1), u2 = ulpd(b2, PK20[i].b2);
            if (u0 == 0) ex0++;
            if (u1 == 0) ex1++;
            if (u2 == 0) ex2++;
            int s = abs(u0) + abs(u1) + abs(u2);
            tot += s;
            if (abs(u0) > maxu) maxu = abs(u0);
            if (abs(u1) > maxu) maxu = abs(u1);
            if (abs(u2) > maxu) maxu = abs(u2);
        }
        if (tot < best_tot || tot <= 150) {
            if (tot < best_tot) best_tot = tot;
            printf("[%s] hm=%2d am=%d sm=%d -> ex=(%2d,%2d,%2d)/20 tot=%4d max=%2d\n",
                   tag, hm, am, sm, ex0, ex1, ex2, tot, maxu);
        }
    }
}

int main(int argc, char **argv) {
    test_zero_variants(argc > 1 ? argv[1] : "");
    return 0;
}
