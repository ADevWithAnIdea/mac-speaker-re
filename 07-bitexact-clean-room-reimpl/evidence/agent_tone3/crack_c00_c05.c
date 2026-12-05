#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "pk20_data.h"
#include "clean12_data.h"

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    const float s32 = 0.8660254037844386f;

    /* 1. INSPECT C00 (f0=8000, Q=1, G=4, A=2) and C05 (f0=12000, Q=1, G=4, A=2) in extreme detail! */
    int idxs[4] = {0, 1, 5, 6};
    for (int k = 0; k < 4; k++) {
        int i = idxs[k];
        double f0 = CL12[i].f0, Q = CL12[i].Q, g = CL12[i].g;
        double a1 = CL12[i].a1, a2 = CL12[i].a2;
        double b0 = CL12[i].b0, b1 = CL12[i].b1, b2 = CL12[i].b2;
        printf("\n=== C%02d (f0=%.0f Q=%.1f g=%.6f) ===\n", i, f0, Q, g);
        printf("  oracle: b0=%.9g b1=%.9g b2=%.9g a1=%.9g a2=%.9g\n", b0, b1, b2, a1, a2);
        /* Compute exact double M0, M1, M2, B1, B2, W, b0, b1, b2 */
        double Gd = pow(10.0, g/20.0), Ad = sqrt(Gd);
        double u1 = 8000.0/f0, u2 = 16000.0/f0;
        double d1 = 1-u1*u1, d2 = 1-u2*u2;
        double H1 = (d1*d1 + (u1*Ad/Q)*(u1*Ad/Q)) / (d1*d1 + (u1/(Q*Ad))*(u1/(Q*Ad)));
        double H2 = (d2*d2 + (u2*Ad/Q)*(u2*Ad/Q)) / (d2*d2 + (u2/(Q*Ad))*(u2/(Q*Ad)));
        double A1_ex = 1+a1*a1+a2*a2 + a1*(1+a2) - a2;
        double A2_ex = 1+a1*a1+a2*a2 - a1*(1+a2) - a2;
        double s0 = 1+a1+a2, M0 = s0*s0;
        double M1_ex = A1_ex * H1, M2_ex = A2_ex * H2;
        double B1_ex = M0 - 2*M1_ex + 2*M2_ex;
        double B2_ex = 2*M1_ex - (4.0/3.0)*M0 - (2.0/3.0)*M2_ex;
        double W_ex = 0.5*(s0 + sqrt(B1_ex));
        double b0_ex = 0.5*(W_ex + sqrt(W_ex*W_ex + B2_ex));
        double b1_ex = 0.5*(s0 - sqrt(B1_ex));
        double b2_ex = W_ex - b0_ex;

        double M0_o = (b0+b1+b2)*(b0+b1+b2);
        double M1_o = b0*b0+b1*b1+b2*b2 + b1*(b0+b2) - b0*b2;
        double M2_o = b0*b0+b1*b1+b2*b2 - b1*(b0+b2) - b0*b2;
        double B1_o = (b0-b1+b2)*(b0-b1+b2);
        double B2_o = -4*b0*b2;
        printf("  exact:  b0=%.9g(%+d) b1=%.9g(%+d) b2=%.9g(%+d)\n",
               b0_ex, ulpd((float)b0_ex, CL12[i].b0), b1_ex, ulpd((float)b1_ex, CL12[i].b1), b2_ex, ulpd((float)b2_ex, CL12[i].b2));
        printf("  M1_ex=%.10f  M1_o=%.10f  diff=%+.3e  (H1=%.10f)\n", M1_ex, M1_o, M1_o-M1_ex, H1);
        printf("  M2_ex=%.10f  M2_o=%.10f  diff=%+.3e  (H2=%.10f)\n", M2_ex, M2_o, M2_o-M2_ex, H2);
        printf("  B1_ex=%.10f  B1_o=%.10f  diff=%+.3e\n", B1_ex, B1_o, B1_o-B1_ex);
        printf("  B2_ex=%.10f  B2_o=%.10f  diff=%+.3e\n", B2_ex, B2_o, B2_o-B2_ex);
        printf("  W_ex =%.10f  W_o =%.10f  diff=%+.3e  (b0+b2)\n", W_ex, b0+b2, (b0+b2)-W_ex);
        printf("  b2_ex=%.10f  b2_o=%.10f  diff=%+.3e\n", b2_ex, b2, b2-b2_ex);

        /* NOW TEST PURE FLOAT32 SOLVER ON C00 AND C05!! */
        float a1f = CL12[i].a1, a2f = CL12[i].a2;
        float r1 = 1.0f + 0.5f*a1f - 0.5f*a2f, i1 = s32*(a1f + a2f);
        float r2 = 1.0f - 0.5f*a1f - 0.5f*a2f, i2 = s32*(a1f - a2f);
        float A1f = r1*r1 + i1*i1, A2f = r2*r2 + i2*i2;
        float Gf = powf(10.0f, 0.05f*(float)g), Af = sqrtf(Gf);
        float w0f = (float)(2.0*PId*f0/48000.0), w1f = PIf/3.0f, w2f = 2.0f*PIf/3.0f;
        float d1f = w0f*w0f - w1f*w1f, d2f = w0f*w0f - w2f*w2f;
        float n1 = w0f*w1f*Af/(float)Q, k1 = w0f*w1f/((float)Q*Af);
        float n2 = w0f*w2f*Af/(float)Q, k2 = w0f*w2f/((float)Q*Af);
        float h1 = sqrtf((d1f*d1f + n1*n1)/(d1f*d1f + k1*k1));
        float h2 = sqrtf((d2f*d2f + n2*n2)/(d2f*d2f + k2*k2));

        /* Double solver from f32 A1f, h1 */
        {
            double M1d = (double)A1f*(double)h1*(double)h1, M2d = (double)A2f*(double)h2*(double)h2;
            double B1d = M0 - 2*M1d + 2*M2d, B2d = 2*M1d - (4.0/3.0)*M0 - (2.0/3.0)*M2d;
            double Wd = 0.5*(s0 + sqrt(B1d)), b1d = 0.5*(s0 - sqrt(B1d));
            double b0d = 0.5*(Wd + sqrt(Wd*Wd + B2d)), b2d = Wd - b0d;
            printf("  f32AH+f64sol: (%+3d,%+3d,%+3d)\n", ulpd((float)b0d, CL12[i].b0), ulpd((float)b1d, CL12[i].b1), ulpd((float)b2d, CL12[i].b2));
        }
        /* Pure float32 solver! */
        {
            float s0f = 1.0f + a1f + a2f, M0f = s0f*s0f;
            float M1f = A1f*h1*h1, M2f = A2f*h2*h2;
            float B1f = M0f - 2.0f*M1f + 2.0f*M2f;
            float B2f = 2.0f*M1f - (4.0f/3.0f)*M0f - (2.0f/3.0f)*M2f;
            float Wf = 0.5f*(s0f + sqrtf(B1f)), b1f = 0.5f*(s0f - sqrtf(B1f));
            float b0f = 0.5f*(Wf + sqrtf(Wf*Wf + B2f)), b2f = Wf - b0f;
            printf("  pure f32sol:  (%+3d,%+3d,%+3d)\n", ulpd(b0f, CL12[i].b0), ulpd(b1f, CL12[i].b1), ulpd(b2f, CL12[i].b2));
        }
        /* Pure float32 solver WITH b2 = -B2/(4*b0) AND with double A1, H1! */
        {
            float s0f = 1.0f + a1f + a2f, M0f = s0f*s0f;
            float M1f = (float)M1_ex, M2f = (float)M2_ex;
            float B1f = M0f - 2.0f*M1f + 2.0f*M2f;
            float B2f = 2.0f*M1f - (4.0f/3.0f)*M0f - (2.0f/3.0f)*M2f;
            float Wf = 0.5f*(s0f + sqrtf(B1f)), b1f = 0.5f*(s0f - sqrtf(B1f));
            float b0f = 0.5f*(Wf + sqrtf(Wf*Wf + B2f)), b2f = Wf - b0f;
            float b2f2 = -B2f / (4.0f * b0f);
            printf("  f64M+f32sol:  (%+3d,%+3d,%+3d)  b2_div=(%+3d)\n",
                   ulpd(b0f, CL12[i].b0), ulpd(b1f, CL12[i].b1), ulpd(b2f, CL12[i].b2), ulpd(b2f2, CL12[i].b2));
        }
        (void)M0_o;
    }
    return 0;
}
