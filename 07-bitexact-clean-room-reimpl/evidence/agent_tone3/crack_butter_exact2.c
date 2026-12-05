#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

typedef struct { float f0; int N, k; float a1, a2; const char *nm; } BCase;

int main(void) {
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    double Kl = tan((double)PIf * 2495.068603515625 / 48000.0);
    double Kh = tan((double)PIf * 76.265411376953125 / 48000.0);
    double c0 = 2*sin(PId/8), c1 = 2*sin(3*PId/8);

    BCase C[13] = {
        {   100.0f, 2, 0, -1.981488466f, 0.981658220f, "LP2_100" },
        {  1000.0f, 2, 0, -1.815341115f, 0.831005573f, "LP2_1k"  },
        {  2495.068603515625f, 2, 0, -1.544002771f, 0.630178154f, "LP2_2495" },
        {  4000.0f, 2, 0, -1.279632330f, 0.477592230f, "LP2_4k"  },
        {  6000.0f, 2, 0, -0.942809045f, 0.333333343f, "LP2_6k"  },
        {  8000.0f, 2, 0, -0.620204031f, 0.240408197f, "LP2_8k"  },
        { 12000.0f, 2, 0,  5.1211079e-8f, 0.171572879f, "LP2_12k" },
        { 16000.0f, 2, 0,  0.620204151f, 0.240408212f, "LP2_16k" },
        {    90.0f, 3, 0, -1.988150239f, 0.988288224f, "HP3_90"  },
        {  2495.068603515625f, 4, 0, (float)(2*(Kl*Kl-1)/(1+c0*Kl+Kl*Kl)), nextafterf((float)((1-c0*Kl+Kl*Kl)/(1+c0*Kl+Kl*Kl)), 10.0f), "LP4_s0" },
        {  2495.068603515625f, 4, 1, (float)(2*(Kl*Kl-1)/(1+c1*Kl+Kl*Kl)), (float)((1-c1*Kl+Kl*Kl)/(1+c1*Kl+Kl*Kl)), "LP4_s1" },
        {    76.265411376953125f, 4, 0, (float)(2*(Kh*Kh-1)/(1+c0*Kh+Kh*Kh)), (float)((1-c0*Kh+Kh*Kh)/(1+c0*Kh+Kh*Kh)), "HP4_s0" },
        {    76.265411376953125f, 4, 1, (float)(2*(Kh*Kh-1)/(1+c1*Kh+Kh*Kh)), (float)((1-c1*Kh+Kh*Kh)/(1+c1*Kh+Kh*Kh)), "HP4_s1" },
    };

    /* WAIT A SECOND!
     * Test: what if Apple uses float32 b0 FIRST, then computes a1, a2 FROM b0?!
     * Wait: b0 = K^2 / (1 + c*K + K^2) = 1 / (1 + c*g + g^2)
     * Then: a1 = 2 * b0 * (1 - g^2)  OR  a1 = 2 * (1 - 1/K^2) * b0  OR  a1 = (2 - 2*g^2) * b0
     *       a2 = b0 * (1 - c*g + g^2) OR  a2 = 1 - 2*c*g*b0 !!
     * WHOA!! CHECK a2 = 1 - 2*c*g*b0 AND a1 = 2*(1 - g^2)*b0 AND a2 = 4*b0 - 1 - a1!!
     * WAIT A SECOND!!
     * Earlier we noticed b0 = ((1 + a2) + a1) * 0.25f -> WHAT IF IT'S THE OTHER WAY AROUND?!
     * OR WHAT IF:
     *   g = (float)(1/tan(PIf*f/fs)) [remember 1st-order Butterworth WAS 9/9 0-ULP with cot_w!]
     *   Wait: for 1st-order, why did g = (float)(1/tan(PIf*f/fs)) hit 9/9?
     *   Let's check ALL 1-variable and 2-variable float32/double formulas with g AND K AND sin/cos!
     */
    for (int f_type = 0; f_type < 20; f_type++) {
        int ex1 = 0, ex2 = 0, tot = 0, lp4ok = 1;
        int u1[13], u2[13];
        const char *nm = "";
        for (int i = 0; i < 13; i++) {
            float f = C[i].f0; int N = C[i].N, k = C[i].k;
            double w = (double)PIf * (double)f / 48000.0;
            double Kd = tan(w), gd = 1.0 / Kd;
            double cd = 2.0 * sin((2*k + 1) * PId / (2.0 * N));
            float Kf = (float)Kd, gf = (float)gd, cf = (float)cd;
            float a1 = 0, a2 = 0;

            if (f_type == 0) {
                nm = "b0=(float)(1/(1+c*g+g*g)), a1=2*(1-g*g)*b0, a2=(1-c*g+g*g)*b0 [f32 g]";
                float b0 = (float)(1.0 / (1.0 + cd*gd + gd*gd));
                a1 = 2.0f * (1.0f - gf*gf) * b0;
                a2 = (1.0f - cf*gf + gf*gf) * b0;
            } else if (f_type == 1) {
                nm = "b0=1/(1+c*g+g*g) [f32], a1=2*(1-g*g)*b0, a2=(1-c*g+g*g)*b0";
                float b0 = 1.0f / (1.0f + cf*gf + gf*gf);
                a1 = 2.0f * (1.0f - gf*gf) * b0;
                a2 = (1.0f - cf*gf + gf*gf) * b0;
            } else if (f_type == 2) {
                nm = "b0=1/(g*g+c*g+1) [f32], a1=2*(1-g*g)*b0, a2=1-2*c*g*b0";
                float b0 = 1.0f / (gf*gf + cf*gf + 1.0f);
                a1 = 2.0f * (1.0f - gf*gf) * b0;
                a2 = 1.0f - 2.0f * cf * gf * b0;
            } else if (f_type == 3) {
                nm = "b0=1/(1+c*K+K*K)*K*K [f32 K=(float)tan], a1, a2";
                float d = 1.0f + cf*Kf + Kf*Kf;
                float b0 = (Kf*Kf) / d;
                a1 = 2.0f * (Kf*Kf - 1.0f) / d;
                a2 = (1.0f - cf*Kf + Kf*Kf) / d;
                (void)b0;
            } else if (f_type == 4) {
                nm = "Chamberlin/TPT/ZDF: g=tan(w) f32, k=c, a1_z=1/(1+g*(g+k)), ...";
                float g1 = 1.0f / (1.0f + Kf*(Kf + cf));
                /* TDF-II equivalent of ZDF SVF:
                   H(z) = g^2(1+z^-1)^2 / ((1+g(g+k)) + 2(g^2-1)z^-1 + (1-g(k-g))z^-2) */
                a1 = 2.0f * (Kf*Kf - 1.0f) * g1;
                a2 = (1.0f - Kf*(cf - Kf)) * g1;
            } else if (f_type == 5) {
                nm = "ZDF f32 with g=(float)tan(PId*f/fs)";
                float K2 = (float)tan(PId * (double)f / 48000.0);
                float g1 = 1.0f / (1.0f + K2*(K2 + cf));
                a1 = 2.0f * (K2*K2 - 1.0f) * g1;
                a2 = (1.0f - K2*(cf - K2)) * g1;
            } else if (f_type == 6) {
                nm = "f32 g=(float)cot, invd=1/(g*(g+c)+1), a1=2*(1-g*g)*invd, a2=(g*(g-c)+1)*invd";
                float invd = 1.0f / (gf*(gf + cf) + 1.0f);
                a1 = 2.0f * (1.0f - gf*gf) * invd;
                a2 = (gf*(gf - cf) + 1.0f) * invd;
            } else if (f_type == 7) {
                nm = "f32 cos(2w)/sin(2w) via (1-K^2)/(1+K^2) and 2K/(1+K^2) from f64 K";
                float cw = (float)((1.0 - Kd*Kd) / (1.0 + Kd*Kd));
                float sw = (float)((2.0 * Kd) / (1.0 + Kd*Kd));
                float al = sw * (float)(0.5 * cd);
                float d = 1.0f + al;
                a1 = (-2.0f * cw) / d;
                a2 = (1.0f - al) / d;
            } else if (f_type == 8) {
                nm = "f32 cos(2w)/sin(2w) via cos((double)2*PIf*f/fs), sin(...) cast to f32";
                float cw = (float)cos(2.0 * w);
                float sw = (float)sin(2.0 * w);
                float al = sw * (float)(0.5 * cd);
                float d = 1.0f + al;
                a1 = (-2.0f * cw) / d;
                a2 = (1.0f - al) / d;
            } else if (f_type == 9) {
                nm = "f32 cos(2w)/sin(2w) via cos((double)2*PIf*f/fs), invd = 1/(1+al)";
                float cw = (float)cos(2.0 * w);
                float sw = (float)sin(2.0 * w);
                float al = sw * (float)(0.5 * cd);
                float invd = 1.0f / (1.0f + al);
                a1 = (-2.0f * cw) * invd;
                a2 = (1.0f - al) * invd;
            } else if (f_type == 10) {
                nm = "f32 sin/cos via cos((double)2*PIf*f/fs), c=2*cos((N-1-2k)*PId/(2N))";
                float cw = (float)cos(2.0 * w);
                float sw = (float)sin(2.0 * w);
                float al = sw * (float)cos((N - 1 - 2*k) * PId / (2.0 * N));
                float d = 1.0f + al;
                a1 = (-2.0f * cw) / d;
                a2 = (1.0f - al) / d;
            } else if (f_type == 11) {
                nm = "f32 sin/cos via cos((double)2*PIf*f/fs), invd, c=cos";
                float cw = (float)cos(2.0 * w);
                float sw = (float)sin(2.0 * w);
                float al = sw * (float)cos((N - 1 - 2*k) * PId / (2.0 * N));
                float invd = 1.0f / (1.0f + al);
                a1 = (-2.0f * cw) * invd;
                a2 = (1.0f - al) * invd;
            } else if (f_type == 12) {
                nm = "f32 sin/cos via cos((double)2*PIf*f/fs), Q=1/(2*sin), al=sw/(2*Q)";
                float cw = (float)cos(2.0 * w);
                float sw = (float)sin(2.0 * w);
                float Q = (float)(1.0 / cd);
                float al = sw / (2.0f * Q);
                float d = 1.0f + al;
                a1 = (-2.0f * cw) / d;
                a2 = (1.0f - al) / d;
            } else if (f_type == 13) {
                nm = "f32 sin/cos via cos((double)2*PIf*f/fs), Q=1/(2*sin), invd";
                float cw = (float)cos(2.0 * w);
                float sw = (float)sin(2.0 * w);
                float Q = (float)(1.0 / cd);
                float al = sw / (2.0f * Q);
                float invd = 1.0f / (1.0f + al);
                a1 = (-2.0f * cw) * invd;
                a2 = (1.0f - al) * invd;
            } else if (f_type == 14) {
                /* WAIT! What about AudioToolbox/vDSP style: c = 2*sin(pi*(2k+1)/(2N)),
                   beta = 0.5 * (1 - sin(w0)*sin(phi)) / (1 + sin(w0)*sin(phi)) -> a2 = 2*beta, a1 = -(0.5 + beta)*2*cos(w0)! */
                nm = "Proakis/Mitra beta form f32 (from f64 cos/sin)";
                float cw = (float)cos(2.0 * w);
                float sw = (float)sin(2.0 * w);
                float sp = (float)(0.5 * cd);
                float beta = 0.5f * (1.0f - sw * sp) / (1.0f + sw * sp);
                float gamma = (0.5f + beta) * cw;
                a1 = -2.0f * gamma;
                a2 = 2.0f * beta;
            } else if (f_type == 15) {
                nm = "Proakis/Mitra beta form f32 (sinf/cosf w0=2*PIf*f/fs)";
                float w0 = 2.0f * PIf * f / 48000.0f;
                float cw = cosf(w0), sw = sinf(w0);
                float sp = sinf((2*k + 1) * PIf / (2.0f * N));
                float beta = 0.5f * (1.0f - sw * sp) / (1.0f + sw * sp);
                float gamma = (0.5f + beta) * cw;
                a1 = -2.0f * gamma;
                a2 = 2.0f * beta;
            } else if (f_type == 16) {
                nm = "Proakis/Mitra beta form f64 (w0=2*(double)PIf*f/fs)";
                double cw = cos(2.0 * w), sw = sin(2.0 * w);
                double sp = 0.5 * cd;
                double beta = 0.5 * (1.0 - sw * sp) / (1.0 + sw * sp);
                double gamma = (0.5 + beta) * cw;
                a1 = (float)(-2.0 * gamma);
                a2 = (float)(2.0 * beta);
            } else if (f_type == 17) {
                /* WAIT: What if c = 2*cos(th) where th = PIf*(2k+1)/(2N) in float32? Wait: at N=4, k=0, 2*sin(pi/8) = sqrt(2-sqrt(2))! */
                /* What about: g = 1/tan(w), a1 = 2*(1-g^2)/(1+c*g+g^2), a2 = ... where g is f64, c is f32, compute in f64? */
                nm = "g=cos(w)/sin(w) f64 -> f32 c, f32 d=1+c*g+g*g";
                float g2 = (float)(cos(w)/sin(w));
                float d = 1.0f + cf*g2 + g2*g2;
                a1 = 2.0f * (1.0f - g2*g2) / d;
                a2 = (1.0f - cf*g2 + g2*g2) / d;
            } else if (f_type == 18) {
                /* Wait: WHAT IF w0 = (float)(2*PId*f/fs) and we use double cos/sin(w0)? */
                nm = "f64 RBJ from f32 w0=(float)(2*PId*f/fs)";
                double w0 = (double)(float)(2.0 * PId * (double)f / 48000.0);
                double al = sin(w0) * (0.5 * cd);
                double d = 1.0 + al;
                a1 = (float)(-2.0 * cos(w0) / d);
                a2 = (float)((1.0 - al) / d);
            } else if (f_type == 19) {
                /* What if K = tan(w) where w = (float)(PId*f/fs)? */
                nm = "f64 tan from f32 w=(float)(PId*f/fs)";
                double K2 = tan((double)(float)(PId * (double)f / 48000.0));
                double d = 1.0 + cd*K2 + K2*K2;
                a1 = (float)(2.0 * (K2*K2 - 1.0) / d);
                a2 = (float)((1.0 - cd*K2 + K2*K2) / d);
            }

            u1[i] = ulpd(a1, C[i].a1);
            u2[i] = ulpd(a2, C[i].a2);
            if (u1[i] == 0) ex1++;
            if (u2[i] == 0) ex2++;
            if (i != 6) tot += abs(u1[i]) + abs(u2[i]);
            else tot += (abs(u1[i]) > 20 ? 20 : abs(u1[i])) + abs(u2[i]);
            if (i >= 9 && (u1[i] != 0 || u2[i] != 0)) lp4ok = 0;
        }
        printf("f=%2d ex=%2d,%2d tot=%3d s2s5=%s | %s\n", f_type, ex1, ex2, tot, lp4ok ? "OK" : "--", nm);
        printf("     ");
        for (int i = 0; i < 13; i++) if (u1[i] || u2[i]) printf("%s(%d,%d) ", C[i].nm, u1[i], u2[i]);
        printf("\n");
    }
    return 0;
}
