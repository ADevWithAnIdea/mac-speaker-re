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
    double Kl = tan(PId * 2495.068603515625 / 48000.0);
    double Kh = tan(PId * 76.265411376953125 / 48000.0);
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

    for (int m = 0; m < 16; m++) {
        int ex1 = 0, ex2 = 0, tot = 0, ok12 = 0;
        const char *desc = "";
        printf("m=%2d: ", m);
        for (int i = 0; i < 13; i++) {
            float f = C[i].f0; int N = C[i].N, k = C[i].k;
            float a1 = 0, a2 = 0;
            // Analog prototype pole: p_k = cos(th) + i*sin(th) where th = pi*(2k+N+1)/(2N)
            // Scaled pole: s = w_c * p_k, where w_c = tan(pi*f/fs) = 1/g
            // Bilinear: z = (1 + s)/(1 - s) = (g + p_k)/(g - p_k) !!
            if (m == 0) {
                desc = "f32 g=(float)(1/tan((double)PIf*f/fs)), f32 (g^2+c*g+1)";
                float g = (float)(1.0 / tan((double)PIf * (double)f / 48000.0));
                float c = (float)(2.0 * sin((2*k+1)*PId/(2*N)));
                float d = g*g + c*g + 1.0f;
                a1 = 2.0f * (1.0f - g*g) / d;
                a2 = (g*g - c*g + 1.0f) / d;
            } else if (m == 1) {
                desc = "f64 g=(double)(float)(1/tan((double)PIf*f/fs)), f64 (g^2+c*g+1)";
                double g = (double)(float)(1.0 / tan((double)PIf * (double)f / 48000.0));
                double c = 2.0 * sin((2*k+1)*PId/(2*N));
                double d = g*g + c*g + 1.0;
                a1 = (float)(2.0 * (1.0 - g*g) / d);
                a2 = (float)((g*g - c*g + 1.0) / d);
            } else if (m == 2) {
                desc = "f32 g=(float)(1/tan((double)(PIf*f/48000.0f))), f32 (g^2+c*g+1)";
                float g = (float)(1.0 / tan((double)(PIf * f / 48000.0f)));
                float c = (float)(2.0 * sin((2*k+1)*PId/(2*N)));
                float d = g*g + c*g + 1.0f;
                a1 = 2.0f * (1.0f - g*g) / d;
                a2 = (g*g - c*g + 1.0f) / d;
            } else if (m == 3) {
                desc = "f32 g=(float)(1/tan((double)PIf*f/fs)), f32 complex z=(g+p)/(g-p)";
                float g = (float)(1.0 / tan((double)PIf * (double)f / 48000.0));
                float th = (float)(PId * (2*k + N + 1) / (2*N));
                float pr = cosf(th), pi_ = sinf(th);
                float nr = g + pr, ni = pi_;
                float dr = g - pr, di = -pi_;
                float dm = dr*dr + di*di;
                float zr = (nr*dr + ni*di)/dm, zi = (ni*dr - nr*di)/dm;
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            } else if (m == 4) {
                desc = "f64 g=1/tan((double)PIf*f/fs), f32 z=(float)((g+p)/(g-p)) -> f32 a1,a2";
                double g = 1.0 / tan((double)PIf * (double)f / 48000.0);
                double th = PId * (2*k + N + 1) / (2*N);
                double pr = cos(th), pi_ = sin(th);
                double dm = (g - pr)*(g - pr) + pi_*pi_;
                float zr = (float)((g*g - pr*pr - pi_*pi_) / dm);
                float zi = (float)((2.0*g*pi_) / dm);
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            } else if (m == 5) {
                desc = "f64 g=1/tan((double)PIf*f/fs), f64 z=(g+p)/(g-p) -> f32 zr,zi -> f32 a1,a2 (PIf th)";
                double g = 1.0 / tan((double)PIf * (double)f / 48000.0);
                double th = (double)PIf * (2*k + N + 1) / (2*N);
                double pr = cos(th), pi_ = sin(th);
                double dm = (g - pr)*(g - pr) + pi_*pi_;
                float zr = (float)((g*g - pr*pr - pi_*pi_) / dm);
                float zi = (float)((2.0*g*pi_) / dm);
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            } else if (m == 6) {
                desc = "f32 g=(float)(1/tan((double)PIf*f/fs)), c=2*sinf((2k+1)*PIf/(2N)), f32 (1+c*g+g*g)";
                float g = (float)(1.0 / tan((double)PIf * (double)f / 48000.0));
                float c = 2.0f * sinf((2*k+1)*PIf/(2*N));
                float d = 1.0f + c*g + g*g;
                a1 = 2.0f * (1.0f - g*g) / d;
                a2 = (1.0f - c*g + g*g) / d;
            } else if (m == 7) {
                desc = "f32 K=1/g where g=(float)(1/tan((double)PIf*f/fs)), f32 (1+c*K+K*K)";
                float g = (float)(1.0 / tan((double)PIf * (double)f / 48000.0));
                float K = 1.0f / g;
                float c = (float)(2.0 * sin((2*k+1)*PId/(2*N)));
                float d = 1.0f + c*K + K*K;
                a1 = 2.0f * (K*K - 1.0f) / d;
                a2 = (1.0f - c*K + K*K) / d;
            } else if (m == 8) {
                desc = "f64 s-plane: w = (float)tan((double)PIf*f/fs)? No: g = (float)cot, f64 complex z -> f32 zr,zi";
                double g = (double)(float)(1.0 / tan((double)PIf * (double)f / 48000.0));
                double th = PId * (2*k + N + 1) / (2*N);
                double pr = cos(th), pi_ = sin(th);
                double dm = (g - pr)*(g - pr) + pi_*pi_;
                float zr = (float)((g*g - 1.0) / dm);
                float zi = (float)((2.0*g*pi_) / dm);
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            } else if (m == 9) {
                desc = "f64 g = 1/tan(PId*f/fs), f32 zr, zi -> f32 a1, a2";
                double g = 1.0 / tan(PId * (double)f / 48000.0);
                double th = PId * (2*k + N + 1) / (2*N);
                double pr = cos(th), pi_ = sin(th);
                double dm = (g - pr)*(g - pr) + pi_*pi_;
                float zr = (float)((g*g - 1.0) / dm);
                float zi = (float)((2.0*g*pi_) / dm);
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            } else if (m == 10) {
                desc = "f32 z = (1 + p)/(1 - p) with double tan((double)PIf*f/fs), float pr, pi";
                double w = tan((double)PIf * (double)f / 48000.0);
                double th = PId * (2*k + N + 1) / (2*N);
                float pr = (float)(w * cos(th)), pi_ = (float)(w * sin(th));
                float nr = 1.0f + pr, ni = pi_;
                float dr = 1.0f - pr, di = -pi_;
                float dm = dr*dr + di*di;
                float zr = (nr*dr + ni*di)/dm, zi = (ni*dr - nr*di)/dm;
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            } else if (m == 11) {
                desc = "f32 z = (1 + p)/(1 - p) with float w=(float)tan((double)PIf*f/fs), float cosf/sinf";
                float w = (float)tan((double)PIf * (double)f / 48000.0);
                float th = PIf * (2*k + N + 1) / (2*N);
                float pr = w * cosf(th), pi_ = w * sinf(th);
                float nr = 1.0f + pr, ni = pi_;
                float dr = 1.0f - pr, di = -pi_;
                float dm = dr*dr + di*di;
                float zr = (nr*dr + ni*di)/dm, zi = (ni*dr - nr*di)/dm;
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            } else if (m == 12) {
                desc = "f32 g=(float)(1/tan((double)PIf*f/fs)), c=(float)(2*sin(PId)), d=g*(g+c)+1";
                float g = (float)(1.0 / tan((double)PIf * (double)f / 48000.0));
                float c = (float)(2.0 * sin((2*k+1)*PId/(2*N)));
                float g2 = g * g;
                float invd = 1.0f / (g2 + c*g + 1.0f);
                a1 = 2.0f * (1.0f - g2) * invd;
                a2 = (g2 - c*g + 1.0f) * invd;
            } else if (m == 13) {
                desc = "f32: s-plane p = -sin + i*cos, z = (1+w*p)/(1-w*p) in f64 -> f32 zr,zi, w=tan(x_f)";
                double w = tan((double)(PIf * f / 48000.0f));
                double th = PId * (2*k + N + 1) / (2*N);
                double pr = w*cos(th), pi_ = w*sin(th);
                double dm = (1.0-pr)*(1.0-pr) + pi_*pi_;
                float zr = (float)((1.0 - pr*pr - pi_*pi_)/dm);
                float zi = (float)((2.0*pi_)/dm);
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            } else if (m == 14) {
                desc = "f64 z = (1+w*p)/(1-w*p) -> f32 zr, zi, with PIf*(f/48000.0f)";
                double w = tan((double)(PIf * (f / 48000.0f)));
                double th = PId * (2*k + N + 1) / (2*N);
                double pr = w*cos(th), pi_ = w*sin(th);
                double dm = (1.0-pr)*(1.0-pr) + pi_*pi_;
                float zr = (float)((1.0 - pr*pr - pi_*pi_)/dm);
                float zi = (float)((2.0*pi_)/dm);
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            } else {
                desc = "f32: p_k = cos(th)+i*sin(th), z=(1+w*p)/(1-w*p) in f64 -> f32 zr,zi, PId*(f/48000.0f)";
                double w = tan(PId * (double)(f / 48000.0f));
                double th = PId * (2*k + N + 1) / (2*N);
                double pr = w*cos(th), pi_ = w*sin(th);
                double dm = (1.0-pr)*(1.0-pr) + pi_*pi_;
                float zr = (float)((1.0 - pr*pr - pi_*pi_)/dm);
                float zi = (float)((2.0*pi_)/dm);
                a1 = -2.0f * zr; a2 = zr*zr + zi*zi;
            }
            if (i == 6) {
                if (a1 >= 5.099e-8f && a1 <= 5.144e-8f) { ok12 = 1; ex1++; }
                int d2 = ulpd(a2, C[i].a2);
                if (!d2) ex2++;
                printf("(%s,%+d)", ok12?"OK":"NO", d2);
                tot += abs(d2) + (ok12 ? 0 : 10);
            } else {
                int d1 = ulpd(a1, C[i].a1), d2 = ulpd(a2, C[i].a2);
                if (!d1) ex1++; if (!d2) ex2++;
                printf("(%+d,%+d)", d1, d2);
                tot += abs(d1) + abs(d2);
            }
        }
        printf(" | %2d,%2d tot=%2d | %s\n", ex1, ex2, tot, desc);
    }
    return 0;
}
