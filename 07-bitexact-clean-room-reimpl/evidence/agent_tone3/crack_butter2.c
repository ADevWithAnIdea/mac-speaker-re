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

    // Wait: check ALL combinations of:
    // (1) w0/K/c formulas (including 1/K = cot(pi*f/fs), K = tan(w0/2), RBJ sin/cos, bilinear of s-plane poles, s = 2*fs*(z-1)/(z+1))
    // (2) float vs double intermediate steps
    // (3) inv_a0 = 1/a0 vs /a0
    // (4) pi = PIf vs PId vs 2*PIf vs pi_f/fs
    // (5) c = 2*sin((2k+1)*pi/(2N)) vs -2*cos(pi*(2k+N+1)/(2N)) vs 1/Q
    // (6) float32/double bilinear with T = 1/48000 or 2*fs = 96000!
    // Check especially: double `fs = 48000.0`, `float f`, `float w0`, etc.
    for (int m = 0; m < 28; m++) {
        int ex1 = 0, ex2 = 0, tot = 0;
        int ok12 = 0;
        const char *desc = "";
        for (int i = 0; i < 13; i++) {
            float f = C[i].f0; int N = C[i].N, k = C[i].k;
            float a1 = 0, a2 = 0;
            if (m == 0) {
                desc = "f32 RBJ sinf/cosf, inv_a0, w0=2*PIf*f/fs";
                float w0 = 2.0f * PIf * f / 48000.0f;
                float Q = 1.0f / (2.0f * sinf((2*k+1)*PIf/(2*N)));
                float al = sinf(w0) / (2.0f * Q);
                float ia0 = 1.0f / (1.0f + al);
                a1 = -2.0f * cosf(w0) * ia0;
                a2 = (1.0f - al) * ia0;
            } else if (m == 1) {
                desc = "f32 RBJ sinf/cosf, Q=1/(-2cos), w0=2*PIf*(f/fs)";
                float w0 = 2.0f * PIf * (f / 48000.0f);
                float Q = -1.0f / (2.0f * cosf(PIf * (2*k + N + 1) / (2*N)));
                float al = sinf(w0) / (2.0f * Q);
                float ia0 = 1.0f / (1.0f + al);
                a1 = -2.0f * cosf(w0) * ia0;
                a2 = (1.0f - al) * ia0;
            } else if (m == 2) {
                desc = "f32 K=1/tanf(PIf*f/fs) (cot!), K2=K*K, c=2*sinf";
                float g = 1.0f / tanf(PIf * f / 48000.0f);
                float c = 2.0f * sinf((2*k+1)*PIf/(2*N));
                float a0 = 1.0f + c*g + g*g;
                a1 = 2.0f * (1.0f - g*g) / a0;
                a2 = (1.0f - c*g + g*g) / a0;
            } else if (m == 3) {
                desc = "f64 g=1/tan(PIf*f/fs), c=2*sin(PId)";
                double g = 1.0 / tan((double)PIf * (double)f / 48000.0);
                double c = 2.0 * sin((2*k+1)*PId/(2*N));
                double a0 = 1.0 + c*g + g*g;
                a1 = (float)(2.0*(1.0 - g*g)/a0);
                a2 = (float)((1.0 - c*g + g*g)/a0);
            } else if (m == 4) {
                desc = "f32 g=cosf(x)/sinf(x), x=PIf*f/fs";
                float x = PIf * f / 48000.0f;
                float g = cosf(x) / sinf(x);
                float c = 2.0f * sinf((2*k+1)*PIf/(2*N));
                float a0 = 1.0f + c*g + g*g;
                a1 = 2.0f * (1.0f - g*g) / a0;
                a2 = (1.0f - c*g + g*g) / a0;
            } else if (m == 5) {
                desc = "f32 s-plane bilinear: wa=2*fs*tanf(PIf*f/fs), p=wa*exp(i*th)";
                float wa = 2.0f * 48000.0f * tanf(PIf * f / 48000.0f);
                float th = PIf * (2*k + N + 1) / (2*N);
                float pr = wa * cosf(th), pi_ = wa * sinf(th);
                float T = 1.0f / 48000.0f;
                float nr = 1.0f + 0.5f*T*pr, ni = 0.5f*T*pi_;
                float dr = 1.0f - 0.5f*T*pr, di = -0.5f*T*pi_;
                float dm = dr*dr + di*di;
                float zr = (nr*dr + ni*di)/dm, zi = (ni*dr - nr*di)/dm;
                a1 = -2.0f*zr; a2 = zr*zr + zi*zi;
            } else if (m == 6) {
                desc = "f32/f64 RBJ: double cos/sin of float w0, Q=(float)";
                float w0 = 2.0f * PIf * f / 48000.0f;
                float Q = (float)(1.0 / (2.0 * sin((2*k+1)*PId/(2*N))));
                double al = sin((double)w0) / (2.0 * (double)Q);
                double a0 = 1.0 + al;
                a1 = (float)(-2.0*cos((double)w0)/a0);
                a2 = (float)((1.0 - al)/a0);
            } else if (m == 7) {
                desc = "f32 RBJ with w0=(float)(2*PId*f/48000) & double sin/cos";
                float w0 = (float)(2.0 * PId * (double)f / 48000.0);
                double al = sin((double)w0) * sin((2*k+1)*PId/(2*N));
                double a0 = 1.0 + al;
                a1 = (float)(-2.0*cos((double)w0)/a0);
                a2 = (float)((1.0 - al)/a0);
            } else if (m == 8) {
                desc = "f32 RBJ with sinf/cosf & c=2*cosf((N-2k-1)*PIf/(2N))";
                float w0 = 2.0f * PIf * f / 48000.0f;
                float al = sinf(w0) * cosf((N - 2*k - 1)*PIf/(2*N));
                float a0 = 1.0f + al;
                a1 = -2.0f*cosf(w0)/a0; a2 = (1.0f - al)/a0;
            } else if (m == 9) {
                desc = "f32 RBJ: w0=f*(2*PIf/48000.0f), sinf/cosf";
                float w0 = f * (2.0f * PIf / 48000.0f);
                float al = sinf(w0) * sinf((2*k+1)*PIf/(2*N));
                float a0 = 1.0f + al;
                a1 = -2.0f*cosf(w0)/a0; a2 = (1.0f - al)/a0;
            } else if (m == 10) {
                desc = "f64: w0 = (double)f * (double)(2.0f*PIf/48000.0f)";
                double w0 = (double)f * (double)(2.0f * PIf / 48000.0f);
                double al = sin(w0) * sin((2*k+1)*PId/(2*N));
                double a0 = 1.0 + al;
                a1 = (float)(-2.0*cos(w0)/a0); a2 = (float)((1.0 - al)/a0);
            } else if (m == 11) {
                desc = "f64: K = tan((double)f * (double)(PIf/48000.0f))";
                double K = tan((double)f * (double)(PIf / 48000.0f));
                double c = 2.0 * sin((2*k+1)*PId/(2*N));
                double d = 1.0 + c*K + K*K;
                a1 = (float)(2.0*(K*K-1.0)/d); a2 = (float)((1.0-c*K+K*K)/d);
            } else if (m == 12) {
                desc = "f64: K = tan((double)f * (double)(float)(PId/48000.0))";
                double K = tan((double)f * (double)(float)(PId / 48000.0));
                double c = 2.0 * sin((2*k+1)*PId/(2*N));
                double d = 1.0 + c*K + K*K;
                a1 = (float)(2.0*(K*K-1.0)/d); a2 = (float)((1.0-c*K+K*K)/d);
            } else if (m == 13) {
                desc = "f64: w0 = (double)(2*PId*f/fs), K=tan(0.5*w0) -> f32 K -> f64";
                double K = (double)(float)tan(PId*(double)f/48000.0);
                double c = 2.0 * sin((2*k+1)*PId/(2*N));
                double d = 1.0 + c*K + K*K;
                a1 = (float)(2.0*(K*K-1.0)/d); a2 = (float)((1.0-c*K+K*K)/d);
            } else if (m == 14) {
                desc = "f64: K=(float)tan((double)PIf*f/48000.0), c=(float)2*sin -> f64";
                double K = (double)(float)tan((double)PIf*(double)f/48000.0);
                double c = (double)(float)(2.0 * sin((2*k+1)*PId/(2*N)));
                double d = 1.0 + c*K + K*K;
                a1 = (float)(2.0*(K*K-1.0)/d); a2 = (float)((1.0-c*K+K*K)/d);
            } else if (m == 15) {
                desc = "f64: K=tan(x), x=PIf*f/fs in double, c=-2*cos((double)PIf*(2k+N+1)/(2N))";
                double K = tan((double)PIf*(double)f/48000.0);
                double c = -2.0 * cos((double)PIf*(2*k+N+1)/(2*N));
                double d = 1.0 + c*K + K*K;
                a1 = (float)(2.0*(K*K-1.0)/d); a2 = (float)((1.0-c*K+K*K)/d);
            } else if (m == 16) {
                desc = "f32: s = 2*fs*tanf(PIf*f/fs), b0=w^2, b1=c*w, b2=1 -> bilinear in f64";
                double w = (double)(2.0f * 48000.0f * tanf(PIf * f / 48000.0f));
                double c = 2.0 * sin((2*k+1)*PId/(2*N));
                double T2 = 2.0 * 48000.0;
                double d = T2*T2 + c*w*T2 + w*w;
                a1 = (float)(2.0*(w*w - T2*T2)/d);
                a2 = (float)((T2*T2 - c*w*T2 + w*w)/d);
            } else if (m == 17) {
                desc = "f32: s = 2*fs*tanf(PIf*f/fs) -> bilinear in f32";
                float w = 2.0f * 48000.0f * tanf(PIf * f / 48000.0f);
                float c = 2.0f * sinf((2*k+1)*PIf/(2*N));
                float T2 = 96000.0f;
                float d = T2*T2 + c*w*T2 + w*w;
                a1 = 2.0f*(w*w - T2*T2)/d;
                a2 = (T2*T2 - c*w*T2 + w*w)/d;
            } else if (m == 18) {
                desc = "f64: s = 2*fs*tan((double)PIf*f/fs) -> f32 w -> f64 bilinear";
                double w = (double)(float)(2.0 * 48000.0 * tan((double)PIf * (double)f / 48000.0));
                double c = 2.0 * sin((2*k+1)*PId/(2*N));
                double T2 = 96000.0;
                double d = T2*T2 + c*w*T2 + w*w;
                a1 = (float)(2.0*(w*w - T2*T2)/d);
                a2 = (float)((T2*T2 - c*w*T2 + w*w)/d);
            } else if (m == 19) {
                desc = "f32: 1-tan/1+tan form: K=tan(PId*f/fs) f64, c=2*cos(...)";
                double w0 = 2.0 * PId * (double)f / 48000.0;
                double c = 2.0 * cos(PId * (N - 2*k - 1) / (2*N));
                // Test float32 sinf/cosf of double w0? No, test double sin/cos of (float)w0!
                float wf = (float)w0;
                double al = sin((double)wf) * (c * 0.5);
                double a0 = 1.0 + al;
                a1 = (float)(-2.0*cos((double)wf)/a0);
                a2 = (float)((1.0-al)/a0);
            } else if (m == 20) {
                desc = "f32: K=tanf(PIf*f/fs), d=1+c*K+K*K, inv_d=1/d";
                float K = tanf(PIf * f / 48000.0f);
                float c = 2.0f * sinf((2*k+1)*PIf/(2*N));
                float id = 1.0f / (1.0f + c*K + K*K);
                a1 = 2.0f*(K*K - 1.0f)*id; a2 = (1.0f - c*K + K*K)*id;
            } else if (m == 21) {
                desc = "f32: s-plane bilinear with float K=tanf(x) -> (1+p)/(1-p)";
                float K = tanf(PIf * f / 48000.0f);
                float th = PIf * (2*k + N + 1) / (2*N);
                float pr = K * cosf(th), pi_ = K * sinf(th);
                float dr = 1.0f - pr, di = -pi_;
                float dm = dr*dr + di*di;
                float zr = (1.0f - pr*pr - pi_*pi_)/dm, zi = 2.0f*pi_/dm;
                a1 = -2.0f*zr; a2 = zr*zr + zi*zi;
            } else if (m == 22) {
                desc = "f64: s-plane bilinear with double K=tan((double)PIf*f/fs), float th";
                double K = tan((double)PIf * (double)f / 48000.0);
                double th = (double)(PIf * (2*k + N + 1) / (2*N));
                double pr = K * cos(th), pi_ = K * sin(th);
                double dm = (1.0-pr)*(1.0-pr) + pi_*pi_;
                double zr = (1.0 - pr*pr - pi_*pi_)/dm, zi = 2.0*pi_/dm;
                a1 = (float)(-2.0*zr); a2 = (float)(zr*zr + zi*zi);
            } else if (m == 23) {
                desc = "f32: RBJ sinf/cosf, w0=2*PIf*f/fs, al=sinf(w0)*sinf(th) with FMA/noFMA";
                float w0 = 2.0f * PIf * f / 48000.0f;
                float s = sinf(w0), co = cosf(w0);
                float al = s * sinf((2*k+1)*PIf/(2*N));
                float a0 = 1.0f + al;
                a1 = -2.0f * co / a0;
                a2 = (1.0f - al) / a0;
            } else if (m == 24) {
                desc = "f32: RBJ w0=PIf*2*f/fs (float f/fs*2*PIf), double trig -> f32 div";
                float w0 = (f / 48000.0f) * (2.0f * PIf);
                float s = (float)sin((double)w0), co = (float)cos((double)w0);
                float al = s * (float)sin((2*k+1)*PId/(2*N));
                float a0 = 1.0f + al;
                a1 = -2.0f * co / a0; a2 = (1.0f - al) / a0;
            } else if (m == 25) {
                desc = "f32: double trig of (double)PIf*f/fs, cast K to float, f32 arith";
                float K = (float)tan((double)PIf * (double)f / 48000.0);
                float c = (float)(2.0 * sin((2*k+1)*PId/(2*N)));
                float d = 1.0f + c*K + K*K;
                a1 = 2.0f*(K*K-1.0f)/d; a2 = (1.0f-c*K+K*K)/d;
            } else if (m == 26) {
                desc = "f64: Vicanek / impulse-inv? No: test float32 f0/24000 * PIf";
                double K = tan((double)(f / 24000.0f) * (0.5 * PId));
                double c = 2.0 * sin((2*k+1)*PId/(2*N));
                double d = 1.0 + c*K + K*K;
                a1 = (float)(2.0*(K*K-1.0)/d); a2 = (float)((1.0-c*K+K*K)/d);
            } else {
                desc = "f64: w0 = 2*PId*f/fs, check pi=3.141592653589793 vs 3.14159274";
                double x = (double)PIf * (double)(f / 48000.0f);
                double K = tan(x);
                double c = 2.0 * sin((2*k+1)*PId/(2*N));
                double d = 1.0 + c*K + K*K;
                a1 = (float)(2.0*(K*K-1.0)/d); a2 = (float)((1.0-c*K+K*K)/d);
            }
            if (i == 6) {
                if (a1 >= 5.099e-8f && a1 <= 5.144e-8f) { ok12 = 1; ex1++; }
                int d2 = ulpd(a2, C[i].a2);
                if (!d2) ex2++;
                tot += abs(d2) + (ok12 ? 0 : 10);
            } else {
                int d1 = ulpd(a1, C[i].a1), d2 = ulpd(a2, C[i].a2);
                if (!d1) ex1++; if (!d2) ex2++;
                tot += abs(d1) + abs(d2);
            }
        }
        printf("m=%2d (12k=%d): ex1=%2d/13 ex2=%2d/13 tot=%2d | %s\n", m, ok12, ex1, ex2, tot, desc);
    }
    return 0;
}
