#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    // 5 exact Butterworth sections we have verified to 0/512 diffs!
    // 1. HP3 @ 90 Hz sec2 (c = 1.0):       a1=-1.988150239f, a2=0.988288224f
    // 2. HP3 @ 90 Hz sec1 (1st ord):       a1=-0.988287866f
    // 3. LP4 @ 2495.068603515625 sec0:     a1=-1.693954349f, a2=0.781299889f
    // 4. LP4 @ 2495.068603515625 sec1:     a1=-1.454771757f, a2=0.529785573f
    // 5. HP4 @ 76.265411376953125 sec0:    a1=-1.992202640f, a2=0.992301583f
    // 6. HP4 @ 76.265411376953125 sec1:    a1=-1.981534958f, a2=0.981633425f
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    // First verify exact values of LP4 & HP4 targets
    double Kl = tan(PId * 2495.068603515625 / 48000.0);
    double Kh = tan(PId * 76.265411376953125 / 48000.0);
    double c0 = 2*sin(PId/8), c1 = 2*sin(3*PId/8);
    float T[5][2] = {
        { -1.988150239f, 0.988288224f }, // HP3@90 s2 (N=3, k=0)
        { (float)(2*(Kl*Kl-1)/(1+c0*Kl+Kl*Kl)), nextafterf((float)((1-c0*Kl+Kl*Kl)/(1+c0*Kl+Kl*Kl)), 10.0f) }, // LP4 s0 (N=4, k=0)
        { (float)(2*(Kl*Kl-1)/(1+c1*Kl+Kl*Kl)), (float)((1-c1*Kl+Kl*Kl)/(1+c1*Kl+Kl*Kl)) }, // LP4 s1 (N=4, k=1)
        { (float)(2*(Kh*Kh-1)/(1+c0*Kh+Kh*Kh)), (float)((1-c0*Kh+Kh*Kh)/(1+c0*Kh+Kh*Kh)) }, // HP4 s0 (N=4, k=0)
        { (float)(2*(Kh*Kh-1)/(1+c1*Kh+Kh*Kh)), (float)((1-c1*Kh+Kh*Kh)/(1+c1*Kh+Kh*Kh)) }, // HP4 s1 (N=4, k=1)
    };
    float F[5] = { 90.0f, 2495.068603515625f, 2495.068603515625f, 76.265411376953125f, 76.265411376953125f };
    int Nv[5]  = { 3, 4, 4, 4, 4 };
    int Kv[5]  = { 0, 0, 1, 0, 1 };

    // Test various formulas!
    // What about:
    // A: standard f64 bilinear
    // B: f32 tanf + f32 bilinear (with FMA vs no-FMA!)
    // C: f64 bilinear with K = 1 / tan(pi*(0.5 - f/fs))
    // D: RBJ f32 (cosf, sinf) with Q = 1/(2*sin) in f32 vs f64
    // E: RBJ f32 with alpha = sinf(w0)/(2*Q) and (1+a0)
    // F: s-plane analog pole p = w0 * exp(j*(pi/2 + (2k+1)pi/(2N))), prewarped w0 = 2*fs*tan(pi*f/fs), bilinear s = 2*fs*(1-z^-1)/(1+z^-1) in f32/f64!
    // G: 2*fs*tanf(PIf*f/fs) -> f32/f64!
    // H: cos(w0) + sin(w0)*sin(th) form!
    // I: What about: c = 2*cos(pi*(N-2k-1)/(2N))?
    // J: What about: Vicanek / impulse-invariant / matched-Z?
    for (int m = 0; m < 14; m++) {
        int tot = 0;
        printf("m=%2d: ", m);
        for (int i = 0; i < 5; i++) {
            float f = F[i]; int N = Nv[i], k = Kv[i];
            float a1 = 0, a2 = 0;
            if (m == 0) { // f64 K=tan(pi*f/fs)
                double K = tan(PId*f/48000.0), c = 2*sin((2*k+1)*PId/(2*N));
                double d = 1 + c*K + K*K;
                a1 = (float)(2*(K*K-1)/d); a2 = (float)((1-c*K+K*K)/d);
            } else if (m == 1) { // f64 w = 2*fs*tan(pi*f/fs), s-plane bilinear
                double w = 2*48000.0*tan(PId*f/48000.0), c = 2*sin((2*k+1)*PId/(2*N));
                double fs2 = 2*48000.0;
                double d = fs2*fs2 + c*w*fs2 + w*w;
                a1 = (float)(2*(w*w - fs2*fs2)/d); a2 = (float)((fs2*fs2 - c*w*fs2 + w*w)/d);
            } else if (m == 2) { // f32 w = 2*fs*tanf(PIf*f/fs), f32 s-plane bilinear
                float w = 2*48000.0f*tanf(PIf*f/48000.0f), c = 2*sinf((2*k+1)*PIf/(2*N));
                float fs2 = 2*48000.0f;
                float d = fs2*fs2 + c*w*fs2 + w*w;
                a1 = 2*(w*w - fs2*fs2)/d; a2 = (fs2*fs2 - c*w*fs2 + w*w)/d;
            } else if (m == 3) { // f32 K=tanf(PIf*f/fs), a0=1+c*K+K*K, inv=1/a0, mul!
                float K = tanf(PIf*f/48000.0f), c = 2*sinf((2*k+1)*PIf/(2*N));
                float inv = 1.0f / (1.0f + c*K + K*K);
                a1 = 2.0f*(K*K - 1.0f)*inv; a2 = (1.0f - c*K + K*K)*inv;
            } else if (m == 4) { // f32 K=tanf(PIf*(f/fs))
                float K = tanf(PIf*(f/48000.0f)), c = 2*sinf((2*k+1)*PIf/(2*N));
                float d = 1.0f + c*K + K*K;
                a1 = 2.0f*(K*K - 1.0f)/d; a2 = (1.0f - c*K + K*K)/d;
            } else if (m == 5) { // f32: C = 1/tanf(PIf*f/fs)
                float C = 1.0f/tanf(PIf*f/48000.0f), c = 2*sinf((2*k+1)*PIf/(2*N));
                float d = 1.0f + c*C + C*C;
                a1 = 2.0f*(1.0f - C*C)/d; a2 = (1.0f - c*C + C*C)/d;
            } else if (m == 6) { // f32: HPF uses K=tanf(pi*f/fs), LPF uses C=1/tanf...
                float K = tanf(PIf*f/48000.0f), c = 2*cosf((N - 2*k - 1)*PIf/(2*N));
                float d = 1.0f + c*K + K*K;
                a1 = 2.0f*(K*K - 1.0f)/d; a2 = (1.0f - c*K + K*K)/d;
            } else if (m == 7) { // f32: z-plane poles from bilinear of p = (-sin + j*cos)*K in f32
                float K = tanf(PIf*f/48000.0f);
                float th = (2*k+1)*PIf/(2*N);
                float sr = -K*sinf(th), si = K*cosf(th);
                float den = (1-sr)*(1-sr) + si*si;
                float zr = (1 - sr*sr - si*si)/den, zi = 2*si/den;
                a1 = -2*zr; a2 = zr*zr + zi*zi;
            } else if (m == 8) { // f32: p = exp(j*(pi/2 + (2k+1)pi/(2N))), fma-style (1-K^2)
                float K = tanf(PIf*f/48000.0f), c = 2*sinf((2*k+1)*PIf/(2*N));
                float K2 = K*K;
                float d = K2 + c*K + 1.0f;
                a1 = 2.0f*(K2 - 1.0f)/d; a2 = (K2 - c*K + 1.0f)/d;
            } else if (m == 9) { // f32: Q = 1/(2*sinf), RBJ with w0=2*PIf*f/fs
                float w0 = 2*PIf*f/48000.0f, cw = cosf(w0), sw = sinf(w0);
                float al = sw * sinf((2*k+1)*PIf/(2*N));
                float a0 = 1.0f + al;
                a1 = -2.0f*cw/a0; a2 = (1.0f - al)/a0;
            } else if (m == 10) { // f32: RBJ with sin(w0)/2/Q where Q = 0.5/sin
                float w0 = 2*PIf*f/48000.0f, cw = cosf(w0), sw = sinf(w0);
                float Q = 0.5f / sinf((2*k+1)*PIf/(2*N));
                float al = sw / (2.0f * Q);
                float a0 = 1.0f + al;
                a1 = -2.0f*cw/a0; a2 = (1.0f - al)/a0;
            } else if (m == 11) { // f32: HPF uses 1/K (highpass prototype s -> wc/s!)
                // Wait: for HPF: s -> 1/(s/wc) = wc/s -> K_hp = 1/tan(pi*f/fs)? No, that gives same K!
                // Wait: what if HPF uses s = 1/(K * (1-z^-1)/(1+z^-1)) = (1+z^-1)/(K*(1-z^-1)) ->
                // (1+z^-1)^2 + c*K*(1-z^-2) + K^2*(1-z^-1)^2!
                // Wait: LPF has (1-z^-1)^2 + c*K*(1-z^-2) + K^2*(1+z^-1)^2 -> a0=1+cK+K^2, a1=2(K^2-1), a2=1-cK+K^2
                // HPF has (1+z^-1)^2 + c*K*(1-z^-2) + K^2*(1-z^-1)^2 -> a0=1+cK+K^2, a1=2(1-K^2)... wait sign!
                // Actually HPF has w0 -> pi-w0, so C = tan(pi*(0.5 - f/fs)) = cot(pi*f/fs)!
                float C = tanf(PIf * (0.5f - f/48000.0f));
                float c = 2*sinf((2*k+1)*PIf/(2*N));
                float d = 1.0f + c*C + C*C;
                a1 = 2.0f*(1.0f - C*C)/d; a2 = (1.0f - c*C + C*C)/d;
            } else if (m == 12) { // f64: C = tan(pi*(0.5 - f/fs))
                double C = tan(PId * (0.5 - (double)f/48000.0));
                double c = 2*sin((2*k+1)*PId/(2*N));
                double d = 1.0 + c*C + C*C;
                a1 = (float)(2.0*(1.0 - C*C)/d); a2 = (float)((1.0 - c*C + C*C)/d);
            } else if (m == 13) { // f32: w0 = 2*pi*f/fs, K = tanf(w0*0.5f)
                float w0 = 2*PIf*f/48000.0f;
                float K = tanf(0.5f * w0), c = 2*sinf((2*k+1)*PIf/(2*N));
                float d = 1.0f + c*K + K*K;
                a1 = 2.0f*(K*K - 1.0f)/d; a2 = (1.0f - c*K + K*K)/d;
            }
            int d1 = ulpd(a1, T[i][0]), d2 = ulpd(a2, T[i][1]);
            tot += abs(d1) + abs(d2);
            printf("(%+2d,%+2d) ", d1, d2);
        }
        printf("tot=%d\n", tot);
    }
    return 0;
}
