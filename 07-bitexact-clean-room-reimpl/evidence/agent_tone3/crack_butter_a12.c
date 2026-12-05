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

typedef struct { float f0; int N, k; float a1, a2; } BCase;
static const BCase CASES[] = {
    {   100.0f, 2, 0, -1.981488466f, 0.981658220f },
    {   200.0f, 2, 0, -1.962980032f, 0.963652968f },
    {   500.0f, 2, 0, -1.907501578f, 0.911594450f },
    {  1000.0f, 2, 0, -1.815341115f, 0.831005573f },
    {  2495.068603515625f, 2, 0, -1.544002771f, 0.630178154f },
    {  6000.0f, 2, 0, -0.942809045f, 0.333333343f },
    {  7000.0f, 2, 0, -0.779970646f, 0.281241894f },
    {  8000.0f, 2, 0, -0.620204031f, 0.240408197f },
    { 10000.0f, 2, 0, -0.307566404f, 0.188345164f },
    { 16000.0f, 2, 0,  0.620204151f, 0.240408212f },
    { 18000.0f, 2, 0,  0.942809045f, 0.333333343f },
    { 20000.0f, 2, 0,  1.279632330f, 0.477592230f },
    {  2495.068603515625f, 4, 0, -1.687135696f, 0.781299889f }, // LP4 s2 sec0 (+1 ULP a2)
    {  2495.068603515625f, 4, 1, -1.461173415f, 0.542725921f }, // LP4 s2 sec1
    {  2500.0f, 4, 0, -1.686415085f, 0.780928743f }, // HP4 s5 sec0
    {  2500.0f, 4, 1, -1.460217505f, 0.542054118f }, // HP4 s5 sec1
};

int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    const double PId = 3.14159265358979323846;
    for (int m = 0; m < 16; m++) {
        int ex = 0, tot = 0;
        for (int i = 0; i < 16; i++) {
            float f0 = CASES[i].f0;
            int N = CASES[i].N, k = CASES[i].k;
            float a1, a2;
            if (m == 0) { // f32 bilinear K = tanf(PIf*f0/fs)
                float K = tanf(PIf*f0/fs);
                float c = 2.0f*sinf((2*k+1)*PIf/(2*N));
                float d = 1.0f + c*K + K*K;
                a1 = 2.0f*(K*K - 1.0f)/d;
                a2 = (1.0f - c*K + K*K)/d;
            } else if (m == 1) { // f32 bilinear with inv = 1/d
                float K = tanf(PIf*f0/fs);
                float c = 2.0f*sinf((2*k+1)*PIf/(2*N));
                float inv = 1.0f / (1.0f + c*K + K*K);
                a1 = 2.0f*(K*K - 1.0f)*inv;
                a2 = (1.0f - c*K + K*K)*inv;
            } else if (m == 2) { // f32 RBJ with sinf/cosf(2*PIf*f0/fs)
                float w0 = 2.0f*PIf*(f0/fs);
                float sw = sinf(w0), cw = cosf(w0);
                float alpha = sw * sinf((2*k+1)*PIf/(2*N));
                float d = 1.0f + alpha;
                a1 = -2.0f*cw / d;
                a2 = (1.0f - alpha) / d;
            } else if (m == 3) { // f32 RBJ with inv = 1/(1+alpha)
                float w0 = 2.0f*PIf*(f0/fs);
                float sw = sinf(w0), cw = cosf(w0);
                float alpha = sw * sinf((2*k+1)*PIf/(2*N));
                float inv = 1.0f / (1.0f + alpha);
                a1 = -2.0f*cw * inv;
                a2 = (1.0f - alpha) * inv;
            } else if (m == 4) { // f32 RBJ with Q = 1/(2*sin) -> alpha = sw/(2*Q)
                float w0 = 2.0f*PIf*(f0/fs);
                float sw = sinf(w0), cw = cosf(w0);
                float Q = 1.0f / (2.0f*sinf((2*k+1)*PIf/(2*N)));
                float alpha = sw / (2.0f*Q);
                float d = 1.0f + alpha;
                a1 = -2.0f*cw / d;
                a2 = (1.0f - alpha) / d;
            } else if (m == 5) { // f32 RBJ with w0 = 2*PIf*f0/fs and cos((N-2k-1)*pi/2N)
                float w0 = 2.0f*PIf*f0/fs;
                float sw = sinf(w0), cw = cosf(w0);
                float alpha = sw * cosf((N - 2*k - 1)*PIf/(2*N));
                float d = 1.0f + alpha;
                a1 = -2.0f*cw / d;
                a2 = (1.0f - alpha) / d;
            } else if (m == 6) { // f32 bilinear via complex s-pole -> z-pole!
                float K = tanf(PIf*f0/fs);
                float th = (2*k+1)*PIf/(2*N);
                float sr = -K*sinf(th), si = K*cosf(th);
                float dr = 1.0f - sr, di = -si, den = dr*dr + di*di;
                float pr = ((1.0f + sr)*dr + si*di)/den;
                float pi = (si*dr - (1.0f + sr)*di)/den;
                a1 = -2.0f*pr;
                a2 = pr*pr + pi*pi;
            } else if (m == 7) { // f32 bilinear via s-plane 1/(s^2 + c*s + 1), s = (1/K)*(z-1)/(z+1): K=cot(pi*f0/fs)!
                float c = 1.0f / tanf(PIf*f0/fs);
                float cs = 2.0f*sinf((2*k+1)*PIf/(2*N));
                float d = c*c + cs*c + 1.0f;
                a1 = 2.0f*(1.0f - c*c)/d;
                a2 = (c*c - cs*c + 1.0f)/d;
            } else if (m == 8) { // f32 bilinear with W = 2*fs*tanf(PIf*f0/fs), T2 = 2*fs
                float W = 2.0f*fs*tanf(PIf*f0/fs), T2 = 2.0f*fs;
                float cs = 2.0f*sinf((2*k+1)*PIf/(2*N));
                float d = T2*T2 + cs*W*T2 + W*W;
                a1 = 2.0f*(W*W - T2*T2)/d;
                a2 = (T2*T2 - cs*W*T2 + W*W)/d;
            } else if (m == 9) { // f32 bilinear with T = 1/fs, W = (2/T)*tan(pi*f0*T)
                float T = 1.0f/fs, W = 2.0f*fs*tanf(PIf*f0*T);
                float cs = 2.0f*sinf((2*k+1)*PIf/(2*N));
                float k1 = W*T*0.5f;
                float d = 1.0f + cs*k1 + k1*k1;
                a1 = 2.0f*(k1*k1 - 1.0f)/d;
                a2 = (1.0f - cs*k1 + k1*k1)/d;
            } else if (m == 10) { // f64 poles -> f32!
                double K = tan(PId*(double)f0/48000.0);
                double cs = 2.0*sin((2*k+1)*PId/(2*N));
                double d = 1.0 + cs*K + K*K;
                a1 = (float)(2.0*(K*K - 1.0)/d);
                a2 = (float)((1.0 - cs*K + K*K)/d);
            } else if (m == 11) { // f32 cot(pi*f0/fs) = cos/sin!
                float c = cosf(PIf*f0/fs) / sinf(PIf*f0/fs);
                float cs = 2.0f*sinf((2*k+1)*PIf/(2*N));
                float d = c*c + cs*c + 1.0f;
                a1 = 2.0f*(1.0f - c*c)/d;
                a2 = (c*c - cs*c + 1.0f)/d;
            } else if (m == 12) { // f32 K = tanf(PIf*f0/fs), (1+K^2) + c*K vs 1 + c*K + K^2
                float K = tanf(PIf*f0/fs), K2 = K*K;
                float cs = 2.0f*sinf((2*k+1)*PIf/(2*N));
                float d = (1.0f + K2) + cs*K;
                a1 = 2.0f*(K2 - 1.0f)/d;
                a2 = ((1.0f + K2) - cs*K)/d;
            } else if (m == 13) { // f32 K = sinf(w/2)/cosf(w/2), (1+K^2)+c*K
                float w2 = PIf*(f0/fs);
                float K = sinf(w2)/cosf(w2), K2 = K*K;
                float cs = 2.0f*sinf((2*k+1)*PIf/(2*N));
                float d = (1.0f + K2) + cs*K;
                a1 = 2.0f*(K2 - 1.0f)/d;
                a2 = ((1.0f + K2) - cs*K)/d;
            } else if (m == 14) { // f32 Constantinides: a = (1-K)/(1+K), a1 = -2*a/(1+a2p*a^2)? Wait:
                // a0p=1, a2p = (2-c)/(2+c)!
                float K = tanf(PIf*f0/fs), a = (1.0f - K)/(1.0f + K);
                float c = 2.0f*sinf((2*k+1)*PIf/(2*N));
                float a2p = (2.0f - c)/(2.0f + c);
                float d = 1.0f + a*a*a2p;
                a1 = -2.0f*a*(1.0f + a2p)/d;
                a2 = (a*a + a2p)/d;
            } else { // f32 RBJ with double pi*f0/fs -> float w0!
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float sw = sinf(w0), cw = cosf(w0);
                float alpha = sw * sinf((2*k+1)*PIf/(2*N));
                float d = 1.0f + alpha;
                a1 = -2.0f*cw / d;
                a2 = (1.0f - alpha) / d;
            }
            int d1 = abs(ulpd(a1, CASES[i].a1)), d2 = abs(ulpd(a2, CASES[i].a2));
            if (d1 == 0 && d2 == 0) ex++;
            tot += d1 + d2;
        }
        printf("m=%2d: ex=%2d/16 tot=%3d\n", m, ex, tot);
    }
    return 0;
}
