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
    {  2495.068603515625f, 4, 0, -1.687135696f, 0.781299889f },
    {  2495.068603515625f, 4, 1, -1.461173415f, 0.542725921f },
    {  2500.0f, 4, 0, -1.686415085f, 0.780928743f },
    {  2500.0f, 4, 1, -1.460217505f, 0.542054118f },
};

int main(void) {
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    for (int m = 0; m < 10; m++) {
        int ex = 0, tot = 0;
        for (int i = 0; i < 16; i++) {
            float f0 = CASES[i].f0;
            int N = CASES[i].N, k = CASES[i].k;
            float a1, a2;
            if (m == 0) { // f64 z-pole -> f32 pr, pi -> f32 a1=-2*pr, a2=pr*pr+pi*pi
                double K = tan(PId*(double)f0/48000.0);
                double th = (2*k+1)*PId/(2*N);
                double sr = -K*sin(th), si = K*cos(th);
                double dr = 1-sr, di = -si, den = dr*dr+di*di;
                float pr = (float)(((1+sr)*dr + si*di)/den);
                float pi = (float)((si*dr - (1+sr)*di)/den);
                a1 = -2.0f*pr; a2 = pr*pr + pi*pi;
            } else if (m == 1) { // f64 z-pole -> f32 pr, pi -> f32 a2 = pr*pr + pi*pi (NO FMA)
                double K = tan(PId*(double)f0/48000.0);
                double th = (2*k+1)*PId/(2*N);
                double sr = -K*sin(th), si = K*cos(th);
                double dr = 1-sr, di = -si, den = dr*dr+di*di;
                float pr = (float)(((1+sr)*dr + si*di)/den);
                float pi = (float)((si*dr - (1+sr)*di)/den);
                float p1 = pr*pr, p2 = pi*pi;
                a1 = -2.0f*pr; a2 = p1 + p2;
            } else if (m == 2) { // f32 K = tanf(PIf*f0/48000), double rest!
                double K = (double)tanf(PIf*f0/48000.0f);
                double cs = 2.0*sin((2*k+1)*PId/(2*N));
                double d = 1.0 + cs*K + K*K;
                a1 = (float)(2.0*(K*K - 1.0)/d);
                a2 = (float)((1.0 - cs*K + K*K)/d);
            } else if (m == 3) { // f32 w0 = 2*PIf*f0/48000, double RBJ!
                double w0 = (double)(2.0f*PIf*(f0/48000.0f));
                double alpha = sin(w0)*sin((2*k+1)*PId/(2*N));
                double d = 1.0 + alpha;
                a1 = (float)(-2.0*cos(w0)/d);
                a2 = (float)((1.0 - alpha)/d);
            } else if (m == 4) { // f32 w0 = 2*PIf*f0/48000, f32 sinf/cosf -> double rest!
                float w0 = 2.0f*PIf*(f0/48000.0f);
                double sw = sinf(w0), cw = cosf(w0);
                double alpha = sw * sin((2*k+1)*PId/(2*N));
                double d = 1.0 + alpha;
                a1 = (float)(-2.0*cw/d);
                a2 = (float)((1.0 - alpha)/d);
            } else if (m == 5) { // f32 s_p -> double bilinear -> f32 a1, a2
                float K = tanf(PIf*f0/48000.0f);
                float th = (2*k+1)*PIf/(2*N);
                double sr = (double)(-K*sinf(th)), si = (double)(K*cosf(th));
                double dr = 1-sr, di = -si, den = dr*dr+di*di;
                double pr = ((1+sr)*dr + si*di)/den;
                double pi = (si*dr - (1+sr)*di)/den;
                a1 = (float)(-2.0*pr); a2 = (float)(pr*pr + pi*pi);
            } else if (m == 6) { // f32 s_p = (-sin(th), cos(th)) scaled by K = tanf(PIf*f0/48000) -> f32 z_p (via double? No, f32 z_p = (1+K*s)/(1-K*s))!
                // Wait: what about s-pole with double K and float sinf/cosf(th)?
                double K = tan(PId*(double)f0/48000.0);
                double cs = 2.0*(double)sinf((2*k+1)*PIf/(2*N));
                double d = 1.0 + cs*K + K*K;
                a1 = (float)(2.0*(K*K - 1.0)/d);
                a2 = (float)((1.0 - cs*K + K*K)/d);
            } else if (m == 7) { // f32 a1, a2 from f32 complex pole via (1 - K^2)/(1 + 2*K*sin + K^2) -> check!
                // Wait: what about Q = 1/(2*sin) in float32, rest double?
                double K = tan(PId*(double)f0/48000.0);
                float Q = 1.0f / (2.0f * sinf((2*k+1)*PIf/(2*N)));
                double d = 1.0 + K/(double)Q + K*K;
                a1 = (float)(2.0*(K*K - 1.0)/d);
                a2 = (float)((1.0 - K/(double)Q + K*K)/d);
            } else if (m == 8) { // f64 z-pole -> f32 r = sqrt(pr^2+pi^2), th_z = atan2 -> a1=-2*r*cos, a2=r*r!
                double K = tan(PId*(double)f0/48000.0);
                double th = (2*k+1)*PId/(2*N);
                double sr = -K*sin(th), si = K*cos(th);
                double dr = 1-sr, di = -si, den = dr*dr+di*di;
                double pr = ((1+sr)*dr + si*di)/den;
                double pi = (si*dr - (1+sr)*di)/den;
                float r = (float)hypot(pr, pi), ang = (float)atan2(pi, pr);
                a1 = -2.0f*r*cosf(ang); a2 = r*r;
            } else { // f32 K = tanf(PIf*f0/48000.0f) with K = (float)tan(...) and f32 z-pole? No, try f32 bilinear with 2*K*sin in f32!
                // Try f32 RBJ with w0 = 2*PI*f0/fs in float, sin/cos in double, rest float!
                double w0 = 2.0*PId*(double)f0/48000.0;
                float sw = (float)sin(w0), cw = (float)cos(w0);
                float alpha = sw * (float)sin((2*k+1)*PId/(2*N));
                float d = 1.0f + alpha;
                a1 = -2.0f*cw / d;
                a2 = (1.0f - alpha) / d;
            }
            int d1 = abs(ulpd(a1, CASES[i].a1)), d2 = abs(ulpd(a2, CASES[i].a2));
            if (d1 == 0 && d2 == 0) ex++;
            tot += d1 + d2;
        }
        printf("m=%d: ex=%2d/16 tot=%3d\n", m, ex, tot);
    }
    return 0;
}
